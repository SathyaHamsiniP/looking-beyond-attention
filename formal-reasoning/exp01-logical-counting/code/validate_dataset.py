"""Validate paired scene metadata, pixels and projected silhouettes."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw
from common import ATOMS, ROOT, TRUTHS, digest, read, truth, write
from generate_dataset import COLORS_SHAPES, camera_from, object_from
from renderer import raytracer as rt
import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_geometry(records, parameters):
    cam = camera_from(parameters["camera"])
    samples = parameters["samples"]
    dirs = cam.rays(samples).reshape(-1, 3)
    origins = np.broadcast_to(cam.pos, dirs.shape)
    plane, _ = rt._hit_plane(origins, dirs)
    masks = []
    for obj in map(object_from, records):
        distance, _ = obj.intersect(origins, dirs)
        mask = ((distance < plane) & (distance < rt._INF)).reshape(cam.height * samples, cam.width * samples)
        area = mask.sum() / samples ** 2
        require(area >= 200, f"Silhouette too small: {area}")
        edge = 3 * samples
        require(not (mask[:edge].any() or mask[-edge:].any() or mask[:, :edge].any() or mask[:, -edge:].any()),
                "Silhouette touches image margin")
        masks.append(mask)
    for first, second in combinations(masks, 2):
        require(not np.any(first & second), "Silhouettes overlap")
    return [round(mask.sum().item() / samples ** 2, 2) for mask in masks]


def contact_sheet(data, records, path):
    image = Image.new("RGB", (906, 1065), "#f7f7f7")
    draw = ImageDraw.Draw(image)
    draw.text((10, 6), "Matched scenes | each column shows the same scene ID in both conditions", fill="black")
    for row, bits in enumerate(TRUTHS):
        selected = [record for record in records if record["truth"] == bits][:4]
        draw.text((10, 44 + row * 258), f"A B = {bits}\n\nClean", fill="black")
        draw.text((10, 160 + row * 258), "Distractors", fill="black")
        for col, record in enumerate(selected):
            draw.text((108 + col * 196, 27 + row * 258), record["id"], fill="black")
            for index, condition in enumerate(("clean", "distractors")):
                with Image.open(data / record[condition]["path"]) as src:
                    src.thumbnail((190, 111))
                    image.paste(src, (108 + col * 196, 42 + row * 258 + index * 116))
    image.save(path)


def render_check(job):
    data, scene = job
    params = scene["render"]
    objects = [object_from(obj) for obj in scene["objects"]]
    expected = rt.render(objects, camera_from(params["camera"]), params["samples"], lights=params["lights"])
    path = data / scene["path"]
    with Image.open(path) as source:
        rgb = np.asarray(source)
    # Permit one RGB level from platform-specific floating point.
    require(np.max(np.abs(expected.astype(np.int16) - rgb)) <= 1, f"Pixel replay mismatch: {path}")


def geometry_check(scene):
    return verify_geometry(scene["objects"], scene["render"])


def validate(data, replay=False, workers=4):
    meta = read(data / "scenes.json")
    config, records = meta["config"], meta["scenes"]
    require(config == read(ROOT / "config.json"), "Scene and repository configurations differ")
    counts = Counter(record["truth"] for record in records)
    require(counts == dict.fromkeys(TRUTHS, config["images_per_truth"]), f"Unexpected scene counts: {counts}")
    require(len({record["id"] for record in records}) == len(records), "Duplicate IDs")
    require(len({record["seed"] for record in records}) == len(records), "Duplicate scene seeds")
    replay_jobs = []
    distractors = defaultdict(Counter)
    seen = {"clean": {}, "distractors": {}}
    empty_duplicates = 0
    for record in records:
        image_id, bits = record["id"], record["truth"]
        clean, full = record["clean"], record["distractors"]
        require(clean["render"] == full["render"], f"Render mismatch: {image_id}")
        params = full["render"]
        width, height = params["camera"]["width"], params["camera"]["height"]
        require((width, height, params["samples"]) == tuple(config["render"][k] for k in ("width", "height", "samples")),
                f"Resolution or supersampling mismatch: {image_id}")
        require(len(full["objects"]) == 3, f"Full scene count: {image_id}")
        for obj in full["objects"]:
            require(obj["material"] in rt.MATERIALS and obj["size"] in rt.SIZES
                    and obj["3d_coords"][2] == rt.SIZES[obj["size"]], f"Invalid object metadata: {image_id}")
        targets = [obj for obj in full["objects"] if (obj["color"], obj["shape"]) in ATOMS]
        require(targets == clean["objects"] and len(targets) == bits.count("1"), f"Target mismatch: {image_id}")
        require(truth(clean["objects"]) == truth(full["objects"]) == bits, f"Truth mismatch: {image_id}")
        pairs = [(obj["color"], obj["shape"]) for obj in full["objects"] if obj not in targets]
        require(all(pair in COLORS_SHAPES for pair in pairs) and len(set(pairs)) == len(pairs),
                f"Invalid distractor: {image_id}")
        distractors[bits].update("_".join(pair) for pair in pairs)
        for condition in seen:
            scene = record[condition]
            require(scene["path"] == f"{condition}/{image_id}.png", f"Wrong path: {image_id}")
            path = data / scene["path"]
            require(digest(path.read_bytes()) == scene["sha256"], f"File checksum mismatch: {path}")
            with Image.open(path) as src:
                src.verify()
            with Image.open(path) as src:
                require(src.mode == "RGB" and src.size == (width, height), f"Image format mismatch: {path}")
                rgb = np.asarray(src)
                pixel_hash = digest(rgb.tobytes())
            if pixel_hash in seen[condition]:
                require(condition == "clean" and bits == seen[condition][pixel_hash] == "00", f"Duplicate pixels: {path}")
                empty_duplicates += 1
            seen[condition][pixel_hash] = bits
            if replay or (condition == "clean" and bits == "00"):
                replay_jobs.append((data, scene))
    for condition in seen:
        paths = {path.relative_to(data).as_posix() for path in (data / condition).glob("*.png")}
        require(paths == {row[condition]["path"] for row in records}, f"Unexpected files: {condition}")
    with ProcessPoolExecutor(workers) as pool:
        areas = [area for scene_areas in pool.map(geometry_check, (row["distractors"] for row in records), chunksize=4)
                 for area in scene_areas]
        print(f"Validated all {len(areas)} object silhouettes, checking {len(replay_jobs)} rendered images", flush=True)
        for index, _ in enumerate(pool.map(render_check, replay_jobs, chunksize=2), 1):
            if index % 80 == 0:
                print(f"Replayed {index} images", flush=True)
    report = {
        "matched_pairs": len(records), "images_per_condition": len(records), "truth_counts_per_condition": counts,
        "empty_duplicates": empty_duplicates, "minimum_silhouette_area_px": min(areas),
        "silhouette_overlap_count": 0, "silhouettes_within_margin": len(areas),
        "silhouette_margin_px": 3, "replayed_all_pixels": replay, "replayed_empty_images": counts["00"],
        "distractor_pair_frequencies_by_truth": distractors,
    }
    write(data / "validation_report.json", report)
    contact_sheet(data, records, data / "matched_contact_sheet.png")
    print(f"Validated {len(records)} matched pairs. Smallest silhouette: {min(areas):.1f} px²")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--replay", action="store_true", help="Re-render every image and compare RGB pixels")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    validate(args.data, args.replay, args.workers)

