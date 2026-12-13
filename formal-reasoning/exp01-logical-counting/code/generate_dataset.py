"""Generate paired scenes using Roshan Singh's CLEVR-style NumPy renderer."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import math
import os
from pathlib import Path
import random

# Limit BLAS threads before importing NumPy. Independent scenes use processes.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from PIL import Image

from common import ATOMS, ROOT, TRUTHS, digest, read, write
from renderer import raytracer as rt

COLORS_SHAPES = tuple(pair for pair in itertools.product(rt.COLORS, rt.SHAPES) if pair not in ATOMS)
LOOK_AT = (0.0, 0.0, 0.55)
FOV = 34.0


def camera_from(parameters):
    return rt.Camera(**parameters)


def object_from(obj):
    x, y, _ = obj["3d_coords"]
    return rt.Object3D(obj["shape"], obj["size"], obj["color"], obj["material"], x, y, obj["rotation"])


def place_slots(rng, camera):
    # A circumscribed sphere covers every allowed shape at a given size,
    # so placement and rejection never depend on colour or shape.
    for _ in range(20000):
        sizes = [rng.choice(tuple(rt.SIZES)) for _ in range(3)]
        centers = [(rng.uniform(-2.9, 2.9), rng.uniform(-2.9, 2.9), rt.SIZES[size]) for size in sizes]
        if any(math.dist(a[:2], b[:2]) < math.sqrt(2) * (a[2] + b[2]) + 0.25
               for a, b in itertools.combinations(centers, 2)):
            continue
        directions = [center - camera.pos for center in centers]
        depths = [float(v @ camera.forward) for v in directions]
        if min(depths) <= 0:
            continue
        # A common normalized vertical scale gives isotropic screen coordinates.
        discs = []
        aspect = camera.width / camera.height
        for v, depth, center in zip(directions, depths, centers):
            radius = math.sqrt(3) * center[2]
            x = float(v @ camera.right) / depth
            y = float(v @ camera.up) / depth
            # Conservative tangent projection of a bounding sphere.
            pad = radius * (1 + math.hypot(x, y)) / (depth - radius) / camera.tan_half
            discs.append((x / camera.tan_half, y / camera.tan_half, pad))
        if any(abs(x) + pad > aspect - 0.03 or abs(y) + pad > 0.97 for x, y, pad in discs):
            continue
        if any(math.dist(a[:2], b[:2]) < a[2] + b[2] + 0.035
               for a, b in itertools.combinations(discs, 2)):
            continue
        return [(size, x, y, rng.choice(rt.MATERIALS), rng.uniform(0, 2 * math.pi))
                for size, (x, y, _) in zip(sizes, centers)]
    raise RuntimeError("Unable to place three shape-independent slots")


def generate_pair(job):
    output, settings, image_id, bits, seed = job
    rng = random.Random(seed)
    base = rt.Camera(width=settings["width"], height=settings["height"])
    camera = rt.jitter_camera(rng, base, settings["camera_jitter"])
    lights = rt.jitter_lights(rng, settings["light_jitter"])
    slots = place_slots(rng, camera)
    candidates = [pair for pair, bit in zip(ATOMS, bits) if bit == "1"]
    candidates.extend(rng.sample(COLORS_SHAPES, 3 - len(candidates)))
    rng.shuffle(candidates)
    full = []
    for (color, shape), (size, x, y, material, yaw) in zip(candidates, slots):
        full.append(rt.Object3D(shape, size, color, material, x, y, yaw))
    clean = [obj for obj in full if (obj.color, obj.shape) in ATOMS]
    parameters = {
        "camera": {"pos": camera.pos.tolist(), "look_at": LOOK_AT, "fov_deg": FOV,
                   "width": camera.width, "height": camera.height},
        "lights": [(pos.tolist(), intensity) for pos, intensity in lights],
        "samples": settings["samples"],
        "background": "Roshan renderer standard floor, sky and ambient",
    }
    record = {"id": image_id, "truth": bits, "seed": seed}
    for condition, objects in (("clean", clean), ("distractors", full)):
        relative = f"{condition}/{image_id}.png"
        path = output / relative
        rgb = rt.render(objects, camera_from(parameters["camera"]), samples=settings["samples"], lights=lights)
        Image.fromarray(rgb).save(path, optimize=False)
        record[condition] = {"path": relative, "sha256": digest(path.read_bytes()),
                             "render": parameters, "objects": [obj.to_dict() for obj in objects]}
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "data")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    config = read(ROOT / "config.json")
    rng = random.Random(config["scene_seed"])
    assignments = list(TRUTHS) * config["images_per_truth"]
    rng.shuffle(assignments)
    jobs = [(args.out, config["render"], f"scene-{index:03}", bits, rng.getrandbits(64))
            for index, bits in enumerate(assignments)]
    for condition in ("clean", "distractors"):
        (args.out / condition).mkdir(parents=True, exist_ok=True)
    records = []
    with ProcessPoolExecutor(args.workers) as pool:
        for record in pool.map(generate_pair, jobs, chunksize=2):
            records.append(record)
            if len(records) % 40 == 0:
                print(f"Rendered {len(records)} matched pairs", flush=True)
    write(args.out / "scenes.json", {"config": config, "scenes": records})


if __name__ == "__main__":
    main()

