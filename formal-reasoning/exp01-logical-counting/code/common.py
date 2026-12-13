import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRUTHS = ("00", "01", "10", "11")
ATOMS = (("green", "cube"), ("blue", "sphere"))
TABLE = {
    "AND": {"11"}, "OR": {"01", "10", "11"}, "XOR": {"01", "10"},
    "NAND": {"00", "01", "10"}, "NOR": {"00"}, "XNOR": {"00", "11"},
    "IMPLIES": {"00", "01", "11"},
}
LABELS = {op: f"A {op} B" for op in TABLE}
LABELS["IMPLIES"] = "A implies B"
OPERANDS = (
    "Let A mean that a green cube is present in an image.\n"
    "Let B mean that a blue sphere is present in an image."
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8", newline="\n")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def truth(objects):
    attributes = {(obj["color"], obj["shape"]) for obj in objects}
    return "".join(str(int(atom in attributes)) for atom in ATOMS)


def verify_tables():
    # Compute each truth table using Boolean operations independent of TABLE.
    computed = {op: set() for op in TABLE}
    for bits in TRUTHS:
        a, b = map(int, bits)
        values = (a & b, a | b, a ^ b, not (a & b), not (a | b), a == b, a <= b)
        for op, value in zip(computed, values):
            if value:
                computed[op].add(bits)
    if computed != TABLE:
        raise ValueError(f"Truth tables disagree: {computed}")

