import contextlib
import hashlib
import json
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def key(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:20]


@contextlib.contextmanager
def artifact(dest, recipe):
    """Publish whole directories by rename. Serialize producers of the same version."""
    import fcntl

    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest.with_suffix(".lock"), "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if dest.exists():
            if read(dest / "manifest.json")["recipe"] != recipe:
                raise ValueError(f"Recipe mismatch in {dest}")
            yield None
            return
        with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".building-") as tmp:
            out = Path(tmp) / "output"
            out.mkdir()
            yield out
            if read(out / "manifest.json")["recipe"] != recipe:
                raise ValueError("Incomplete artifact")
            os.rename(out, dest)


def manifest(out, recipe, **stats):
    hashes = {p.name: digest(p) for p in sorted(out.iterdir()) if p.is_file()}
    write(out / "manifest.json", dict(recipe=recipe, sha256=hashes, **stats))
