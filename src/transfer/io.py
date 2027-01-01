"""Study paths and trusted, versioned local inputs. No model imports."""
from pathlib import Path
from hashlib import sha256
import hashlib
import json
import os
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/transfer"
DATA = ROOT / "data/transfer"
OUT = ROOT / "results/transfer"
CKPT = ROOT / "checkpoints/transfer"


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(array):
    return sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def write(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf8")
    os.replace(part, path)


def store(path, **arrays):
    path.parent.mkdir(exist_ok=True, parents=True)
    part = path.with_name(path.name + ".part")
    with part.open("wb") as dest:
        np.savez_compressed(dest, **arrays)
    os.replace(part, path)


def read(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def require(predicate, message):
    if not predicate:
        raise ValueError(message)


SOURCES = load(CONFIG/"sources.json")
NAMES = tuple(SOURCES["sources"])


def raw(name, download=False):
    base = ROOT/"data/beauty/raw" if name in ("reviews_Beauty_5.json.gz", "meta_Beauty.json.gz") else DATA/"raw"
    f = base/name
    expected = SOURCES["sha256"][name]
    if not f.exists() and download:
        from urllib.request import urlopen
        import shutil
        url = SOURCES["rating_url" if name.endswith(".csv") else "review_url"] + name
        base.mkdir(exist_ok=True, parents=True)
        with tempfile.NamedTemporaryFile(dir=base, delete=False) as temp:
            with urlopen(url, timeout=180) as body:
                shutil.copyfileobj(body, temp, length=1048576)
        tmp = Path(temp.name)
        require(sha(tmp) == expected, f"Unexpected archive {name}")
        tmp.replace(f)
    require(sha(f) == expected, f"Unexpected archive {name}")
    return f


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    for filename in SOURCES["sha256"]:
        print("Verified", raw(filename, args.download).name)
