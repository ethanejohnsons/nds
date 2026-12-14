#!/usr/bin/env python3
"""Download ~4,000 real human 28x28 drawings per class from Google Quick, Draw! using HTTP range requests."""
import urllib.request
import urllib.parse
import struct
import numpy as np
from pathlib import Path

CATEGORIES = [
    "cat", "house", "tree", "car",
    "star", "sun", "fish", "apple",
    "clock", "umbrella", "airplane", "lightning",
    "flower", "smiley face", "mug", "sword"
]

OUT_DIR = Path("/home/ethan/.gemini/antigravity/scratch/nds-toolkit/scripts/quickdraw")
OUT_DIR.mkdir(parents=True, exist_ok=True)
N_PER_CLASS = 6500  # 6000 train + 500 val

def fetch_category(cat: str) -> np.ndarray:
    url = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/" + urllib.parse.quote(cat) + ".npy"
    # Read header + N_PER_CLASS * 784 bytes + slack
    end_byte = 512 + N_PER_CLASS * 784
    req = urllib.request.Request(url, headers={"Range": f"bytes=0-{end_byte}"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = resp.read()
    # Parse NPY header (v1.0 or v2.0)
    assert raw[:6] == b"\x93NUMPY", f"Bad NPY magic for {cat}"
    major, minor = raw[6], raw[7]
    if major == 1:
        hlen = struct.unpack("<H", raw[8:10])[0]
        data_off = 10 + hlen
    else:
        hlen = struct.unpack("<I", raw[8:12])[0]
        data_off = 12 + hlen
    arr = np.frombuffer(raw, dtype=np.uint8, offset=data_off, count=N_PER_CLASS * 784)
    return arr.reshape((N_PER_CLASS, 784)).copy()

def main():
    all_x = []
    all_y = []
    for idx, cat in enumerate(CATEGORIES):
        arr = fetch_category(cat)
        all_x.append(arr)
        all_y.append(np.full(len(arr), idx, dtype=np.uint8))
        print(f"[{idx:2d}/16] {cat:12s}: {arr.shape} mean={arr.mean():.1f}")

    X = np.concatenate(all_x, axis=0)
    y = np.concatenate(all_y, axis=0)
    (OUT_DIR / "x_uint8.bin").write_bytes(X.tobytes())
    (OUT_DIR / "y_uint8.bin").write_bytes(y.tobytes())
    print(f"Saved dataset: X={X.shape} ({X.nbytes/1e6:.1f} MB), y={y.shape}")

if __name__ == "__main__":
    main()
