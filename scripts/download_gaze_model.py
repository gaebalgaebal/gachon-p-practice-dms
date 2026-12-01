"""Download and verify the official OpenVINO gaze-estimation-adas-0002 model."""

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen


BASE = ("https://storage.openvinotoolkit.org/repositories/open_model_zoo/2023.0/"
        "models_bin/1/gaze-estimation-adas-0002/FP16/gaze-estimation-adas-0002")
FILES = {
    "gaze-estimation-adas-0002.xml": (BASE + ".xml", "bc94af22a5185271fbb4b66fd26b6eadead6a2c07f40e063fdeb7bcb22deb84d"),
    "gaze-estimation-adas-0002.bin": (BASE + ".bin", "780f9b184f91967c0fb6a925d6f7b8841931d52e44cfab60e3cce3560072b2d6"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("models"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in FILES.items():
        destination = args.output / name
        payload = urlopen(url, timeout=60).read()
        digest = hashlib.sha256(payload).hexdigest()
        if digest != expected:
            raise RuntimeError(f"Checksum mismatch for {name}: {digest}")
        destination.write_bytes(payload)
        print(f"{destination}: {digest}")


if __name__ == "__main__":
    main()
