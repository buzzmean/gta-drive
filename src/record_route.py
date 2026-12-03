import argparse
import ctypes
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from .capture import LiveScreenCapture, rectangle, crop
from .route_follower import signature


def main():
    parser = argparse.ArgumentParser(description="Pause/Break starts recording, F10 saves.")
    parser.add_argument("output", type=Path)
    parser.add_argument("--minimap", type=rectangle, required=True)
    parser.add_argument("--region", type=rectangle)
    args = parser.parse_args()
    key = ctypes.windll.user32.GetAsyncKeyState
    frames, turns = [], []
    print("Focus GTA. Pause/Break starts recording. F10 saves.")
    with LiveScreenCapture(args.region) as capture:
        while not key(0x13) & 0x8000:
            if key(0x79) & 0x8000:
                return
            time.sleep(.025)
        while not key(0x79) & 0x8000:
            frames.append(signature(crop(capture.read(), args.minimap)))
            turns.append(int(bool(key(ord("D")) & 0x8000))-int(bool(key(ord("A")) & 0x8000)))
            time.sleep(.18)
    if len(frames) < 2:
        raise SystemExit("Route needs at least two samples.")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=args.output.parent, delete=False) as tmp:
        name = tmp.name
        try:
            np.savez_compressed(tmp, signatures=np.stack(frames), steering=np.array(turns),
                                roi=np.array(args.minimap))
        except BaseException:
            tmp.close()
            os.unlink(name)
            raise
    os.replace(name, args.output)
    print(f"Saved {len(frames)} samples to {args.output}")


if __name__ == "__main__":
    main()
