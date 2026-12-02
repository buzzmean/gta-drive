"""Optional screenshot tool for selecting and checking a custom speed ROI."""
import argparse

import cv2

from .capture import rectangle
from .speedometer import Speedometer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--speed-roi", type=rectangle)
    args = parser.parse_args()
    frame = cv2.imread(args.image)
    if frame is None:
        parser.error("Cannot read screenshot")
    roi = args.speed_roi
    if roi is None:
        window = "Select speed digits"
        roi = cv2.selectROI(window, frame, showCrosshair=True, fromCenter=False)
        cv2.destroyWindow(window)
        if not all(roi[2:]):
            return
    print("--speed-roi " + ",".join(map(str, roi)))
    speed = Speedometer(roi).read(frame)
    print(f"Speed: {speed if speed is not None else '?'} km/h")


if __name__ == "__main__":
    main()
