"""Pick full-frame shelf polygons on a frozen camera/video frame."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Click polygon vertices; N commits a shelf, S saves, Q cancels, Backspace undoes a point.")
    parser.add_argument("--source", default="0")
    parser.add_argument("--output", default="phase456/shelves.local.json")
    parser.add_argument("--camera", default="default")
    parser.add_argument("--rectangles", action="store_true",
                        help="Simpler mode: click top-left then bottom-right for each shelf.")
    args = parser.parse_args()
    path = Path(args.output)
    if path.exists():
        raise FileExistsError(f"Choose a new config path; already exists: {path}")
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Could not open {source}")
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError("No frame available")
    finally:
        cap.release()
    height, width = frame.shape[:2]
    points, shelves = [], []
    mode = "rectangles" if args.rectangles else "polygons"
    window = "Shelf zones: click points | N next shelf | S save | Q cancel"
    print(f"Opened calibration frame: {width}x{height}")
    if args.rectangles:
        print("Rectangle mode: click top-left then bottom-right for each product shelf. Press N after each shelf, then S to save.")
    else:
        print("Polygon mode: click shelf corners in order. Press N after each shelf, then S to save.")

    def click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append([x, y])

    def commit():
        if args.rectangles:
            if len(points) != 2:
                print("Rectangle mode needs exactly two clicks: top-left then bottom-right.")
                return False
            (x1, y1), (x2, y2) = points
            left, right = sorted((x1, x2))
            top, bottom = sorted((y1, y2))
            polygon = [[left, top], [right, top], [right, bottom], [left, bottom]]
        else:
            if len(points) < 3:
                print("Select at least three vertices.")
                return False
            polygon = points.copy()
        if abs(cv2.contourArea(np.asarray(polygon, np.float32))) < 1:
            print("Polygon needs a nonzero area.")
            return False
        shelves.append({"shelf_id": f"shelf_{len(shelves) + 1}", "polygon": polygon})
        points.clear()
        return True

    try:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, min(width, 1100), min(height, 750))
        cv2.setMouseCallback(window, click)
        while True:
            canvas = frame.copy()
            for shelf in shelves:
                poly = np.asarray(shelf["polygon"], np.int32)
                cv2.polylines(canvas, [poly], True, (0, 220, 100), 2)
                cv2.putText(canvas, shelf["shelf_id"], tuple(poly[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 100), 2)
            if points:
                if args.rectangles and len(points) == 2:
                    cv2.rectangle(canvas, tuple(points[0]), tuple(points[1]), (0, 200, 255), 2)
                else:
                    cv2.polylines(canvas, [np.asarray(points, np.int32)], False, (0, 200, 255), 2)
                for point in points:
                    cv2.circle(canvas, tuple(point), 4, (0, 200, 255), -1)
            cv2.imshow(window, canvas)
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                print("Calibration cancelled; no shelf configuration was saved.")
                break
            if key in (8, 127) and points:
                points.pop()
            if key in (ord("n"), ord("N")):
                commit()
            if key in (ord("s"), ord("S")):
                if points and not commit():
                    continue
                if not shelves:
                    print("Select at least one shelf.")
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("x", encoding="utf-8") as handle:
                    json.dump({"cameras": {args.camera: {"frame_size": [width, height], "shelves": shelves}}}, handle, indent=2)
                print(f"Saved {len(shelves)} shelf polygons for {width}x{height}: {path}")
                break
    except KeyboardInterrupt:
        print("Cancelled; no configuration saved.")
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
