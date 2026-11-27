"""Step 9 - Live webcam demo. Place ONE item inside the green guide box.

SPACE = count item, Q = quit.  Uses the trained YOLOv8 classifier only; no hard-coded
colour rules and no fake confidence values.
"""
import argparse
import sys
import time
from collections import Counter, defaultdict, deque

import cv2
from ultralytics import YOLO

from waste_common import BIN_MAPPING, CLASSES, MODELS_DIR

WINDOW = 7          # frames used for smoothing
THRESHOLD = 0.60    # below this -> "UNCERTAIN"


def open_camera(index):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if sys.platform.startswith("win") \
        else cv2.VideoCapture(index)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError("Unable to open webcam.")
    return cap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()

    path = MODELS_DIR / "yolo_best.pt"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run 06_train_yolo.py first.")
    model = YOLO(str(path))
    cap = open_camera(args.camera)
    history = deque(maxlen=WINDOW)
    counts, total, prev = defaultdict(int), 0, time.time()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera frame unavailable.")
                break
            h, w = frame.shape[:2]
            bw, bh = int(w * 0.45), int(h * 0.65)
            x1, y1 = (w - bw) // 2, (h - bh) // 2
            roi = frame[y1:y1 + bh, x1:x1 + bw]

            r = model.predict(roi, imgsz=224, verbose=False)[0]
            history.append((r.names[int(r.probs.top1)].lower(), float(r.probs.top1conf)))
            label = Counter(c for c, _ in history).most_common(1)[0][0]
            conf = sum(p for c, p in history if c == label) / sum(1 for c, _ in history if c == label)
            uncertain = conf < THRESHOLD
            shown = "UNCERTAIN" if uncertain else label.upper()
            bin_name = "-" if uncertain else BIN_MAPPING.get(label, "General Waste Bin")

            now = time.time()
            fps, prev = 1.0 / max(now - prev, 1e-6), now
            color = (0, 165, 255) if uncertain else (0, 255, 0)
            cv2.rectangle(frame, (x1, y1), (x1 + bw, y1 + bh), color, 3)
            cv2.rectangle(frame, (10, 10), (560, 130), (0, 0, 0), -1)
            cv2.putText(frame, f"Waste: {shown} ({conf * 100:.1f}%)", (25, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.putText(frame, f"Bin: {bin_name}", (25, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
            cv2.putText(frame, f"FPS: {fps:.1f} | Counted: {total}", (25, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(frame, "SPACE: count | Q: quit", (20, h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.imshow("Smart Waste Segregation", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(" ") and not uncertain:
                counts[label] += 1
                total += 1
                print(f"Counted: {label.upper()} | total {total}")
            elif key in (ord("q"), ord("Q")):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print("\n" + "=" * 45 + "\nWASTE SEGREGATION REPORT\n" + "=" * 45)
    print(f"Total items counted: {total}")
    for c in CLASSES:
        print(f"{c.capitalize():<12}: {counts[c]}  -> {BIN_MAPPING[c]}")


if __name__ == "__main__":
    main()
