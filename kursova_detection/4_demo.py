"""
КРОК 4. Демонстрація в реальному часі (для менторки і захисту).

Відкриває вебкамеру або відеофайл і обводить людей рамками.
Під час роботи:
  1 — Haar     2 — HOG+SVM     3 — SSD MobileNet     4 — YOLOv8n     5 — Faster R-CNN
  пробіл — пауза (зупинити кадр і порівняти на ньому всі методи)
  s — зберегти скріншот        q або Esc — вихід
Угорі видно назву методу і швидкість (FPS) — так наочно видно різницю.

Запуск:
  python 4_demo.py                       (вебкамера)
  python 4_demo.py --source video.mp4    (відеофайл)
"""
import argparse
import time
from pathlib import Path

import cv2

from detectors import ALL_METHODS, create_detector


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0", help="0 = вебкамера, або шлях до відео")
    parser.add_argument("--method", default="yolo", choices=ALL_METHODS)
    parser.add_argument("--width", type=int, default=640, help="ширина кадру для обробки")
    args = parser.parse_args()

    print("Завантажую всі методи (перший раз може зайняти хвилину)...")
    detectors = [create_detector(k) for k in ALL_METHODS]
    current = ALL_METHODS.index(args.method)

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print("Не вдалося відкрити джерело відео:", args.source)
        return

    shots = Path("results") / "screenshots"
    fps = 0.0
    paused = False
    raw = None          # поточний кадр без рамок
    done_for = None     # для якого методу вже пораховано поточний кадр
    dets = []
    print("Готово! 1-5 — метод, пробіл — пауза, s — скріншот, q — вихід.")
    while True:
        if not paused or raw is None:
            ok, raw = cap.read()
            if not ok:
                if isinstance(source, str):        # відео закінчилось — з початку
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    raw = None
                    continue
                break
            scale = args.width / raw.shape[1]
            raw = cv2.resize(raw, (args.width, int(raw.shape[0] * scale)))
            done_for = None

        det = detectors[current]
        if done_for != current:                    # на паузі не рахуємо той самий кадр двічі
            t0 = time.perf_counter()
            dets = det.detect(raw)
            dt = time.perf_counter() - t0
            fps = 1 / dt if fps == 0 else 0.9 * fps + 0.1 / dt   # згладжене значення
            done_for = current
        frame = raw.copy()

        people = 0
        for x1, y1, x2, y2, s in dets:
            if s < det.threshold:
                continue
            people += 1
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), det.color, 2)
            if det.threshold > 0 and (y2 - y1) > 60:   # над дрібними рамками цифри не пишемо
                cv2.putText(frame, f"{s:.2f}", (int(x1) + 3, int(y1) + 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, det.color, 1)

        cv2.rectangle(frame, (0, 0), (frame.shape[1], 34), (0, 0, 0), -1)
        cv2.putText(frame, f"[{current + 1}] {det.name} | {fps:.1f} FPS | people: {people}",
                    (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        shown = frame.copy()   # напис PAUSE лише на екрані, не на скріншоті
        if paused:
            cv2.putText(shown, "PAUSE", (shown.shape[1] - 95, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        cv2.imshow("Object detection demo (1-5: method, space: pause, s: screenshot, q: quit)",
                   shown)

        key = cv2.waitKey(30 if paused else 1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord(" "):
            paused = not paused
        if ord("1") <= key <= ord("5") and key - ord("1") != current:
            current = key - ord("1")
            fps = 0.0
        if key == ord("s"):
            shots.mkdir(parents=True, exist_ok=True)
            path = shots / f"{det.name.replace(' ', '_')}_{int(time.time())}.jpg"
            cv2.imwrite(str(path), frame)
            print("Скріншот:", path)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
