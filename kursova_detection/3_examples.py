"""
КРОК 3. Наочні приклади для звіту й презентації.

Для кількох фото малює результат кожного методу поруч:
  зелена тонка рамка  — де людина насправді (правильна розмітка);
  кольорова товста    — що знайшов метод.
Картинки зберігаються в results/examples/.

Запуск:  python 3_examples.py
         python 3_examples.py --n 10      (більше прикладів)
"""
import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

from detectors import ALL_METHODS, create_detector

DATA = Path("data")
OUT = Path("results") / "examples"
TILE_W = 420


def draw(img, gt_boxes, dets, det):
    canvas = img.copy()
    for x1, y1, x2, y2 in gt_boxes:
        cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 1)
    shown = [d for d in dets if d[4] >= det.threshold]
    for x1, y1, x2, y2, s in shown:
        cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)), det.color, 3)
        if det.threshold > 0 and (y2 - y1) > 60:  # впевненість лише над великими рамками
            cv2.putText(canvas, f"{s:.2f}", (int(x1) + 3, int(y1) + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, det.color, 2)
    scale = TILE_W / canvas.shape[1]
    canvas = cv2.resize(canvas, (TILE_W, int(canvas.shape[0] * scale)))
    canvas = cv2.copyMakeBorder(canvas, 36, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(canvas, f"{det.name}: {len(shown)}", (8, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2)
    return canvas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=6)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    with open(DATA / "ground_truth.json", encoding="utf-8") as f:
        gt = json.load(f)
    chosen = random.Random(7).sample(gt, min(args.n, len(gt)))

    print("Завантажую методи...")
    detectors = [create_detector(k) for k in ALL_METHODS]

    for i, item in enumerate(chosen, 1):
        img = cv2.imread(str(DATA / "images" / item["file"]))
        tiles = [draw(img, item["boxes"], d.detect(img), d) for d in detectors]
        # оригінал з розміткою — першою плиткою
        original = img.copy()
        for x1, y1, x2, y2 in item["boxes"]:
            cv2.rectangle(original, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 3)
        scale = TILE_W / original.shape[1]
        original = cv2.resize(original, (TILE_W, int(original.shape[0] * scale)))
        original = cv2.copyMakeBorder(original, 36, 4, 4, 4, cv2.BORDER_CONSTANT,
                                      value=(255, 255, 255))
        cv2.putText(original, f"Ground truth: {len(item['boxes'])}", (8, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2)
        tiles.insert(0, original)

        # сітка 2 x 3
        blank = np.full_like(tiles[0], 255)
        while len(tiles) % 3:
            tiles.append(blank)
        rows = [np.hstack(tiles[j:j + 3]) for j in range(0, len(tiles), 3)]
        grid = np.vstack(rows)
        path = OUT / f"example_{i}.jpg"
        cv2.imwrite(str(path), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print("Збережено:", path)

    print("Наступний крок (демонстрація): python 4_demo.py")


if __name__ == "__main__":
    main()
