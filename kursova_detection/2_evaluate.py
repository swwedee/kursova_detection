"""
КРОК 2. Головний експеримент: порівняння методів.

Що робить:
  1. Проганяє кожен метод по всіх тестових фото.
  2. Міряє час обробки кожного фото -> швидкість (FPS).
  3. Порівнює рамки методу з правильними -> AP, Precision, Recall, F1.
  4. Зберігає таблицю results/results.csv і графіки в папку results/.

Запуск:
  python 2_evaluate.py                      (усі 5 методів)
  python 2_evaluate.py --methods yolo ssd   (лише вибрані)
  python 2_evaluate.py --limit 20           (швидка перевірка на 20 фото)

Результати накопичуються: можна запускати методи по черзі,
таблиця і графіки щоразу оновлюються для всіх уже порахованих методів.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from detectors import ALL_METHODS, create_detector  # noqa: E402
from metrics import evaluate  # noqa: E402

DATA = Path("data")
RESULTS = Path("results")
ORDER = ["Haar", "HOG+SVM", "SSD MobileNet", "YOLOv8n", "Faster R-CNN"]


def bgr_to_mpl(c):
    return (c[2] / 255, c[1] / 255, c[0] / 255)


def thin_curve(xs, ys, n=300):
    """Зменшує кількість точок кривої, щоб файл був невеликим."""
    if len(xs) <= n:
        return xs, ys
    idx = np.linspace(0, len(xs) - 1, n).astype(int)
    return [xs[i] for i in idx], [ys[i] for i in idx]


def run_method(key, gt):
    det = create_detector(key)
    first = cv2.imread(str(DATA / "images" / gt[0]["file"]))
    for _ in range(3):           # "розігрів": перші запуски завжди повільніші
        det.detect(first)

    all_dets, times = [], []
    for item in tqdm(gt, desc=f"{det.name:<14}"):
        img = cv2.imread(str(DATA / "images" / item["file"]))
        t0 = time.perf_counter()
        dets = det.detect(img)
        times.append(time.perf_counter() - t0)
        all_dets.append(dets)

    m = evaluate(all_dets, [g["boxes"] for g in gt], iou_thr=0.5, score_thr=det.threshold)
    ms = 1000 * float(np.mean(times))
    rc, pc = thin_curve(m["recall_curve"], m["precision_curve"])
    result = {
        "method": det.name,
        "color": list(det.color),
        "ap50": m["ap"],
        "precision": m["precision"],
        "recall": m["recall"],
        "f1": m["f1"],
        "tp": m["tp"], "fp": m["fp"], "fn": m["fn"],
        "ms_per_image": ms,
        "fps": 1000 / ms,
        "size_mb": det.size_mb(),
        "n_images": len(gt),
        "recall_curve": rc,
        "precision_curve": pc,
    }
    with open(RESULTS / f"detections_{key}.json", "w", encoding="utf-8") as f:
        json.dump({g["file"]: d for g, d in zip(gt, all_dets)}, f)
    return result


def save_table(results):
    cols = [("method", "Метод"), ("ap50", "AP@0.5"), ("precision", "Precision"),
            ("recall", "Recall"), ("f1", "F1"), ("tp", "TP"), ("fp", "FP"), ("fn", "FN"),
            ("ms_per_image", "Час на фото, мс"), ("fps", "FPS"), ("size_mb", "Розмір моделі, МБ")]
    with open(RESULTS / "results.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow([c[1] for c in cols])
        for r in results:
            w.writerow([f"{r[k]:.3f}".replace(".", ",") if isinstance(r[k], float) else r[k]
                        for k, _ in cols])

    print("\n" + "=" * 86)
    print(f"{'Метод':<15}{'AP@0.5':>8}{'Precision':>11}{'Recall':>9}{'F1':>7}"
          f"{'мс/фото':>10}{'FPS':>8}{'Розмір, МБ':>13}")
    print("-" * 86)
    for r in results:
        print(f"{r['method']:<15}{r['ap50']:>8.3f}{r['precision']:>11.3f}{r['recall']:>9.3f}"
              f"{r['f1']:>7.3f}{r['ms_per_image']:>10.1f}{r['fps']:>8.1f}{r['size_mb']:>13.2f}")
    print("=" * 86)


def save_plots(results):
    names = [r["method"] for r in results]
    colors = [bgr_to_mpl(r["color"]) for r in results]

    def bar(key, title, ylabel, fname, fmt):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        vals = [r[key] for r in results]
        bars = ax.bar(names, vals, color=colors)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt.format(v),
                    ha="center", va="bottom", fontsize=10)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(RESULTS / fname, dpi=150)
        plt.close(fig)

    bar("ap50", "Точність виявлення людей (AP при IoU ≥ 0.5)", "AP@0.5", "ap.png", "{:.2f}")
    bar("fps", "Швидкість на процесорі ноутбука", "Кадрів за секунду (FPS)", "fps.png", "{:.1f}")
    bar("size_mb", "Розмір моделі", "МБ", "size.png", "{:.1f}")

    # головний графік: точність vs швидкість
    fig, ax = plt.subplots(figsize=(8, 5))
    for r, c in zip(results, colors):
        ax.scatter(r["fps"], r["ap50"], s=140, color=c, zorder=3)
        ax.annotate(r["method"], (r["fps"], r["ap50"]), textcoords="offset points",
                    xytext=(8, 6), fontsize=10)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50, 100])
    ax.set_xlabel("Швидкість, FPS (логарифмічна шкала)  →  швидше")
    ax.set_ylabel("Точність, AP@0.5  →  точніше")
    ax.set_title("Компроміс «точність – швидкість»")
    ax.grid(alpha=0.3, which="both")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(RESULTS / "accuracy_vs_speed.png", dpi=150)
    plt.close(fig)

    # криві Precision–Recall
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for r, c in zip(results, colors):
        ax.plot(r["recall_curve"], r["precision_curve"], color=c, lw=2,
                label=f"{r['method']} (AP={r['ap50']:.2f})")
    ax.set_xlabel("Recall (яку частку людей знайдено)")
    ax.set_ylabel("Precision (яка частка знахідок правильна)")
    ax.set_title("Криві Precision–Recall")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(RESULTS / "pr_curves.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", default=ALL_METHODS, choices=ALL_METHODS)
    parser.add_argument("--limit", type=int, default=None, help="взяти лише перші N фото")
    args = parser.parse_args()

    RESULTS.mkdir(exist_ok=True)
    with open(DATA / "ground_truth.json", encoding="utf-8") as f:
        gt = json.load(f)
    if args.limit:
        gt = gt[: args.limit]
    print(f"Тестових фото: {len(gt)}, людей на них: {sum(len(g['boxes']) for g in gt)}")

    store_path = RESULTS / "metrics.json"
    store = {}
    if store_path.exists():
        with open(store_path, encoding="utf-8") as f:
            store = json.load(f)

    for key in args.methods:
        r = run_method(key, gt)
        store[r["method"]] = r
        with open(store_path, "w", encoding="utf-8") as f:
            json.dump(store, f, ensure_ascii=False, indent=1)

    results = sorted(store.values(), key=lambda r: ORDER.index(r["method"]))
    if len({r["n_images"] for r in results}) > 1:
        print("\nУВАГА: методи порахувано на різній кількості фото. "
              "Для чесного порівняння перезапусти всі з однаковими налаштуваннями.")
    save_table(results)
    save_plots(results)
    print(f"\nТаблиця: {RESULTS / 'results.csv'}   Графіки: папка {RESULTS}/")
    print("Наступний крок: python 3_examples.py")


if __name__ == "__main__":
    main()
