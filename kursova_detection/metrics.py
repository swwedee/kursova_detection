"""
Метрики якості: IoU, Precision, Recall, F1, AP (Average Precision).

Як вирішуємо, що метод "влучив":
  рамка методу вважається правильною (TP — true positive), якщо вона
  перетинається з правильною рамкою людини на IoU >= 0.5 (тобто збігається
  щонайменше наполовину). Кожну людину можна "знайти" лише один раз.
  Решта рамок — хибні (FP — false positive).
"""
import numpy as np


def iou(a, b):
    """Intersection over Union: площа перетину / площа об'єднання двох рамок."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_image(dets, gts, iou_thr=0.5):
    """Для одного фото повертає список (score, 1 якщо влучання, 0 якщо ні)."""
    dets = sorted(dets, key=lambda d: d[4], reverse=True)  # спершу найвпевненіші
    used = [False] * len(gts)
    result = []
    for d in dets:
        best_iou, best_j = 0.0, -1
        for j, g in enumerate(gts):
            if not used[j]:
                v = iou(d, g)
                if v > best_iou:
                    best_iou, best_j = v, j
        if best_iou >= iou_thr:
            used[best_j] = True
            result.append((d[4], 1))
        else:
            result.append((d[4], 0))
    return result


def average_precision(recall, precision):
    """Площа під кривою Precision–Recall (метод як у PASCAL VOC / COCO)."""
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate(all_dets, all_gts, iou_thr=0.5, score_thr=0.5):
    """all_dets — список (для кожного фото) списків рамок методу;
    all_gts — список (для кожного фото) правильних рамок.
    Повертає AP, а також Precision/Recall/F1 при порозі score_thr."""
    records = []
    for dets, gts in zip(all_dets, all_gts):
        records += match_image(dets, gts, iou_thr)
    n_gt = sum(len(g) for g in all_gts)

    if not records or n_gt == 0:
        return {"ap": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0,
                "tp": 0, "fp": 0, "fn": n_gt, "recall_curve": [], "precision_curve": []}

    records.sort(key=lambda r: -r[0])
    scores = np.array([r[0] for r in records])
    tps = np.array([r[1] for r in records])
    cum_tp = np.cumsum(tps)
    cum_fp = np.cumsum(1 - tps)
    recall_curve = cum_tp / n_gt
    precision_curve = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)

    mask = scores >= score_thr
    tp = int(tps[mask].sum())
    fp = int(mask.sum() - tp)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / n_gt
    f1 = 2 * p * r / (p + r) if p + r else 0.0

    return {
        "ap": average_precision(recall_curve, precision_curve),
        "precision": p, "recall": r, "f1": f1,
        "tp": tp, "fp": fp, "fn": n_gt - tp,
        "recall_curve": recall_curve.tolist(),
        "precision_curve": precision_curve.tolist(),
    }
