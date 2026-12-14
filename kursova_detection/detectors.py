"""
П'ять методів виявлення людей.

Усі детектори мають однаковий вигляд ("інтерфейс"), тому їх легко порівнювати:
    det.detect(img)  ->  список рамок (x1, y1, x2, y2, score)
де (x1, y1) — лівий верхній кут, (x2, y2) — правий нижній,
score — наскільки метод "впевнений", що там людина.

    det.name        назва методу
    det.color       колір рамок на малюнках (B, G, R)
    det.threshold   поріг впевненості: рамки з score нижче не показуємо
    det.size_mb()   розмір моделі в мегабайтах
"""
import os

import cv2
import numpy as np


def _nms(dets, iou_thr):
    """Non-Maximum Suppression: прибирає рамки, що дублюють одна одну."""
    from metrics import iou
    keep = []
    for d in sorted(dets, key=lambda d: d[4], reverse=True):  # від найвпевненішої
        if all(iou(d, k) < iou_thr for k in keep):  # не дублює вже залишені
            keep.append(d)
    return keep


# ---------------------------------------------------------------- класичні методи

class HaarDetector:
    """Каскади Хаара (Viola–Jones, 2001). Шукає силует людини за простими
    ознаками-прямокутниками (світліше/темніше)."""
    name = "Haar"
    color = (0, 165, 255)          # помаранчевий
    threshold = float("-inf")      # у Хаара немає ймовірностей -> показуємо всі рамки

    URL = ("https://raw.githubusercontent.com/opencv/opencv/4.x/"
           "data/haarcascades/haarcascade_fullbody.xml")

    def __init__(self):
        self.path = os.path.join(getattr(cv2, "data", None) and cv2.data.haarcascades or "",
                                 "haarcascade_fullbody.xml")
        if not os.path.exists(self.path):
            # у деяких версіях OpenCV файлу немає в комплекті — завантажуємо один раз
            self.path = os.path.join("models", "haarcascade_fullbody.xml")
            if not os.path.exists(self.path):
                import urllib.request
                os.makedirs("models", exist_ok=True)
                print("Завантажую файл каскаду Хаара...")
                urllib.request.urlretrieve(self.URL, self.path)
        self.cascade = cv2.CascadeClassifier(self.path)
        if self.cascade.empty():
            raise RuntimeError("Не знайдено файл каскаду Хаара: " + self.path)

    def detect(self, img, min_score=None):
        gray = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        rects, _levels, weights = self.cascade.detectMultiScale3(
            gray, scaleFactor=1.05, minNeighbors=3, minSize=(24, 48),
            outputRejectLevels=True)
        weights = np.array(weights, dtype=float).flatten()
        dets = [(float(x), float(y), float(x + w), float(y + h), float(s))
                for (x, y, w, h), s in zip(rects, weights)]
        return _nms(dets, 0.4)

    def size_mb(self):
        return os.path.getsize(self.path) / 1e6


class HogDetector:
    """HOG + SVM (Dalal & Triggs, 2005). Описує фото напрямками перепадів
    яскравості (гістограми градієнтів), а SVM вирішує: людина чи ні."""
    name = "HOG+SVM"
    color = (255, 0, 255)          # пурпуровий
    threshold = 0.5

    def __init__(self):
        self.hog = cv2.HOGDescriptor()
        self.svm = cv2.HOGDescriptor_getDefaultPeopleDetector()
        self.hog.setSVMDetector(self.svm)

    def detect(self, img, min_score=None):
        rects, weights = self.hog.detectMultiScale(
            img, winStride=(8, 8), padding=(8, 8), scale=1.05)
        weights = np.array(weights, dtype=float).flatten()
        dets = [(float(x), float(y), float(x + w), float(y + h), float(s))
                for (x, y, w, h), s in zip(rects, weights)]
        return _nms(dets, 0.45)

    def size_mb(self):
        return len(self.svm) * 4 / 1e6


# ---------------------------------------------------------------- нейромережі

class TorchvisionDetector:
    """Нейромережі з бібліотеки torchvision, навчені на COCO (80 класів).
    kind="ssd"   -> SSDLite + MobileNetV3 (легка, для мобільних пристроїв)
    kind="frcnn" -> Faster R-CNN + ResNet-50 (важка, дуже точна, двоетапна)"""
    threshold = 0.5
    PERSON = 1  # номер класу "людина" в torchvision

    def __init__(self, kind):
        import torch
        from torchvision.models import detection as D
        self.torch = torch
        if kind == "ssd":
            self.name, self.color = "SSD MobileNet", (255, 128, 0)   # блакитний
            weights = D.SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
            self.model = D.ssdlite320_mobilenet_v3_large(weights=weights)
        elif kind == "frcnn":
            self.name, self.color = "Faster R-CNN", (0, 0, 255)      # червоний
            weights = D.FasterRCNN_ResNet50_FPN_Weights.DEFAULT
            self.model = D.fasterrcnn_resnet50_fpn(weights=weights)
        else:
            raise ValueError(kind)
        self.model.eval()
        self.preprocess = weights.transforms()

    def detect(self, img, min_score=0.05):
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        tensor = self.preprocess(self.torch.from_numpy(rgb).permute(2, 0, 1))
        with self.torch.inference_mode():
            out = self.model([tensor])[0]
        boxes = out["boxes"].numpy()
        scores = out["scores"].numpy()
        labels = out["labels"].numpy()
        keep = (labels == self.PERSON) & (scores >= min_score)
        return [(*map(float, b), float(s)) for b, s in zip(boxes[keep], scores[keep])]

    def size_mb(self):
        return sum(p.numel() * p.element_size() for p in self.model.parameters()) / 1e6


class YoloDetector:
    """YOLOv8n (You Only Look Once, найменша версія "nano").
    Одноетапна нейромережа: дивиться на все фото один раз і одразу видає рамки."""
    name = "YOLOv8n"
    color = (0, 200, 0)            # зелений
    threshold = 0.5

    def __init__(self, weights="yolov8n.pt"):
        from ultralytics import YOLO
        self.model = YOLO(weights)

    def detect(self, img, min_score=0.05):
        r = self.model.predict(img, conf=min_score, classes=[0], device="cpu", verbose=False)[0]
        boxes = r.boxes.xyxy.cpu().numpy()
        scores = r.boxes.conf.cpu().numpy()
        return [(*map(float, b), float(s)) for b, s in zip(boxes, scores)]

    def size_mb(self):
        return sum(p.numel() * p.element_size() for p in self.model.model.parameters()) / 1e6


# ---------------------------------------------------------------- "фабрика"

ALL_METHODS = ["haar", "hog", "ssd", "yolo", "frcnn"]


def create_detector(key):
    if key == "haar":
        return HaarDetector()
    if key == "hog":
        return HogDetector()
    if key == "ssd":
        return TorchvisionDetector("ssd")
    if key == "yolo":
        return YoloDetector()
    if key == "frcnn":
        return TorchvisionDetector("frcnn")
    raise ValueError(f"Невідомий метод '{key}'. Доступні: {ALL_METHODS}")
