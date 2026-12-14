# 📘 Порівняльний аналіз методів виявлення та класифікації об'єктів

> Програма для порівняння п'яти методів виявлення людей на зображеннях і відео (каскади Хаара, HOG + SVM, SSD MobileNet, YOLOv8n, Faster R-CNN) за точністю та швидкодією на комп'ютері без графічного прискорювача.

---

## 👤 Автор

- **ПІБ**: Шведа Софія Романівна
- **Група**: ФеС-21
- **Керівник**: Демків Лідія Степанівна, доцент
- **Дата виконання**: 14.12.2026

---

## 📌 Загальна інформація

- **Тип проєкту**: Консольний застосунок (CLI) для дослідження + демонстраційне вікно OpenCV
- **Мова програмування**: Python 3.12
- **Фреймворки / Бібліотеки**: OpenCV 4, PyTorch, torchvision, Ultralytics (YOLOv8), NumPy, Matplotlib, tqdm

---

## 🧠 Опис функціоналу

- 📥 Автоматичне завантаження розмітки COCO та відбір 300 тестових зображень з людьми
- 🔍 П'ять методів виявлення з однаковим інтерфейсом `detect(img)`
- 📏 Власна реалізація метрик IoU, Precision, Recall, F1, AP і процедури NMS
- ⏱️ Вимірювання швидкості (мс на кадр, FPS) і розміру моделей
- 📊 Автоматична таблиця `results.csv` і 5 графіків
- 🖼️ Наочні приклади «оригінал + 5 методів» на одному зображенні
- 🎥 Демо на відео або вебкамері: перемикання методів 1–5, пауза, скріншоти

---

## 🧱 Опис основних файлів

| Файл | Призначення |
|------|-------------|
| `1_prepare_data.py` | Завантаження розмітки COCO val2017 і відбір 300 тестових зображень |
| `detectors.py` | П'ять методів виявлення (класи з однаковим інтерфейсом `detect()`) |
| `metrics.py` | Обчислення IoU, Precision, Recall, F1 і AP |
| `2_evaluate.py` | Головний експеримент: метрики, швидкість, таблиця, графіки |
| `3_examples.py` | Наочні приклади роботи методів на зображеннях |
| `4_demo.py` | Демонстрація в реальному часі на відео або вебкамері |
| `requirements.txt` | Список бібліотек |

---

## ▶️ Як запустити проєкт "з нуля"

### 1. Встановлення інструментів

- Python 3.12 (на Windows — з https://www.python.org, з галочкою «Add python.exe to PATH»)
- Visual Studio Code (за бажанням)
- Інтернет для першого запуску (завантаження даних і моделей)

### 2. Клонування репозиторію

```bash
git clone https://github.com/swwedee/kursova_detection.git
cd kursova_detection/kursova_detection
```

### 3. Віртуальне середовище та залежності

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

### 4. Запуск

```bash
python 1_prepare_data.py              # дані (~5–10 хв, один раз)
python 2_evaluate.py --limit 20       # швидка перевірка
python 2_evaluate.py                  # повний експеримент (~20–40 хв)
python 3_examples.py --n 15           # наочні приклади
python 4_demo.py --source video.mp4   # демо на відео (без --source — вебкамера)
```

Відео для демо можна завантажити безкоштовно з https://www.pexels.com (пошук «people walking street») і зберегти як `video.mp4` у папці проєкту.

---

## 🖱️ Інструкція для користувача

1. **Експеримент** (`2_evaluate.py`):
   - `--methods yolo ssd` — запустити лише вибрані методи (haar, hog, ssd, yolo, frcnn)
   - `--limit 20` — обробити лише перші 20 зображень
   - результати: `results/results.csv` і графіки `results/*.png`

2. **Демо** (`4_demo.py`):
   - `1`–`5` — перемкнути метод (Haar, HOG+SVM, SSD MobileNet, YOLOv8n, Faster R-CNN)
   - `пробіл` — пауза: зупинити кадр і порівняти на ньому всі методи
   - `s` — зберегти скріншот у `results/screenshots/`
   - `q` або `Esc` — вихід

---

## 📊 Результати (300 фото COCO, 512 людей, CPU ноутбука)

| Метод | AP@0.5 | Precision | Recall | FPS | Розмір, МБ |
|-------|--------|-----------|--------|-----|------------|
| Каскади Хаара | 0.005 | 0.056 | 0.016 | 34.5 | 0.48 |
| HOG + SVM | 0.010 | 0.218 | 0.023 | 25.2 | 0.02 |
| SSD MobileNet | 0.828 | 0.927 | 0.695 | 17.0 | 13.76 |
| **YOLOv8n** | **0.894** | **0.965** | 0.762 | 19.2 | 12.63 |
| Faster R-CNN | 0.925 | 0.705 | 0.914 | 0.5 | 167.02 |

**Висновок:** для роботи в реальному часі без графічного прискорювача найкраще підходить YOLOv8n.

---

## 📷 Приклади / скриншоти

- `screenshots/accuracy_vs_speed.png` — компроміс «точність – швидкість»
- `screenshots/ap.png`, `screenshots/fps.png` — точність і швидкість методів
- `screenshots/example_beach.jpg` — приклад з COCO: оригінал + 5 методів
- `screenshots/video_5_methods.jpg` — один кадр відео, оброблений усіма методами
- `screenshots/demo_yolo.jpg` — вікно демонстраційної програми

---

## 🧪 Проблеми і рішення

| Проблема | Рішення |
|----------|---------|
| `Python was not found` (Windows) | Встановити Python з python.org з галочкою «Add to PATH», перезапустити VS Code |
| `No such file: requirements.txt` | Перейти в папку проєкту командою `cd` |
| `module 'cv2' has no attribute 'CascadeClassifier'` | Встановити OpenCV 4: `pip install "opencv-python<5"` |
| Помилка `NMSBoxes ... score_threshold >= 0` | Використати актуальний `detectors.py` (власна NMS) |
| Не відкривається вебкамера | Закрити Zoom/Teams або спробувати `--source 1` |

---

## 🧾 Використані джерела / література

- Viola P., Jones M. Rapid object detection using a boosted cascade of simple features. CVPR, 2001
- Dalal N., Triggs B. Histograms of oriented gradients for human detection. CVPR, 2005
- Ren S. et al. Faster R-CNN. NeurIPS, 2015
- Liu W. et al. SSD: Single Shot MultiBox Detector. ECCV, 2016
- Lin T.-Y. et al. Microsoft COCO: Common objects in context. ECCV, 2014
- Документація OpenCV, PyTorch/torchvision, Ultralytics YOLO
