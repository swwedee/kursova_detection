"""
КРОК 1. Підготовка даних.

Що робить цей скрипт:
  1. Завантажує розмітку датасету COCO (файл, де для кожного фото записано,
     де стоять люди).
  2. Відбирає фото, на яких є від 1 до 5 людей помірного розміру
     (щоб тест був чесним і для старих методів).
  3. Завантажує ці фото у папку data/images.
  4. Зберігає "правильні відповіді" (рамки навколо людей) у data/ground_truth.json.

Запуск:  python 1_prepare_data.py
         python 1_prepare_data.py --n 500   (якщо хочеш більше фото)
"""
import argparse
import json
import random
import shutil
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

from tqdm import tqdm

ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
DATA = Path("data")
IMAGES = DATA / "images"

PERSON_ID = 1       # у COCO клас "людина" має номер 1
MIN_HEIGHT = 60     # мінімальна висота людини на фото, пікселів
MAX_PERSONS = 5     # максимум людей на одному фото
SEED = 42           # "зерно" випадковості: щоразу відбираються ті самі фото


def download(url, dst, desc=None):
    """Завантажує файл з інтернету з індикатором прогресу."""
    tmp = dst.with_suffix(dst.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        with tqdm(total=total, unit="B", unit_scale=True, desc=desc, leave=False) as bar:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                bar.update(len(chunk))
    tmp.replace(dst)


def get_annotations():
    ann_json = DATA / "instances_val2017.json"
    if ann_json.exists():
        return ann_json
    zip_path = DATA / "annotations_trainval2017.zip"
    if not zip_path.exists():
        print("Завантажую розмітку COCO (~250 МБ, це один раз)...")
        download(ANN_URL, zip_path, desc="розмітка")
    print("Розпаковую потрібний файл...")
    with zipfile.ZipFile(zip_path) as z:
        with z.open("annotations/instances_val2017.json") as src, open(ann_json, "wb") as dst:
            shutil.copyfileobj(src, dst)
    zip_path.unlink()  # великий архів більше не потрібен
    return ann_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=300, help="скільки фото відібрати")
    args = parser.parse_args()

    IMAGES.mkdir(parents=True, exist_ok=True)
    with open(get_annotations(), encoding="utf-8") as f:
        coco = json.load(f)

    images = {im["id"]: im for im in coco["images"]}
    persons = defaultdict(list)
    crowd = set()  # фото з натовпами (там люди не розмічені поодинці) — пропускаємо
    for a in coco["annotations"]:
        if a["category_id"] != PERSON_ID:
            continue
        if a["iscrowd"]:
            crowd.add(a["image_id"])
        else:
            persons[a["image_id"]].append(a["bbox"])

    candidates = []
    for img_id, boxes in persons.items():
        if img_id in crowd:
            continue
        if not 1 <= len(boxes) <= MAX_PERSONS:
            continue
        if min(b[3] for b in boxes) < MIN_HEIGHT:
            continue
        candidates.append(img_id)

    candidates.sort()
    random.Random(SEED).shuffle(candidates)
    chosen = candidates[: args.n]
    print(f"Підходящих фото в COCO val2017: {len(candidates)}. Беремо: {len(chosen)}.")

    ground_truth = []
    for img_id in tqdm(chosen, desc="Завантаження фото"):
        im = images[img_id]
        path = IMAGES / im["file_name"]
        if not path.exists():
            download(im["coco_url"], path)
        boxes = [[x, y, x + w, y + h] for x, y, w, h in persons[img_id]]  # -> x1,y1,x2,y2
        ground_truth.append({
            "file": im["file_name"],
            "width": im["width"],
            "height": im["height"],
            "boxes": boxes,
        })

    with open(DATA / "ground_truth.json", "w", encoding="utf-8") as f:
        json.dump(ground_truth, f, indent=1)

    n_people = sum(len(g["boxes"]) for g in ground_truth)
    print(f"Готово! Фото: {len(ground_truth)}, людей на них: {n_people}.")
    print("Наступний крок: python 2_evaluate.py")


if __name__ == "__main__":
    main()
