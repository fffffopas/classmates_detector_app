"""Подготовить PNG для OSNet. Запуск из корня проекта: python prepare_dataset.py"""

import argparse
import csv
import math
from pathlib import Path

import cv2
import torch
from tqdm import tqdm
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import scale_boxes

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "android/app/src/main/assets/yolo26m.pt"
DATASET = ROOT / "dataset"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
OSNET_SIZE = (128, 256)  # ширина, высота


def person_crops(image, boxes):
    """Как в OsnetCrop.kt, ограничиваем рамку границами кадра до ресайза."""
    height, width = image.shape[:2]
    for left, top, right, bottom in boxes:
        x0, y0 = max(0, math.floor(left)), max(0, math.floor(top))
        x1, y1 = min(width, math.ceil(right)), min(height, math.ceil(bottom))
        if x1 <= x0 or y1 <= y0:
            continue
        yield cv2.resize(image[y0:y1, x0:x1], OSNET_SIZE, interpolation=cv2.INTER_LINEAR)


@torch.inference_mode()
def detect_people(model, letterbox, image):
    padded = letterbox(image=image)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().div_(255)
    boxes = non_max_suppression(model(tensor), conf_thres=0.35, iou_thres=0.5, classes=[0])[0][:, :4]
    return scale_boxes(padded.shape[:2], boxes, image.shape[:2]).tolist()


def prepare(dataset: Path):
    source = dataset / "ai-dataset"
    output = dataset / "ready_dataset"
    report = dataset / "crop_report.csv"
    photos = sorted(p for p in source.glob("*/*")
                    if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not photos:
        raise SystemExit(f"Нет фотографий в {source}/<фамилия>/")
    if not WEIGHTS.is_file():
        raise SystemExit(f"Не найдены веса {WEIGHTS}")
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"{output} не пуста. Переместите предыдущую выборку перед новым запуском.")

    torch.set_num_threads(min(6, torch.get_num_threads()))
    model = YOLO(str(WEIGHTS), task="detect").model.cpu().float().eval()
    model.fuse(verbose=False)
    letterbox = LetterBox(new_shape=(640, 640), auto=True, stride=int(model.stride.max()))
    output.mkdir(exist_ok=True)
    total = missed = groups = unreadable = 0
    with report.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["source", "crops", "status"])
        for photo in tqdm(photos, desc="YOLO26m CPU", unit="фото"):
            relative = photo.relative_to(source)
            image = cv2.imread(str(photo), cv2.IMREAD_COLOR)
            if image is None:
                unreadable += 1
                writer.writerow([relative, 0, "unreadable"])
                continue

            boxes = detect_people(model, letterbox, image)
            count = 0
            folder = output / relative.parent
            for crop in person_crops(image, boxes):
                if count == 0:
                    folder.mkdir(exist_ok=True)
                count += 1
                # Расширение исходника различает, например, 01.jpg и 01.png.
                target = folder / f"{photo.name}__{count:03d}.png"
                if not cv2.imwrite(str(target), crop):
                    raise OSError(f"Не удалось сохранить {target}")
            total += count
            missed += count == 0
            groups += count > 1
            writer.writerow([relative, count, "multiple" if count > 1 else "ok" if count else "empty"])

    print(f"Фото: {len(photos)}, кропов: {total}, без людей: {missed}, "
          f"с несколькими людьми: {groups}, не прочитано: {unreadable}")
    print(f"Датасет: {output}\nОтчёт: {report}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET,
                        help="Каталог с папкой ai-dataset")
    prepare(parser.parse_args().dataset)
