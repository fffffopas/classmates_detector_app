import argparse
from pathlib import Path

import cv2
import numpy as np

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def letterbox(img, width, height, color=(114, 114, 114)):
    h, w = img.shape[:2]
    scale = min(width / w, height / h)
    new_w, new_h = round(w * scale), round(h * scale)

    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(img, (new_w, new_h), interpolation=interp)

    canvas = np.full((height, width, 3), color, dtype=np.uint8)
    x0, y0 = (width - new_w) // 2, (height - new_h) // 2
    canvas[y0:y0 + new_h, x0:x0 + new_w] = resized
    return canvas


def center_crop(img, width, height):

    h, w = img.shape[:2]
    scale = max(width / w, height / h)
    new_w, new_h = round(w * scale), round(h * scale)

    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(img, (new_w, new_h), interpolation=interp)

    x0, y0 = (new_w - width) // 2, (new_h - height) // 2
    return resized[y0:y0 + height, x0:x0 + width]


def main():
    parser = argparse.ArgumentParser(description="Привести все изображения к одному размеру")
    parser.add_argument("src", help="папка с исходными изображениями")
    parser.add_argument("dst", help="папка для результата")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--mode", choices=["letterbox", "crop"], default="letterbox")
    args = parser.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)
    func = letterbox if args.mode == "letterbox" else center_crop

    count = 0
    for path in sorted(src.rglob("*")):
        if path.suffix.lower() not in EXTS:
            continue
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)  
        if img is None:
            print(f"Пропущено (не читается): {path}")
            continue
        out = func(img, args.width, args.height)
        cv2.imwrite(str(dst / (path.stem + ".jpg")), out, [cv2.IMWRITE_JPEG_QUALITY, 95])
        count += 1

    print(f"Готово: {count} изображений -> {dst}")


if __name__ == "__main__":
    main()