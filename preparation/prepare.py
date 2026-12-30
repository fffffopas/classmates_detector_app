import argparse
import random
import urllib.request
import zipfile
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
URL = "http://images.cocodataset.org/zips/val2017.zip"  # ~780 МБ, 5000 изображений


def download(url, dst: Path):
    if dst.exists():
        print(f"Уже скачано: {dst}")
        return

    def progress(blocks, block_size, total):
        done = blocks * block_size
        if total > 0:
            print(f"\rСкачивание: {min(done, total) / total:6.1%}", end="", flush=True)

    tmp = dst.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp, progress)
    tmp.rename(dst)
    print()


def coco_names():
    # 80 имён классов в порядке YOLO — берём прямо из ultralytics
    from ultralytics.utils import YAML
    from ultralytics.utils.checks import check_yaml
    return YAML.load(check_yaml("coco8.yaml"))["names"]


def main():
    parser = argparse.ArgumentParser(description="Calibrate batch of images from COCOval-2017")
    parser.add_argument("-n", "--num", type=int, default=500, help="How many images need to be extracted")
    parser.add_argument("--out", type=Path, default=DATA_DIR / "calib",
                        help="Folder for images and calib.yaml (default: project data/calib)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    out = args.out
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    zip_path = DATA_DIR / "val2017.zip"
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    download(URL, zip_path)

    with zipfile.ZipFile(zip_path) as zf:
        members = sorted(m for m in zf.namelist() if m.endswith(".jpg"))
        random.Random(args.seed).shuffle(members)
        chosen = members[:args.num]
        for m in chosen:  
            (img_dir / Path(m).name).write_bytes(zf.read(m))
    print(f"Extracted {len(chosen)} images -> {img_dir}")

    names = coco_names()
    lines = [
        f"path: {out.resolve().as_posix()}",
        "train: images",
        "val: images",
        "names:",
        *[f"  {i}: {n}" for i, n in names.items()],
    ]
    yaml_path = out / "calib.yaml"
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Created {yaml_path}")


if __name__ == "__main__":
    main()
