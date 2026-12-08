"""Download YOLO26 weights and export them for the Android and iOS apps.

Exports (input 640x480 (H x W), NMS is not baked into the model):

* LiteRT ``.tflite`` - shared by both platforms (Android: CPU/GPU/NPU, iOS: CPU/GPU via LiteRT-Swift).
* Core ML ``.mlpackage`` - iOS only, runs on the Apple Neural Engine (NPU).
  LiteRT for iOS does not ship Neural Engine support yet, so the NPU path on iOS goes through Core ML.

File names are the same on every platform: ``yolo26<size>.<ext>`` for the regular model and
``yolo26<size>q.<ext>`` for the quantized one.

Usage:
    python download_yolo.py base                      # both platforms
    python download_yolo.py full --platform android   # only android/app/src/main/assets
    python download_yolo.py base --platform ios       # only ios/ClassmatesDetector/Models
    python download_yolo.py base --platform ios --no-coreml   # iOS without the NPU models
"""

import argparse
import importlib.util
import shutil
import sys
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
ANDROID_DIR = ROOT / "android" / "app" / "src" / "main" / "assets"
IOS_DIR = ROOT / "ios" / "ClassmatesDetector" / "Models"

IMGSZ = (640, 480)  # (height, width): portrait camera frames

# name, export the regular model in "base" mode, export the quantized model in "base" mode
MODELS = [
    ("yolo26x", False, True),
    ("yolo26l", False, True),
    ("yolo26m", False, True),
    ("yolo26s", True, False),
    ("yolo26n", True, False),
]


def place(exported, destinations, file_name):
    """Copy an exported file or directory (``.mlpackage``) into every destination, replacing old copies."""
    src = Path(exported)
    for directory in destinations:
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / file_name
        if target.is_dir():
            shutil.rmtree(target)
        elif target.exists():
            target.unlink()
        if src.is_dir():
            shutil.copytree(src, target)
        else:
            shutil.copy2(src, target)
    if src.is_dir():
        shutil.rmtree(src)
    else:
        src.unlink()


def main():
    parser = argparse.ArgumentParser(description="Download YOLO26 weights and export them for the Android and iOS apps")
    parser.add_argument("downloading_mode", choices=["base", "full"], help="base: recommended set, full: every model")
    parser.add_argument(
        "--platform", choices=["android", "ios", "all"], default="all", help="where to put the models (default: all)"
    )
    parser.add_argument("--no-coreml", action="store_true", help="iOS: skip the Core ML (NPU) models")
    parser.add_argument("-v", "--verbose", action="store_true", help="verbose output")
    args = parser.parse_args()

    def log(*msgs):
        if args.verbose:
            print(*msgs)

    tflite_dirs = []
    if args.platform in ("android", "all"):
        tflite_dirs.append(ANDROID_DIR)
    if args.platform in ("ios", "all"):
        tflite_dirs.append(IOS_DIR)
    export_coreml = args.platform in ("ios", "all") and not args.no_coreml

    full = args.downloading_mode == "full"
    if export_coreml and (full or any(q for _, _, q in MODELS)) and importlib.util.find_spec("sklearn") is None:
        # Core ML INT8 ("q") uses k-means weight palettization from coremltools, which needs scikit-learn,
        # and ultralytics does not install it automatically. Fail before spending minutes on other exports.
        sys.exit('Core ML INT8 export needs scikit-learn: pip install scikit-learn (or pass --no-coreml)')

    for model_name, base_normal, base_quantized in MODELS:
        log(f"Downloading and preparing {model_name} model...")
        model = YOLO(model_name + ".pt")

        for quantized, wanted in ((False, base_normal or full), (True, base_quantized or full)):
            if not wanted:
                continue
            suffix = "q" if quantized else ""

            # LiteRT: static INT8 for "q" (ultralytics then exports the raw head, the apps run NMS themselves).
            litert_args = dict(quantize=8, data="coco8.yaml", fraction=1) if quantized else {}
            exported = model.export(format="litert", imgsz=IMGSZ, nms=False, verbose=args.verbose, **litert_args)
            place(exported, tflite_dirs, f"{model_name}{suffix}.tflite")

            if export_coreml:
                # Core ML: FP16 for the regular model (the Neural Engine computes in FP16, an FP32
                # model would stay on CPU/GPU) and INT8 weights + FP16 activations for "q".
                exported = model.export(
                    format="coreml", imgsz=IMGSZ, nms=False, quantize=8 if quantized else 16, verbose=args.verbose
                )
                place(exported, [IOS_DIR], f"{model_name}{suffix}.mlpackage")


if __name__ == "__main__":
    main()
