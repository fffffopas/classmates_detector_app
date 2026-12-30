"""Download YOLO26 weights and export them for the Android and iOS apps.

Exports (input 640x480 (H x W), NMS is not baked into the model):

* LiteRT ``.tflite`` - shared by both platforms (Android: CPU/GPU/NPU, iOS: CPU/GPU via LiteRT-Swift).
* Core ML ``.mlpackage`` - iOS only, runs on the Apple Neural Engine (NPU).
  LiteRT for iOS does not ship Neural Engine support yet, so the NPU path on iOS goes through Core ML.

File names are the same on every platform: ``yolo26<size>.<ext>`` for the regular model and
``yolo26<size>q.<ext>`` for the quantized one.

Quantized LiteRT models are calibrated on ``data/calib/calib.yaml`` (built by ``preparation/main.py`` /
``prepare.py`` + ``resize_images.py``). Without it the script falls back to ``coco8.yaml``.

Usage:
    python preparation/download_yolo.py base
    python preparation/download_yolo.py full --platform android
    python preparation/download_yolo.py base --platform ios
    python preparation/download_yolo.py base --platform ios --no-coreml
"""

import argparse
import importlib
import importlib.util
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
ANDROID_DIR = ROOT / "android" / "app" / "src" / "main" / "assets"
IOS_DIR = ROOT / "ios" / "ClassmatesDetector" / "Models"
CALIB_YAML = ROOT / "data" / "calib" / "calib.yaml"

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


def calibration_args():
    """Calibration data for quantized LiteRT export: the prepared portrait set if present, else coco8."""
    if CALIB_YAML.exists():
        return dict(data=str(CALIB_YAML), fraction=0.5)
    print(f"WARNING: {CALIB_YAML.relative_to(ROOT)} not found, calibrating on coco8.yaml. "
          "Run `python preparation/main.py <mode> --skip-export` to prepare the calibration set.")
    return dict(data="coco8.yaml", fraction=1)


def prepare_coreml_export():
    from numpy import __version__ as numpy_version
    from packaging.version import Version
    from ultralytics.utils.checks import check_requirements

    # Check the version loaded in this process before Ultralytics can change NumPy on disk.
    if Version(numpy_version) > Version("2.3.5"):
        sys.exit(f'Core ML export requires NumPy <= 2.3.5 with this exporter (loaded {numpy_version}). '
                 'Run `python -m pip install "numpy<=2.3.5"` and start the pipeline again, '
                 'or use --no-coreml to export only LiteRT models.')
    check_requirements("coremltools>=9.0")

    # Core ML converts PyTorch here. Its optional TensorFlow import can crash in this process.
    if "tensorflow" not in sys.modules:
        sys.modules["tensorflow"] = None
        try:
            importlib.import_module("coremltools")
        finally:
            del sys.modules["tensorflow"]


def print_tflite_io(path):
    """Print input/output tensors of an exported .tflite (verbose mode)."""
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        try:
            from tensorflow.lite.python.interpreter import Interpreter
        except ImportError:
            return
    it = Interpreter(model_path=str(path))
    for kind, details in (("in ", it.get_input_details()), ("out", it.get_output_details())):
        for d in details:
            print(f"  {kind} {d['name']}: shape={d['shape'].tolist()} dtype={d['dtype'].__name__}")


def main():
    parser = argparse.ArgumentParser(description="Download YOLO26 weights and export them for the Android and iOS apps")
    parser.add_argument("downloading_mode", choices=["base", "full"], help="base: recommended set, full: every model")
    parser.add_argument(
        "--platform", choices=["android", "ios", "all"], default="all", help="where to put the models (default: all)"
    )
    parser.add_argument("--no-coreml", action="store_true", help="iOS: skip the Core ML (NPU) models")
    parser.add_argument("-v", "--verbose", action="store_true", help="verbose output")
    args = parser.parse_args()

    tflite_dirs = []
    if args.platform in ("android", "all"):
        tflite_dirs.append(ANDROID_DIR)
    if args.platform in ("ios", "all"):
        tflite_dirs.append(IOS_DIR)
    export_coreml = args.platform in ("ios", "all") and not args.no_coreml

    full = args.downloading_mode == "full"
    any_quantized = full or any(q for _, _, q in MODELS)
    if export_coreml and any_quantized and importlib.util.find_spec("sklearn") is None:
        # Core ML INT8 ("q") uses k-means weight palettization from coremltools, which needs scikit-learn,
        # and ultralytics does not install it automatically. Fail before spending minutes on other exports.
        sys.exit("Core ML INT8 export needs scikit-learn: pip install scikit-learn (or pass --no-coreml)")
    if export_coreml:
        prepare_coreml_export()
    calib = calibration_args() if any_quantized else {}

    ANDROID_DIR.mkdir(parents=True, exist_ok=True)
    for model_name, base_normal, base_quantized in MODELS:
        if args.verbose:
            print(f"Preparing {model_name} model...")
        with TemporaryDirectory(prefix="yolo-export-", dir=ANDROID_DIR.parent) as temp_dir:
            root_weights = ROOT / f"{model_name}.pt"
            asset_weights = ANDROID_DIR / root_weights.name
            staged_weights = Path(temp_dir) / root_weights.name
            if root_weights.is_file():
                shutil.copyfile(root_weights, staged_weights)
            elif asset_weights.is_file():
                shutil.copyfile(asset_weights, staged_weights)

            model = YOLO(str(staged_weights))
            export_model(model, model_name, full or base_normal, full or base_quantized,
                         tflite_dirs, export_coreml, calib, args.verbose)

            if root_weights.is_file():
                shutil.move(root_weights, asset_weights)
            elif not asset_weights.is_file():
                shutil.move(staged_weights, asset_weights)


def export_model(model, model_name, regular, quantized, tflite_dirs, export_coreml, calib, verbose):
    for is_quantized, wanted in ((False, regular), (True, quantized)):
        if not wanted:
            continue
        suffix = "q" if is_quantized else ""

        # LiteRT static INT8 exports the raw head. Both apps run their own NMS.
        litert_args = dict(quantize=8, **calib) if is_quantized else {}
        exported = model.export(format="litert", imgsz=IMGSZ, nms=False, verbose=verbose, **litert_args)
        file_name = f"{model_name}{suffix}.tflite"
        place(exported, tflite_dirs, file_name)
        if verbose:
            print(file_name)
            print_tflite_io(tflite_dirs[0] / file_name)

        if export_coreml:
            # Core ML uses FP16 for the Neural Engine, with INT8 weights for "q".
            exported = model.export(
                format="coreml", imgsz=IMGSZ, nms=False, quantize=8 if is_quantized else 16, verbose=verbose
            )
            place(exported, [IOS_DIR], f"{model_name}{suffix}.mlpackage")


if __name__ == "__main__":
    main()
