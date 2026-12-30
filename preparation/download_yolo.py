import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from ultralytics import YOLO


models = [["yolo26x", False, True], ["yolo26l", False, True], ["yolo26m", False, True], ["yolo26s", True, False], ["yolo26n", True, False]]
PROJECT_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = PROJECT_ROOT / "android" / "app" / "src" / "main" / "assets"
CALIB_YAML = PROJECT_ROOT / "data" / "calib" / "calib.yaml"


def main():
    parser = argparse.ArgumentParser(description="Run downloading Yolo weights and export to TFLite")
    parser.add_argument("downloading_mode", choices=["base", "full"], help="mode: base/full")
    parser.add_argument("-v", "--verbose", action="store_true", help="fraction of output")

    args = parser.parse_args()

    def log(*msgs):
        if args.verbose:
            print(*msgs)

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    full = args.downloading_mode == "full"
    with TemporaryDirectory(prefix="yolo-export-", dir=ASSETS_DIR.parent) as temp_dir:
        for model_name, export_regular, export_quantized in models:
            log(f"Preparing {model_name} model...")

            weights_name = f"{model_name}.pt"
            root_weights = PROJECT_ROOT / weights_name
            asset_weights = ASSETS_DIR / weights_name
            staged_weights = Path(temp_dir) / weights_name
            if root_weights.is_file():
                shutil.copyfile(root_weights, staged_weights)
            elif asset_weights.is_file():
                shutil.copyfile(asset_weights, staged_weights)

            model = YOLO(str(staged_weights))

            if export_regular or full:
                exported_path = model.export(format="litert", imgsz=(640, 480), nms=False, verbose=args.verbose)
                shutil.move(exported_path, ASSETS_DIR / f"{model_name}.tflite")

            if export_quantized or full:
                exported_path = model.export(format="litert", imgsz=(640, 480), nms=False,
                                             quantize=8, data=str(CALIB_YAML),
                                             fraction=0.5, verbose=args.verbose)
                shutil.move(exported_path, ASSETS_DIR / f"{model_name}q.tflite")

            if root_weights.is_file():
                shutil.move(root_weights, asset_weights)
            elif not asset_weights.is_file():
                shutil.move(staged_weights, asset_weights)


if __name__ == "__main__":
    main()
