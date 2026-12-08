import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CALIB_DIR = "data/calib"


def run(script, *args):
    cmd = [sys.executable, str(ROOT / script), *map(str, args)]
    print(f"\n>>> {' '.join(cmd)}")
    subprocess.run(cmd, check=True, cwd=ROOT)  

def main():
    parser = argparse.ArgumentParser(description="Prepare calibration dataset and export YOLO models for Android and iOS")
    parser.add_argument("mode", choices=["base", "full"], help="Mode of downloading YOLO models")
    parser.add_argument("-n", "--num", type=int, default=1000, help="images for calibration")
    parser.add_argument("--skip-calib", action="store_true", help="don't prepare calibration dataset")
    parser.add_argument("--skip-export", action="store_true", help="don't export YOLO models")
    parser.add_argument("--platform", choices=["android", "ios", "all"], default="all",
                        help="where to put the models (default: all)")
    parser.add_argument("--no-coreml", action="store_true", help="iOS: skip the Core ML (NPU) models")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    if not args.skip_calib:
        run("prepare.py", "-n", args.num, "--out", CALIB_DIR)
        run("resize_images.py", f"{CALIB_DIR}/images", f"{CALIB_DIR}/images",
            "--mode", "crop", "--width", 480, "--height", 640)

    if not args.skip_export:
        export_args = [args.mode, "--platform", args.platform]
        export_args += ["--no-coreml"] if args.no_coreml else []
        export_args += ["-v"] if args.verbose else []
        run("download_yolo.py", *export_args)

    print("\nГотово.")


if __name__ == "__main__":
    main()