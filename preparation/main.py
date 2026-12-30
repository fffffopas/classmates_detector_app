import argparse
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
CALIB_DIR = PROJECT_ROOT / "data" / "calib"


def run(script, *args):
    cmd = [sys.executable, str(SCRIPT_DIR / script), *map(str, args)]
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, cwd=PROJECT_ROOT)


def main():
    parser = argparse.ArgumentParser(description="Prepare calibration dataset and export YOLO models to TFLite")
    parser.add_argument("mode", choices=["base", "full"], help="Mode of downloading YOLO models")
    parser.add_argument("-n", "--num", type=int, default=1000, help="images for calibration")
    parser.add_argument("--skip-calib", action="store_true", help="don't prepare calibration dataset")
    parser.add_argument("--skip-export", action="store_true", help="don't export YOLO models")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    if not args.skip_calib:
        images = CALIB_DIR / "images"
        run("prepare.py", "-n", args.num, "--out", CALIB_DIR)
        run("resize_images.py", images, images,
            "--mode", "crop", "--width", 480, "--height", 640)

    if not args.skip_export:
        export_args = [args.mode] + (["-v"] if args.verbose else [])
        run("download_yolo.py", *export_args)

    print("\nГотово.")


if __name__ == "__main__":
    main()
