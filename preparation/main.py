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
    parser = argparse.ArgumentParser(description="Prepare calibration data and export models for Android and iOS")
    parser.add_argument("mode", choices=["base", "full"], help="Mode of downloading YOLO models")
    parser.add_argument("-n", "--num", type=int, default=1000, help="images for calibration")
    parser.add_argument("--skip-calib", action="store_true", help="don't prepare calibration dataset")
    parser.add_argument("--skip-export", action="store_true", help="don't export models")
    parser.add_argument("--platform", choices=["android", "ios", "all"], default="all",
                        help="where to put the models (default: all)")
    parser.add_argument("--osnet", choices=["0.75", "1.0"], default="0.75",
                        help="Android: pretrained OSNet width (default: 0.75)")
    parser.add_argument("--no-coreml", action="store_true", help="iOS: skip the Core ML (NPU) models")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    if not args.skip_calib:
        images = CALIB_DIR / "images"
        run("prepare.py", "-n", args.num, "--out", CALIB_DIR)
        run("resize_images.py", images, images,
            "--mode", "crop", "--width", 480, "--height", 640)

    if not args.skip_export:
        export_args = [args.mode, "--platform", args.platform]
        export_args += ["--no-coreml"] if args.no_coreml else []
        export_args += ["-v"] if args.verbose else []
        run("download_yolo.py", *export_args)
        if args.platform in ("android", "all"):
            run("download_osnet.py", "--osnet", args.osnet)

    print("\nГотово.")


if __name__ == "__main__":
    main()
