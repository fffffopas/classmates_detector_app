"""Export the randomly initialized OSNet used for Android benchmarks."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = PROJECT_ROOT / "android" / "app" / "src" / "main" / "assets"
# Keep these batch capacities aligned with OsnetEmbedder. YOLO returns at most 300 boxes.
BATCH_SIZES = (1, 2, 4, 8, 16, 32, 64, 128, 256, 300)


def main():
    assets = [(size, ASSETS_DIR / ("osnet.tflite" if size == 1 else f"osnet_batch_{size}.tflite"))
              for size in BATCH_SIZES]
    missing = [(size, path) for size, path in assets if not path.exists()]
    if not missing:
        print(f"Using existing OSNet assets: {ASSETS_DIR}")
        return

    import litert_torch
    import torch

    sys.path.insert(0, str(PROJECT_ROOT))
    from model.OSnet import OSnet

    torch.manual_seed(0)
    model = OSnet().eval()
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="osnet-export-", dir=ASSETS_DIR) as temp_dir:
        for size, path in missing:
            example_input = torch.zeros(size, 3, 256, 128, dtype=torch.float32)
            exported = Path(temp_dir) / path.name
            litert_torch.convert(model, (example_input,)).export(str(exported))
            try:
                path.hardlink_to(exported)
                print(f"Exported OSNet batch {size} with random weights: {path}", flush=True)
            except FileExistsError:
                print(f"Using existing OSNet asset: {path}", flush=True)
            finally:
                exported.unlink()


if __name__ == "__main__":
    main()
