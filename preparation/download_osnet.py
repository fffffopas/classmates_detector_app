"""Export pretrained Torchreid MSMT17 embeddings to float32 LiteRT for Android."""

import argparse
import hashlib
import importlib.util
import json
import sys
from importlib.metadata import distribution
from pathlib import Path
from tempfile import TemporaryDirectory

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = PROJECT_ROOT / "android/app/src/main/assets"
CACHE = PROJECT_ROOT / "data/osnet"
BATCH_SIZES = (1, 2, 4, 8, 16, 32, 64, 128, 256, 300)
# https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO (MSMT17, combineall=True)
MODELS = {
    "0.75": ("osnet_x0_75", "1fhjSS_7SUGCioIf2SWXaRGPqIY9j7-uw"),
    "1.0": ("osnet_x1_0", "1IosIFlLiulGIjwW3H8uMRmx3MzPwf86x"),
}


def load_model(name, drive_id):
    import torch

    # Import the standalone architecture without torchreid's training and torchvision dependencies.
    source = distribution("torchreid").locate_file("torchreid/reid/models/osnet.py")
    if not source.is_file():
        raise RuntimeError("Install torchreid==0.2.5 to export OSNet")
    spec = importlib.util.spec_from_file_location("_torchreid_osnet", source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    model = getattr(module, name)(num_classes=1, pretrained=False)
    model.classifier = torch.nn.Identity()

    weights = CACHE / f"{name}_msmt17.pth"
    with TemporaryDirectory(dir=CACHE) as tmp:
        path = weights
        if not path.is_file():
            import gdown

            path = Path(tmp) / weights.name
            if not gdown.download(id=drive_id, output=str(path)):
                raise RuntimeError(f"Download failed. Place the MSMT17 checkpoint at {weights}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        state = checkpoint.get("state_dict", checkpoint)
        state = {k.removeprefix("module."): v for k, v in state.items()}
        # The MSMT17 identity classifier is not used for embeddings.
        state.pop("classifier.weight", None)
        state.pop("classifier.bias", None)
        model.load_state_dict(state, strict=True)
        if path != weights:
            path.replace(weights)
    return model.float().eval()


def validate(path, size):
    import numpy as np
    from ai_edge_litert.interpreter import Interpreter

    interpreter = Interpreter(model_path=str(path))
    signature = interpreter.get_signature_list().get("serving_default")
    if signature != {"inputs": ["args_0"], "outputs": ["output_0"]}:
        raise ValueError(f"{path.name}: unexpected LiteRT signature {signature}")
    inp, = interpreter.get_input_details()
    out, = interpreter.get_output_details()
    for tensor, shape in ((inp, (size, 3, 256, 128)), (out, (size, 512))):
        if tuple(tensor["shape"]) != shape or tensor["dtype"] != np.float32:
            raise ValueError(f"{path.name}: expected float32 {shape}, got {tensor['dtype']} {tensor['shape']}")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(width):
    name, drive_id = MODELS[width]
    CACHE.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = CACHE / "android.json"
    previous = json.loads(manifest.read_text()) if manifest.exists() else {}
    hashes = previous.get("files", {}) if previous.get("checkpoint") == drive_id else {}
    assets = {n: ASSETS_DIR / ("osnet.tflite" if n == 1 else f"osnet_batch_{n}.tflite")
              for n in BATCH_SIZES}
    missing = {n: p for n, p in assets.items()
               if p.name not in hashes or not p.exists() or digest(p) != hashes[p.name]}
    if not missing:
        print(f"Using existing {name} MSMT17 float32 assets")
        return

    import litert_torch
    import torch

    model = load_model(name, drive_id)
    # Complete and validate every conversion before replacing the previous batch set.
    with TemporaryDirectory(prefix="osnet-export-", dir=ASSETS_DIR.parent) as tmp:
        for size, path in missing.items():
            print(f"Exporting {name} MSMT17 float32, batch {size}", flush=True)
            example = torch.zeros(size, 3, 256, 128, dtype=torch.float32)
            exported = Path(tmp) / path.name
            litert_torch.convert(model, (example,)).export(str(exported))
            validate(exported, size)
            hashes[path.name] = digest(exported)
        for path in missing.values():
            (Path(tmp) / path.name).replace(path)
    temp = manifest.with_suffix(".tmp")
    temp.write_text(json.dumps({"checkpoint": drive_id, "files": hashes}, indent=2))
    temp.replace(manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--osnet", choices=MODELS, default="0.75", help="OSNet width (default: 0.75)")
    export(parser.parse_args().osnet)
