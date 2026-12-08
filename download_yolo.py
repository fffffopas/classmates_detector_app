from importlib.resources import path
import shutil
import argparse
from ultralytics import YOLO


models = [["yolo26x", False, True], ["yolo26l", False, True], ["yolo26m", False, True], ["yolo26s", True, False], ["yolo26n", True, False]]
to_path = "android/app/src/main/assets/"


def main():
    parser = argparse.ArgumentParser(description="Run downloading Yolo weights and export to TFLite")
    parser.add_argument("downloading_mode", choices=["base", "full"], help="mode: base/full")
    parser.add_argument("-v", "--verbose", action="store_true", help="fraction of output")

    args = parser.parse_args()

    def log(*msgs):
        if args.verbose:
            print(*msgs)

    flag = args.downloading_mode == "full"
    for model_name, d_normal, d_half in models:
        log(f"Downloading and preparing {model_name} model...")

        model = YOLO(model_name + ".pt")
        
        if d_normal or flag:
            exported_path = model.export(format="litert", imgsz=(640, 480), nms=False, verbose=args.verbose)
            shutil.move(exported_path, to_path + model_name + ".tflite")

        if d_half or flag:
            exported_path = model.export(format="litert", imgsz=(640, 480), nms=False,
                                 quantize=8, data="data/calib/calib.yaml",
                                 fraction=0.5, verbose=args.verbose)
            shutil.move(exported_path, to_path + model_name + "q.tflite")


if __name__ == "__main__":
    main()

    import sys
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        from tensorflow.lite.python.interpreter import Interpreter

    path = "android/app/src/main/assets/yolo26xq.tflite"
    it = Interpreter(model_path=path)

    print("Входы:")
    for d in it.get_input_details():
        print(f"  {d['name']}: shape={d['shape'].tolist()} dtype={d['dtype'].__name__}")

    print("Выходы:")
    for d in it.get_output_details():
        print(f"  {d['name']}: shape={d['shape'].tolist()} dtype={d['dtype'].__name__}")

