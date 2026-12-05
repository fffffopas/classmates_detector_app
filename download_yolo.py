import shutil
from ultralytics import YOLO

model = YOLO("yolo26l.pt")
exported_path = model.export(format="litert", imgsz=(640, 480), nms=False, quantize=8, data="coco8.yaml", fraction=1)

to_path = "android/app/src/main/assets/yolo26lq.tflite"
shutil.move(exported_path, to_path)

from ai_edge_litert.interpreter import Interpreter

interp = Interpreter(model_path="android/app/src/main/assets/yolo26lq.tflite")
d = interp.get_input_details()[0]
print(d["shape"], d["dtype"])
print(interp.get_output_details()[0]["shape"])

import numpy as np
from PIL import Image

img = Image.open("test.jpg").convert("RGB").resize((480, 640))  
x = np.asarray(img, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0

interp.allocate_tensors()
interp.set_tensor(d["index"], x)
interp.invoke()
out = interp.get_tensor(interp.get_output_details()[0]["index"])[0]  

print("боксы max:", out[:4].max(axis=1))   
print("скоры max:", out[4:].max())          
print("выше 0.25:", (out[4:].max(axis=0) > 0.25).sum())  