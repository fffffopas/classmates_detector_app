# Models

Сюда `download_yolo.py` кладёт модели для iOS (в git они не попадают):

- `yolo26<size>[q].tflite` — LiteRT, CPU / GPU (Metal). Те же файлы, что и для Android.
- `yolo26<size>[q].mlpackage` — Core ML, NPU (Apple Neural Engine).

Папка синхронизируется с Xcode-проектом: всё, что в ней лежит, автоматически попадает
в приложение (`.mlpackage` при сборке компилируется в `.mlmodelc`). Этот README исключён из таргета.

```bash
python preparation/download_yolo.py base --platform ios
```
