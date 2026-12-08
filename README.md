# Classmates Detector

[English](#english) | [Русский](#русский)

---

<a name="english"></a>
## 🇬🇧 English

Android and iOS app for real-time object detection on the device camera, powered by **YOLO26** and **LiteRT (TensorFlow Lite)**. Everything runs on-device: no server and no internet connection required.

The iOS version lives in [`ios/`](ios/README.md): Swift, LiteRT on CPU/GPU (Metal) with the same `.tflite` files, and Core ML for the Neural Engine (NPU).

### Features

- Real-time detection from the camera feed
- Choice of model size: `n`, `s`, `m`, `l`, `x` (from fastest to most accurate)
- Optional **quantized** (INT8) model (`q`) for faster inference and a smaller footprint
- Settings screen to switch the model and quantization on the fly
- Fully offline, on-device inference

### Models

| Model    | Speed     | Accuracy  | Regular file    | Quantized file     |
|----------|-----------|-----------|-----------------|--------------------|
| yolo26n  | fastest   | lowest    | `yolo26n.tflite`| `yolo26nq.tflite`  |
| yolo26s  | fast      | low       | `yolo26s.tflite`| `yolo26sq.tflite`  |
| yolo26m  | medium    | medium    | `yolo26m.tflite`| `yolo26mq.tflite`  |
| yolo26l  | slow      | high      | `yolo26l.tflite`| `yolo26lq.tflite`  |
| yolo26x  | slowest   | highest   | `yolo26x.tflite`| `yolo26xq.tflite`  |

Naming rule: `yolo26<size>.tflite` for the regular model and `yolo26<size>q.tflite` for the quantized one.

### Requirements

**Android app**

- Android Studio (latest stable)
- Android device or emulator, Android 8.0+ (API 26+) <!-- TODO: check minSdk -->
- Camera permission

**Model export**

- Python 3.9+
- `ultralytics` package
- Internet connection (to download weights and the calibration dataset)

### Getting started

1. **Clone the repository**

   ```bash
   git clone https://github.com/fffffopas/classmates_detector_app.git
   cd classmates_detector_app
   ```

2. **Download and export the models** (see [Downloading the models](#downloading-the-models)).

3. **Open the `android/` folder in Android Studio**, sync Gradle and run the app on a device.

### Downloading the models

Model weights are **not stored in the repository** (they are too large). Use the script to download the official YOLO26 weights and export them. The exported files are placed automatically in `android/app/src/main/assets/` (`.tflite`) and `ios/ClassmatesDetector/Models/` (`.tflite` + Core ML `.mlpackage` for the iOS NPU).

**Install dependencies**

```bash
pip install ultralytics scikit-learn   # scikit-learn: Core ML INT8 models for iOS
```

**Run the script**

```bash
python download_yolo.py base                     # recommended set, Android + iOS
python download_yolo.py full                     # every model, regular + quantized
python download_yolo.py base --platform android  # only Android (android | ios | all)
python download_yolo.py base --platform ios --no-coreml   # iOS without the NPU models
python download_yolo.py base -v                  # with verbose output
```

| Mode   | What gets exported |
|--------|--------------------|
| `base` | `yolo26n`, `yolo26s` (regular) and `yolo26m`, `yolo26l`, `yolo26x` (quantized, `q`) |
| `full` | all five sizes, both regular and quantized (10 files) |

Notes:

- The input size is fixed at `640x480`, and NMS is not embedded in the model.
- Quantized (INT8) export uses the `coco8.yaml` dataset for calibration; Ultralytics downloads it automatically on first run.
- Weights (`yolo26*.pt`) are downloaded by Ultralytics on first run, so an internet connection is required for this step.
- If you pick a model in the app settings that was not exported (e.g. `yolo26nq` in `base` mode), it will not be found. Run the script in `full` mode to get everything.
- The smaller models (`n`, `s`) are exported regular by default and the larger ones (`m`, `l`, `x`) quantized, to keep the app size and speed reasonable.

### Usage

1. Launch the app and grant camera access.
2. Open **Settings**.
3. Pick a model size and toggle **Quantized** if needed.
4. Tap **Apply** to return to the camera with the selected model.

### Project structure

```
classmates_detector_app/
├── android/                    # Android Studio project
│   └── app/src/main/assets/    # exported .tflite models go here
├── ios/                        # Xcode project (see ios/README.md)
│   └── ClassmatesDetector/Models/  # exported .tflite + .mlpackage models go here
├── download_yolo.py            # downloads YOLO26 weights and exports them for both platforms
└── README.md
```

<!-- TODO: adjust to the real structure -->

### Tech stack

- Kotlin
- TensorFlow Lite (LiteRT)
- Android Camera API (CameraX) <!-- TODO: confirm -->
- YOLO26 / Ultralytics

### Contributing

Pull requests and issues are welcome.

### License

<!-- TODO: add license, e.g. MIT -->

---

<a name="русский"></a>
## 🇷🇺 Русский

Android- и iOS-приложение для детекции объектов в реальном времени через камеру устройства на основе **YOLO26** и **LiteRT (TensorFlow Lite)**. Всё работает на устройстве: сервер и интернет не нужны.

iOS-версия лежит в [`ios/`](ios/README.md): Swift, LiteRT на CPU/GPU (Metal) с теми же `.tflite`-файлами и Core ML для Neural Engine (NPU).

### Возможности

- Детекция в реальном времени с камеры
- Выбор размера модели: `n`, `s`, `m`, `l`, `x` (от самой быстрой до самой точной)
- Опциональная **квантизованная** (INT8) модель (`q`): быстрее и легче
- Экран настроек для смены модели и квантизации
- Полностью офлайн

### Модели

| Модель   | Скорость       | Точность       | Обычный файл     | Квантизованный файл |
|----------|----------------|----------------|------------------|---------------------|
| yolo26n  | максимальная   | минимальная    | `yolo26n.tflite` | `yolo26nq.tflite`   |
| yolo26s  | высокая        | низкая         | `yolo26s.tflite` | `yolo26sq.tflite`   |
| yolo26m  | средняя        | средняя        | `yolo26m.tflite` | `yolo26mq.tflite`   |
| yolo26l  | низкая         | высокая        | `yolo26l.tflite` | `yolo26lq.tflite`   |
| yolo26x  | минимальная    | максимальная   | `yolo26x.tflite` | `yolo26xq.tflite`   |

Правило имён: `yolo26<размер>.tflite` для обычной модели и `yolo26<размер>q.tflite` для квантизованной.

### Требования

**Android-приложение**

- Android Studio (последняя стабильная версия)
- Устройство или эмулятор с Android 8.0+ (API 26+) <!-- TODO: проверить minSdk -->
- Разрешение на использование камеры

**Экспорт моделей**

- Python 3.9+
- Пакет `ultralytics`
- Интернет (для загрузки весов и калибровочного датасета)

### Установка и запуск

1. **Склонируй репозиторий**

   ```bash
   git clone https://github.com/fffffopas/classmates_detector_app.git
   cd classmates_detector_app
   ```

2. **Скачай и экспортируй модели** (см. [Загрузка моделей](#загрузка-моделей)).

3. **Открой папку `android/` в Android Studio**, синхронизируй Gradle и запусти приложение на устройстве.

### Загрузка моделей

Веса моделей **не хранятся в репозитории** (они слишком тяжёлые). Используй скрипт: он скачает официальные веса YOLO26 и экспортирует их. Готовые файлы автоматически попадают в `android/app/src/main/assets/` (`.tflite`) и `ios/ClassmatesDetector/Models/` (`.tflite` + Core ML `.mlpackage` для NPU на iOS).

**Установи зависимости**

```bash
pip install ultralytics scikit-learn   # scikit-learn: INT8-модели Core ML для iOS
```

**Запусти скрипт**

```bash
python download_yolo.py base                     # рекомендуемый набор, Android + iOS
python download_yolo.py full                     # все модели, обычные + квантизованные
python download_yolo.py base --platform android  # только Android (android | ios | all)
python download_yolo.py base --platform ios --no-coreml   # iOS без NPU-моделей
python download_yolo.py base -v                  # с подробным выводом
```

| Режим  | Что экспортируется |
|--------|--------------------|
| `base` | `yolo26n`, `yolo26s` (обычные) и `yolo26m`, `yolo26l`, `yolo26x` (квантизованные, `q`) |
| `full` | все пять размеров, и обычные, и квантизованные (10 файлов) |

Примечания:

- Размер входа фиксирован: `640x480`, NMS в модель не встраивается.
- Для квантизации (INT8) используется датасет `coco8.yaml` для калибровки; Ultralytics скачивает его сам при первом запуске.
- Веса (`yolo26*.pt`) скачиваются Ultralytics при первом запуске, поэтому на этом шаге нужен интернет.
- Если в настройках приложения выбрать модель, которой нет в assets (например, `yolo26nq` после режима `base`), она не найдётся. Запусти скрипт в режиме `full`, чтобы получить всё.
- Маленькие модели (`n`, `s`) по умолчанию экспортируются обычными, а большие (`m`, `l`, `x`) квантизованными, чтобы сохранить разумные размер приложения и скорость.

### Использование

1. Запусти приложение и выдай доступ к камере.
2. Открой **Настройки**.
3. Выбери размер модели и при необходимости включи **Quantized**.
4. Нажми **Apply**, чтобы вернуться к камере с выбранной моделью.

### Структура проекта

```
classmates_detector_app/
├── android/                    # проект Android Studio
│   └── app/src/main/assets/    # сюда попадают экспортированные .tflite модели
├── ios/                        # проект Xcode (см. ios/README.md)
│   └── ClassmatesDetector/Models/  # сюда попадают .tflite и .mlpackage модели
├── download_yolo.py            # скачивает веса YOLO26 и экспортирует их для обеих платформ
└── README.md
```

<!-- TODO: поправить под реальную структуру -->

### Технологии

- Kotlin
- TensorFlow Lite (LiteRT)
- Android Camera API (CameraX) <!-- TODO: уточнить -->
- YOLO26 / Ultralytics

### Участие в разработке

Pull request-ы и issue приветствуются.

### Лицензия

<!-- TODO: добавить лицензию, например MIT -->