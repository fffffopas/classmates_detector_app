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
- Optional **quantized** model (`q`) that runs on the Qualcomm NPU when available
- Automatic accelerator fallback: NPU → GPU → CPU
- iOS: CPU / GPU (Metal) via LiteRT, NPU (Apple Neural Engine) via Core ML
- Settings screen to switch the model and quantization on the fly
- Fully offline, on-device inference

### Models

| Model    | Speed     | Accuracy  | Regular file     | Quantized file    |
|----------|-----------|-----------|------------------|-------------------|
| yolo26n  | fastest   | lowest    | `yolo26n.tflite` | `yolo26nq.tflite` |
| yolo26s  | fast      | low       | `yolo26s.tflite` | `yolo26sq.tflite` |
| yolo26m  | medium    | medium    | `yolo26m.tflite` | `yolo26mq.tflite` |
| yolo26l  | slow      | high      | `yolo26l.tflite` | `yolo26lq.tflite` |
| yolo26x  | slowest   | highest   | `yolo26x.tflite` | `yolo26xq.tflite` |

Naming rule: `yolo26<size>.tflite` for the regular (FP32) model and `yolo26<size>q.tflite` for the quantized one. The iOS NPU uses Core ML models with the same names: `yolo26<size>.mlpackage` / `yolo26<size>q.mlpackage`.

Model input is **480×640 (width × height, portrait)**, matching the rotated camera frame, so no letterbox padding is needed at runtime. NMS is not embedded in the quantized models; the app performs it itself.

### Requirements

**Android app**

- Android Studio (latest stable)
- Android device, Android 8.0+ (API 26+) <!-- TODO: check minSdk -->
- Camera permission
- For NPU acceleration: a device with a supported Qualcomm Snapdragon chip (tested on Galaxy S25)

**iOS app** (details in [`ios/README.md`](ios/README.md))

- Xcode 16+, iPhone with iOS 16+
- For NPU acceleration: Apple Neural Engine (A12 or newer)

**Model export**

- Python 3.9+
- `ultralytics` and `opencv-python`. This Core ML exporter also requires NumPy 2.3.5 or earlier and `scikit-learn` for quantized models.
- Internet connection (weights and calibration data are downloaded)
- About 2 GB of free disk space for Android data and model files in `full` mode. Core ML exports require additional space.

### Getting started

1. **Clone the repository**

   ```bash
   git clone https://github.com/fffffopas/classmates_detector_app.git
   cd classmates_detector_app
   ```

2. **Install dependencies**

   ```bash
   pip install ultralytics opencv-python scikit-learn "numpy<=2.3.5"
   ```

3. **Prepare the calibration data and export the models** with a single command:

   ```bash
   python preparation/main.py full
   ```

4. **Open the `android/` folder in Android Studio**, sync Gradle and run the app on a device.
   For iOS, open `ios/ClassmatesDetector.xcodeproj` in Xcode, pick your signing team and run on an iPhone.

### Exporting the models

Model weights are **not stored in the repository**. The `preparation/main.py` pipeline runs these steps in order and stops if any of them fails:

1. `preparation/prepare.py` saves the COCO archive as `data/val2017.zip` and extracts a random subset (1000 images by default) into `data/calib/images`, then creates `data/calib/calib.yaml`.
2. `preparation/resize_images.py` center-crops those images to 480×640, the same portrait shape the app feeds to the model, so calibration sees realistic inputs without padding.
3. `preparation/download_yolo.py` stores all five YOLO26 `.pt` weights in `android/app/src/main/assets/` and exports the selected formats: `.tflite` into `android/app/src/main/assets/` and `ios/ClassmatesDetector/Models/`, plus Core ML `.mlpackage` (iOS NPU) into `ios/ClassmatesDetector/Models/`.
4. With `--platform android` or `--platform all`, `preparation/download_osnet.py` creates the missing OSNet assets with random weights for benchmarking. It writes `osnet.tflite` for batch 1 and `osnet_batch_<size>.tflite` for larger batches in `android/app/src/main/assets/`. Android selects the smallest batch for tracks due for an update. OSNet runs independently on CPU when YOLO uses GPU. Otherwise OSNet tries GPU first, then CPU. By default, new tracks are processed as soon as the worker is free and matched tracks are refreshed every four YOLO frames. For benchmarking, enable **Advanced → OSNet on every available frame**. Busy workers skip frames without queuing them. To generate these assets separately, install `litert-torch` and run `python preparation/download_osnet.py`.

**Commands**

```bash
python preparation/main.py full                  # recommended: every model, regular + quantized
python preparation/main.py base                  # smaller set
python preparation/main.py base -v               # verbose output
python preparation/main.py full -n 300           # use 300 calibration images instead of 1000
python preparation/main.py base --skip-calib     # calibration data already prepared, export only
python preparation/main.py full --skip-export    # only prepare calibration data
python preparation/main.py full --platform android           # only Android (android | ios | all, default all)
python preparation/main.py full --platform ios --no-coreml   # iOS without the Core ML (NPU) models
```

| Mode   | What gets exported |
|--------|--------------------|
| `base` | `yolo26n`, `yolo26s` (regular) and `yolo26m`, `yolo26l`, `yolo26x` (quantized, `q`) |
| `full` | all five sizes, both regular and quantized (10 files per format) |

Each script can also be run on its own; see `python <script> --help`. If `download_yolo.py` is run without the prepared calibration set, it falls back to `coco8.yaml` and prints a warning.

**Notes on quantization**

- LiteRT models with the `q` suffix use static **INT8** quantization (`quantize=8`).
- Calibration is only used for quantized models; regular models don't need it.
- Core ML models for iOS don't use calibration: the regular ones are FP16, the quantized ones have INT8 weights.
- If you change the number of calibration images (`-n`), delete `data/calib/images` first so old and new images don't mix.
- The `data/` folder is large and should not be committed; it is listed in `.gitignore`.

### Usage

1. Launch the app and grant camera access.
2. Open **Settings**.
3. Pick a model size and toggle **Quantized** if needed.
4. Tap **Apply** to return to the camera with the selected model.

If you pick a model that was not exported (e.g. `yolo26nq` after `base` mode), it will not be found. Run `python preparation/main.py full --skip-calib` to export everything.

### Project structure

```
classmates_detector_app/
├── android/                    # Android Studio project
│   └── app/src/main/assets/    # YOLO26 .pt weights and exported .tflite models
├── ios/                        # Xcode project (see ios/README.md)
│   ├── ClassmatesDetector/Models/  # exported .tflite + .mlpackage models go here
│   └── DetectorCore/           # platform-independent Swift package (pre/post-processing, NMS)
├── data/                       # calibration data (generated, not committed)
│   ├── val2017.zip
│   └── calib/
│       ├── calib.yaml
│       └── images/
├── preparation/
│   ├── main.py                 # runs the whole pipeline
│   ├── prepare.py              # downloads COCO val2017, builds calibration set
│   ├── resize_images.py        # crops/letterboxes images to a fixed size
│   └── download_yolo.py        # downloads YOLO26 weights and exports them for both platforms
└── README.md
```

<!-- TODO: adjust to the real structure -->

### Tech stack

- Android: Kotlin, LiteRT (TensorFlow Lite), Qualcomm NPU via LiteRT NPU accelerator, CameraX
- iOS: Swift, SwiftUI, LiteRT-Swift (CPU / Metal GPU), Core ML (Neural Engine), AVFoundation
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
- Опциональная **квантованная** модель (`q`), которая при наличии работает на NPU Qualcomm
- Автоматический выбор ускорителя: NPU → GPU → CPU
- iOS: CPU / GPU (Metal) через LiteRT, NPU (Apple Neural Engine) через Core ML
- Экран настроек для смены модели и квантования
- Полностью офлайн

### Модели

| Модель   | Скорость       | Точность       | Обычный файл     | Квантованный файл |
|----------|----------------|----------------|------------------|-------------------|
| yolo26n  | максимальная   | минимальная    | `yolo26n.tflite` | `yolo26nq.tflite` |
| yolo26s  | высокая        | низкая         | `yolo26s.tflite` | `yolo26sq.tflite` |
| yolo26m  | средняя        | средняя        | `yolo26m.tflite` | `yolo26mq.tflite` |
| yolo26l  | низкая         | высокая        | `yolo26l.tflite` | `yolo26lq.tflite` |
| yolo26x  | минимальная    | максимальная   | `yolo26x.tflite` | `yolo26xq.tflite` |

Правило имён: `yolo26<размер>.tflite` для обычной (FP32) модели и `yolo26<размер>q.tflite` для квантованной. Для NPU на iOS используются Core ML-модели с теми же именами: `yolo26<размер>.mlpackage` / `yolo26<размер>q.mlpackage`.

Вход модели **480×640 (ширина × высота, портрет)**: совпадает с повёрнутым кадром камеры, поэтому в приложении не нужны серые поля. В квантованные модели NMS не встроен, приложение делает его само.

### Требования

**Android-приложение**

- Android Studio (последняя стабильная версия)
- Устройство с Android 8.0+ (API 26+) <!-- TODO: проверить minSdk -->
- Разрешение на использование камеры
- Для работы на NPU: устройство с поддерживаемым Qualcomm Snapdragon (проверено на Galaxy S25)

**iOS-приложение** (подробности в [`ios/README.md`](ios/README.md))

- Xcode 16+, iPhone с iOS 16+
- Для работы на NPU: Apple Neural Engine (A12 и новее)

**Экспорт моделей**

- Python 3.9+
- `ultralytics` и `opencv-python`. Для экспорта Core ML также нужен NumPy версии 2.3.5 или ниже, а для квантованных моделей — `scikit-learn`.
- Интернет (загружаются веса и калибровочные данные)
- Около 2 ГБ свободного места для данных и моделей Android в режиме `full`. Для экспорта Core ML понадобится дополнительное место.

### Установка и запуск

1. **Склонируй репозиторий**

   ```bash
   git clone https://github.com/fffffopas/classmates_detector_app.git
   cd classmates_detector_app
   ```

2. **Установи зависимости**

   ```bash
   pip install ultralytics opencv-python scikit-learn "numpy<=2.3.5"
   ```

3. **Подготовь калибровочные данные и экспортируй модели** одной командой:

   ```bash
   python preparation/main.py full
   ```

4. **Открой папку `android/` в Android Studio**, синхронизируй Gradle и запусти приложение на устройстве.
   Для iOS открой `ios/ClassmatesDetector.xcodeproj` в Xcode, выбери команду для подписи и запусти на iPhone.

### Экспорт моделей

Веса моделей **не хранятся в репозитории**. Пайплайн `preparation/main.py` выполняет эти шаги по порядку и останавливается при ошибке:

1. `preparation/prepare.py` сохраняет архив COCO в `data/val2017.zip`, извлекает случайную выборку (по умолчанию 1000 картинок) в `data/calib/images` и создаёт `data/calib/calib.yaml`.
2. `preparation/resize_images.py` обрезает эти картинки по центру до 480×640, то есть до той же портретной формы, что приложение подаёт в модель. Так калибровка видит реалистичные данные без серых полей.
3. `preparation/download_yolo.py` сохраняет все пять файлов весов YOLO26 `.pt` в `android/app/src/main/assets/` и экспортирует выбранные форматы: `.tflite` в `android/app/src/main/assets/` и `ios/ClassmatesDetector/Models/`, а Core ML `.mlpackage` (NPU на iOS) в `ios/ClassmatesDetector/Models/`.
4. При `--platform android` или `--platform all` скрипт `preparation/download_osnet.py` создаёт недостающие файлы OSNet со случайными весами для замеров. В `android/app/src/main/assets/` записывается `osnet.tflite` для батча из одного кропа и `osnet_batch_<size>.tflite` для больших батчей. Android выбирает минимальный батч для людей, которым пора обновить эмбеддинг. Если YOLO работает на GPU, OSNet выполняется отдельно на CPU. В остальных случаях OSNet сначала пробует GPU, затем CPU. Новые треки обрабатываются при первой возможности, повторные — раз в четыре кадра YOLO. Для замеров можно включить **Advanced → OSNet on every available frame**. Пока OSNet занят, кадры для него пропускаются без накопления очереди. Для отдельной генерации установи `litert-torch` и запусти `python preparation/download_osnet.py`.

**Команды**

```bash
python preparation/main.py full                  # рекомендуется: все модели, обычные + квантованные
python preparation/main.py base                  # уменьшенный набор
python preparation/main.py base -v               # подробный вывод
python preparation/main.py full -n 300           # 300 калибровочных картинок вместо 1000
python preparation/main.py base --skip-calib     # калибровка уже готова, только экспорт
python preparation/main.py full --skip-export    # только подготовить калибровку
python preparation/main.py full --platform android           # только Android (android | ios | all, по умолчанию all)
python preparation/main.py full --platform ios --no-coreml   # iOS без Core ML-моделей (NPU)
```

| Режим  | Что экспортируется |
|--------|--------------------|
| `base` | `yolo26n`, `yolo26s` (обычные) и `yolo26m`, `yolo26l`, `yolo26x` (квантованные, `q`) |
| `full` | все пять размеров, и обычные, и квантованные (10 файлов каждого формата) |

Каждый скрипт можно запускать и отдельно, см. `python <скрипт> --help`. Если запустить `download_yolo.py` без подготовленной калибровки, он откатится на `coco8.yaml` и выведет предупреждение.

**О квантовании**

- LiteRT-модели с суффиксом `q` используют статическое квантование **INT8** (`quantize=8`).
- Калибровка нужна только квантованным моделям, обычным она не требуется.
- Core ML-модели для iOS калибровку не используют: обычные — FP16, квантованные — с INT8-весами.
- Если меняешь число калибровочных картинок (`-n`), сначала удали `data/calib/images`, чтобы старые и новые картинки не смешались.
- Папка `data/` большая и не должна попадать в git, она добавлена в `.gitignore`.

### Использование

1. Запусти приложение и выдай доступ к камере.
2. Открой **Настройки**.
3. Выбери размер модели и при необходимости включи **Quantized**.
4. Нажми **Apply**, чтобы вернуться к камере с выбранной моделью.

Если выбрать модель, которой нет в assets (например, `yolo26nq` после режима `base`), она не найдётся. Запусти `python preparation/main.py full --skip-calib`, чтобы экспортировать всё.

### Структура проекта

```
classmates_detector_app/
├── android/                    # проект Android Studio
│   └── app/src/main/assets/    # веса YOLO26 .pt и экспортированные модели .tflite
├── ios/                        # проект Xcode (см. ios/README.md)
│   ├── ClassmatesDetector/Models/  # сюда попадают .tflite и .mlpackage модели
│   └── DetectorCore/           # платформенно-независимый Swift-пакет (пре/постобработка, NMS)
├── data/                       # калибровочные данные (генерируются, не коммитятся)
│   ├── val2017.zip
│   └── calib/
│       ├── calib.yaml
│       └── images/
├── preparation/
│   ├── main.py                 # запускает весь пайплайн
│   ├── prepare.py              # скачивает COCO val2017, собирает калибровочный набор
│   ├── resize_images.py        # приводит картинки к одному размеру (crop/letterbox)
│   └── download_yolo.py        # скачивает веса YOLO26 и экспортирует их для обеих платформ
└── README.md
```

<!-- TODO: поправить под реальную структуру -->

### Технологии

- Android: Kotlin, LiteRT (TensorFlow Lite), NPU Qualcomm через LiteRT NPU accelerator, CameraX
- iOS: Swift, SwiftUI, LiteRT-Swift (CPU / Metal GPU), Core ML (Neural Engine), AVFoundation
- YOLO26 / Ultralytics

### Участие в разработке

Pull request-ы и issue приветствуются.

### Лицензия

<!-- TODO: добавить лицензию, например MIT -->
