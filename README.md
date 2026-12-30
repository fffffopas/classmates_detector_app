# Classmates Detector

[English](#english) | [Русский](#русский)

---

<a name="english"></a>
## 🇬🇧 English

Android app for real-time object detection on the device camera, powered by **YOLO26** and **TensorFlow Lite**. Everything runs on-device: no server and no internet connection required.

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
- `ultralytics`, `opencv-python`
- Internet connection (weights and calibration data are downloaded)
- About 2 GB of free disk space for data and model files in `full` mode

### Getting started

1. **Clone the repository**

   ```bash
   git clone https://github.com/fffffopas/classmates_detector_app.git
   cd classmates_detector_app
   ```

2. **Install dependencies**

   ```bash
   pip install ultralytics opencv-python
   ```

3. **Prepare the calibration data and export the models** with a single command:

   ```bash
   python preparation/main.py full
   ```

4. **Open the `android/` folder in Android Studio**, sync Gradle and run the app on a device.

### Exporting the models

Model weights are **not stored in the repository**. The `preparation/main.py` pipeline runs three steps in order and stops if any of them fails:

1. `preparation/prepare.py` saves the COCO archive as `data/val2017.zip`, extracts a random subset (1000 images by default) into `data/calib/images`, and creates `data/calib/calib.yaml`.
2. `resize_images.py` center-crops those images to 480×640, the same portrait shape the app feeds to the model, so calibration sees realistic inputs without padding.
3. `download_yolo.py` stores all five YOLO26 `.pt` weights in `android/app/src/main/assets/` in both modes. It reuses weights from the project root or `assets` and downloads missing ones. The Android app loads the `.tflite` models exported to the same folder.

**Commands**

```bash
python preparation/main.py full                  # recommended: every model, regular + quantized
python preparation/main.py base                  # smaller set
python preparation/main.py base -v               # verbose output
python preparation/main.py full -n 300           # use 300 calibration images instead of 1000
python preparation/main.py base --skip-calib     # calibration data already prepared, export only
python preparation/main.py full --skip-export    # only prepare calibration data
```

| Mode   | What gets exported |
|--------|--------------------|
| `base` | `yolo26n`, `yolo26s` (regular) and `yolo26m`, `yolo26l`, `yolo26x` (quantized, `q`) |
| `full` | all five sizes, both regular and quantized (10 files) |

Each script can also be run on its own; see `python <script> --help`.

**Notes on quantization**

- The export script uses **INT8** quantization (`quantize=8`) for models with the `q` suffix.
- Calibration is only used for quantized models; regular models don't need it.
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
├── data/                       # calibration data (generated, not committed)
│   ├── val2017.zip
│   └── calib/
│       ├── calib.yaml
│       └── images/
├── preparation/
│   ├── main.py                 # runs the whole pipeline
│   ├── prepare.py              # downloads COCO val2017, builds calibration set
│   ├── resize_images.py        # crops/letterboxes images to a fixed size
│   └── download_yolo.py        # downloads YOLO26 weights and exports to TFLite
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

Android-приложение для детекции объектов в реальном времени через камеру устройства на основе **YOLO26** и **TensorFlow Lite**. Всё работает на устройстве: сервер и интернет не нужны.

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
- `ultralytics`, `opencv-python`
- Интернет (загружаются веса и калибровочные данные)
- Около 2 ГБ свободного места для данных и файлов моделей в режиме `full`

### Установка и запуск

1. **Склонируй репозиторий**

   ```bash
   git clone https://github.com/fffffopas/classmates_detector_app.git
   cd classmates_detector_app
   ```

2. **Установи зависимости**

   ```bash
   pip install ultralytics opencv-python
   ```

3. **Подготовь калибровочные данные и экспортируй модели** одной командой:

   ```bash
   python preparation/main.py full
   ```

4. **Открой папку `android/` в Android Studio**, синхронизируй Gradle и запусти приложение на устройстве.

### Экспорт моделей

Веса моделей **не хранятся в репозитории**. Пайплайн `preparation/main.py` выполняет три шага по порядку и останавливается, если какой-то из них упал:

1. `preparation/prepare.py` сохраняет архив COCO в `data/val2017.zip`, извлекает случайную выборку (по умолчанию 1000 картинок) в `data/calib/images` и создаёт `data/calib/calib.yaml`.
2. `resize_images.py` обрезает эти картинки по центру до 480×640, то есть до той же портретной формы, что приложение подаёт в модель. Так калибровка видит реалистичные данные без серых полей.
3. `download_yolo.py` сохраняет все пять файлов весов YOLO26 `.pt` в `android/app/src/main/assets/` в обоих режимах. Скрипт использует веса из корня проекта или `assets` и скачивает недостающие. Android-приложение загружает модели `.tflite`, экспортированные в ту же папку.

**Команды**

```bash
python preparation/main.py full                  # рекомендуется: все модели, обычные + квантованные
python preparation/main.py base                  # уменьшенный набор
python preparation/main.py base -v               # подробный вывод
python preparation/main.py full -n 300           # 300 калибровочных картинок вместо 1000
python preparation/main.py base --skip-calib     # калибровка уже готова, только экспорт
python preparation/main.py full --skip-export    # только подготовить калибровку
```

| Режим  | Что экспортируется |
|--------|--------------------|
| `base` | `yolo26n`, `yolo26s` (обычные) и `yolo26m`, `yolo26l`, `yolo26x` (квантованные, `q`) |
| `full` | все пять размеров, и обычные, и квантованные (10 файлов) |

Каждый скрипт можно запускать и отдельно, см. `python <скрипт> --help`.

**О квантовании**

- Скрипт экспортирует модели с суффиксом `q` с квантованием **INT8** (`quantize=8`).
- Калибровка нужна только квантованным моделям, обычным она не требуется.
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
├── data/                       # калибровочные данные (генерируются, не коммитятся)
│   ├── val2017.zip
│   └── calib/
│       ├── calib.yaml
│       └── images/
├── preparation/
│   ├── main.py                 # запускает весь пайплайн
│   ├── prepare.py              # скачивает COCO val2017, собирает калибровочный набор
│   ├── resize_images.py        # приводит картинки к одному размеру (crop/letterbox)
│   └── download_yolo.py        # скачивает веса YOLO26 и экспортирует в TFLite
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