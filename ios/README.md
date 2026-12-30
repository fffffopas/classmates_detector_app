# Classmates Detector — iOS

Порт Android-приложения (`android/`, Kotlin) на Swift: детекция людей с камеры в реальном
времени на YOLO26, полностью на устройстве.

## Требования

- Xcode 16+ (проект использует синхронизируемые папки, формат Xcode 16), iOS 16+.
- iPhone с A12 или новее для NPU (Neural Engine). CPU/GPU работают на любом iPhone с iOS 16.
- Симулятор: только Apple silicon Mac (бинарники LiteRT для симулятора — arm64), камеры в симуляторе нет.

## Запуск

```bash
pip install ultralytics opencv-python scikit-learn "numpy<=2.3.5"
python preparation/main.py full --platform ios     # из корня репозитория: калибровка + экспорт
open ios/ClassmatesDetector.xcodeproj
```

`main.py` готовит калибровочный набор (`data/calib`) и вызывает `download_yolo.py`; подробнее —
в корневом [README](../README.md#exporting-the-models). Только экспорт, без калибровки:
`python preparation/download_yolo.py full --platform ios` (квантованные `.tflite` тогда калибруются на `coco8.yaml`).

В Xcode: таргет **ClassmatesDetector** → *Signing & Capabilities* → выбрать свою команду →
запуск на iPhone. Пакеты (LiteRT-Swift, локальный `DetectorCore`) Xcode подтянет сам.

> FPS меряйте в Release (*Product → Scheme → Edit Scheme → Run → Build Configuration*).
> В Debug Swift-код препроцессинга собирается с `-Onone` и в разы медленнее.

## Пресеты

Меню **Parameters** совпадает с Android v1.1: *Low* — `yolo26n`, *Mid* — `yolo26s`,
*High* — `yolo26m` (все обычные, не квантованные). Остальные модели и квантование выбираются в
*Advanced...*. Пресет *High* требует `yolo26m.tflite`, который режим `base` не экспортирует
(там `m` только квантованная) — используйте `full`.

## Ускорители

| В настройках | Движок | Модель | Что происходит |
|---|---|---|---|
| CPU | LiteRT `CompiledModel`, XNNPACK | `.tflite` | тот же файл, что на Android |
| GPU | LiteRT `CompiledModel`, Metal | `.tflite` | неподдержанные операции LiteRT сам выполняет на CPU — UI покажет `partly on CPU` |
| NPU | Core ML, `.cpuAndNeuralEngine` | `.mlpackage` | Core ML распределяет слои между ANE и CPU |
| Auto | — | — | как на Android: квантизованные модели NPU → GPU → CPU, обычные GPU → CPU |

При ошибке выбранного ускорителя приложение откатывается на следующий по цепочке и показывает,
на чём модель реально работает (справа сверху).

### Почему NPU через Core ML, а не через `.tflite`

На Android NPU доступен через LiteRT (Qualcomm QNN). В LiteRT для iOS (`LiteRT-Swift` 2.4.1)
поддержка Apple Neural Engine есть в исходниках (`AppleCoreAiOptions`), но **не входит в
релизные бинарники**, а старые делегаты TFLite (Core ML/Metal) в Swift-пакет не включены.
Публичный путь к ANE на iOS — Core ML, поэтому для NPU `download_yolo.py` дополнительно
экспортирует `.mlpackage`. Формат `.tflite` для CPU/GPU сохранён, файлы общие с Android.
Когда LiteRT начнёт поставлять ANE для iOS, NPU можно будет перевести на `.tflite` заменой
одного бэкенда (`Inference/CoreMLBackend.swift`).

## Модели

Файлы кладутся в `ios/ClassmatesDetector/Models/` (в git не попадают). Папка синхронизирована
с проектом: всё, что в ней лежит, автоматически входит в приложение, `.mlpackage` при сборке
компилируется в `.mlmodelc`.

| Файл | Экспорт | Вход | Выход |
|---|---|---|---|
| `yolo26X.tflite` | LiteRT FP32, end2end | `[1, 3, 640, 480]` float32 (NCHW) | `[1, 1000, 6]` — `x1, y1, x2, y2, score, class` в пикселях |
| `yolo26Xq.tflite` | LiteRT static INT8, калибровка на `data/calib` | `[1, 3, 640, 480]` float32 | `[1, 84, 6300]` — сырой выход, координаты нормализованы к [0, 1] |
| `yolo26X.mlpackage` | Core ML FP16, end2end | RGB-картинка 480×640 | `[1, 1000, 6]` |
| `yolo26Xq.mlpackage` | Core ML, INT8-веса | RGB-картинка 480×640 | `[1, 1000, 6]` |

Формат выхода определяется по форме тензора (`YoloOutputFormat`), а не по флагу «quantized»,
как на Android, поэтому оба пути постобработки работают с любым движком.

## Структура

```
ios/
├── ClassmatesDetector.xcodeproj
├── ClassmatesDetector/              # приложение (SwiftUI + AVFoundation)
│   ├── App/                         # точка входа
│   ├── Camera/CameraController      # AVCaptureSession, кадры BGRA 480×640 (портрет)
│   ├── Inference/
│   │   ├── LiteRTBackend            # .tflite, CPU / GPU
│   │   ├── CoreMLBackend            # .mlpackage, NPU
│   │   ├── YoloDetector             # выбор бэкенда с откатом, letterbox + декодер
│   │   └── DetectionPipeline        # одна последовательная очередь инференса
│   ├── UI/                          # экран камеры, оверлей, настройки
│   └── Models/                      # сюда download_yolo.py кладёт модели
└── DetectorCore/                    # Swift-пакет без зависимостей от iOS
    ├── Sources/DetectorCore/        # letterbox, декодирование YOLO, NMS, каталог моделей
    └── Tests/DetectorCoreTests/
```

Соответствие Android → iOS:

| Android | iOS |
|---|---|
| `YoloDetector.kt` (`rebuildMap`, `PostProcess`, NMS) | `DetectorCore` (`Letterbox`, `PostProcess`, `YoloDecoder`) + `Inference/*` |
| `MainActivity.kt` (CameraX, executors, FPS) | `CameraController`, `DetectionPipeline`, `DetectorViewModel`, `ContentView` |
| `OverlayView.kt` | `DetectionOverlay` |
| `SettingActivity.kt` | `SettingsView` (+ выбор ускорителя, наличие файлов) |

Отличия по поведению:

- Поворот в портрет и зеркалирование фронтальной камеры делает `AVCaptureConnection`,
  поэтому кадры совпадают с превью и оверлей не отражается вручную.
- Выбор модели и ускорителя сохраняется между запусками.
- Если модели нет в бандле, приложение показывает ошибку с подсказкой, а не падает.

## Тесты

```bash
cd ios/DetectorCore && swift test
```

Тесты покрывают letterbox (поля, поворот, NCHW/NHWC, обратное отображение рамок), декодирование
обоих форматов выхода, NMS и каталог моделей. Пакет не зависит от iOS-фреймворков и собирается
также на Linux.
