import CoreGraphics
import DetectorCore
import Foundation
import os

/// Где лежат модели в бандле. Папка `ClassmatesDetector/Models` синхронизируется с проектом
/// (Xcode 16+), поэтому файлы, положенные туда `download_yolo.py`, попадают в бандл без правки
/// проекта: `.tflite` копируется как есть, `.mlpackage` компилируется в `.mlmodelc`.
enum ModelLocator {
    static func tfliteURL(_ spec: ModelSpec) -> URL? {
        Bundle.main.url(forResource: spec.fileStem, withExtension: "tflite")
    }

    static func coreMLURL(_ spec: ModelSpec) -> URL? {
        Bundle.main.url(forResource: spec.fileStem, withExtension: "mlmodelc")
    }
}

/// Детектор: выбранный движок + letterbox + декодер выхода. Используется из одной очереди.
final class YoloDetector {
    let spec: ModelSpec
    let backend: InferenceBackend
    private let letterbox: Letterbox
    private let decoder: YoloDecoder

    private static let log = Logger(subsystem: "ClassmatesDetector", category: "Yolo")

    init(spec: ModelSpec, backend: InferenceBackend, config: DetectorConfig) throws {
        let format = try YoloOutputFormat(shape: backend.outputShape)
        guard backend.outputCapacity >= format.elementCount else {
            throw DetectorError.unsupportedModel("output buffer holds \(backend.outputCapacity) values, expected \(format.elementCount)")
        }
        self.spec = spec
        self.backend = backend
        letterbox = Letterbox(inputWidth: backend.inputWidth, inputHeight: backend.inputHeight)
        decoder = YoloDecoder(format: format, config: config,
                              inputWidth: backend.inputWidth, inputHeight: backend.inputHeight)
        Self.log.info("Model \(spec.fileStem, privacy: .public): \(backend.computeUnit.title, privacy: .public), input \(backend.inputWidth)x\(backend.inputHeight), output \(backend.outputShape, privacy: .public)")
    }

    /// Пробует ускорители по цепочке отката (NPU → GPU → CPU), как Android-версия.
    static func load(spec: ModelSpec, preference: AcceleratorPreference, config: DetectorConfig = DetectorConfig()) throws -> YoloDetector {
        var reasons: [String] = []
        for unit in preference.fallbackChain(for: spec) {
            do {
                let backend: InferenceBackend
                switch unit {
                case .npu:
                    guard let url = ModelLocator.coreMLURL(spec) else {
                        throw DetectorError.modelNotBundled("\(spec.fileStem).mlpackage")
                    }
                    backend = try CoreMLBackend(compiledModelURL: url)
                case .gpu, .cpu:
                    guard let url = ModelLocator.tfliteURL(spec) else {
                        throw DetectorError.modelNotBundled("\(spec.fileStem).tflite")
                    }
                    backend = try LiteRTBackend(modelURL: url, computeUnit: unit)
                }
                return try YoloDetector(spec: spec, backend: backend, config: config)
            } catch {
                let reason = "\(unit.title): \(error.localizedDescription)"
                log.warning("\(reason, privacy: .public)")
                reasons.append(reason)
            }
        }
        throw DetectorError.allBackendsFailed(model: spec.fileStem, reasons: reasons)
    }

    /// Размер прямого кадра, в координатах которого возвращаются рамки.
    var frameSize: CGSize { CGSize(width: letterbox.uprightWidth, height: letterbox.uprightHeight) }

    func detect(_ frame: CameraFrame) throws -> [Detection] {
        // Поворот и зеркалирование уже сделаны соединением AVCaptureConnection, поэтому rotation = 0.
        letterbox.configure(frameWidth: frame.width, frameHeight: frame.height, rowStride: frame.rowStride, rotation: 0)
        var detections: [Detection] = []
        try backend.run(frame: frame, letterbox: letterbox) { output in
            detections = decoder.decode(output, letterbox: letterbox)
        }
        return detections
    }
}
