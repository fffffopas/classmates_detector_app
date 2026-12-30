import CoreGraphics
import CoreVideo
import DetectorCore
import Foundation
import QuartzCore

/// Результат обработки одного кадра.
struct FrameResult {
    /// Номер запроса загрузки модели, которой получен результат.
    let generation: Int
    let detections: [Detection]
    let frameSize: CGSize
    let detectMs: Double
}

/// Сведения о загруженной модели для UI.
struct LoadedModelInfo {
    let generation: Int
    let spec: ModelSpec
    let computeUnit: ComputeUnit
    let note: String?
}

/// Очередь инференса: одна последовательная очередь владеет детектором и обрабатывает кадры.
///
/// Аналог `inferenceExecutor` + `busy`/`switching` из Android-версии: камера доставляет кадры
/// прямо в `queue` с `alwaysDiscardsLateVideoFrames = true`, поэтому, пока идёт инференс или
/// загрузка модели, новые кадры отбрасываются системой, а гонок за детектор нет по построению.
final class DetectionPipeline: @unchecked Sendable {
    let queue = DispatchQueue(label: "detector.pipeline", qos: .userInitiated)

    /// Вызываются на главной очереди.
    var onResult: ((FrameResult) -> Void)?
    var onModelLoaded: ((Result<LoadedModelInfo, Error>, Int) -> Void)?

    // Доступ только из `queue`.
    private var detector: YoloDetector?
    private var detectorGeneration = 0

    /// Ставит загрузку модели в очередь. `generation` растёт с каждым запросом;
    /// по нему UI отбрасывает результаты от предыдущей модели.
    func loadModel(_ spec: ModelSpec, preference: AcceleratorPreference, generation: Int) {
        queue.async { [self] in
            // Сначала освобождаем старую модель: две большие модели одновременно в памяти не нужны.
            detector = nil
            detectorGeneration = generation
            let result: Result<LoadedModelInfo, Error>
            do {
                let loaded = try YoloDetector.load(spec: spec, preference: preference)
                detector = loaded
                result = .success(LoadedModelInfo(
                    generation: generation, spec: spec,
                    computeUnit: loaded.backend.computeUnit, note: loaded.backend.note
                ))
            } catch {
                result = .failure(error)
            }
            DispatchQueue.main.async { [weak self] in self?.onModelLoaded?(result, generation) }
        }
    }

    /// Вызывается камерой на `queue`.
    func process(_ pixelBuffer: CVPixelBuffer) {
        dispatchPrecondition(condition: .onQueue(queue))
        guard let detector else { return }
        let t0 = CACurrentMediaTime()
        let detections: [Detection]?
        do {
            detections = try CameraFrame.withLocked(pixelBuffer) { try detector.detect($0) }
        } catch {
            NSLog("Detection failed: \(error)")
            return
        }
        guard let detections else { return }
        let result = FrameResult(
            generation: detectorGeneration,
            detections: detections,
            frameSize: detector.frameSize,
            detectMs: (CACurrentMediaTime() - t0) * 1000
        )
        DispatchQueue.main.async { [weak self] in self?.onResult?(result) }
    }
}
