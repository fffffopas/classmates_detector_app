import AVFoundation
import Combine
import DetectorCore
import Foundation
import QuartzCore

/// Сохраняемые настройки (в Android выбор модели не переживал перезапуск — здесь переживает).
struct DetectorSettings: Codable, Equatable {
    var model: ModelSpec
    var accelerator: AcceleratorPreference

    static let `default` = DetectorSettings(model: AccuracyPreset.low.model, accelerator: .auto)
    private static let key = "detectorSettings"

    static func load() -> DetectorSettings {
        guard let data = UserDefaults.standard.data(forKey: key),
              let settings = try? JSONDecoder().decode(DetectorSettings.self, from: data) else { return .default }
        return settings
    }

    func save() {
        if let data = try? JSONEncoder().encode(self) { UserDefaults.standard.set(data, forKey: Self.key) }
    }
}

/// Состояние главного экрана. Все свойства меняются только на главной очереди.
final class DetectorViewModel: ObservableObject {
    @Published private(set) var detections: [Detection] = []
    @Published private(set) var frameSize = CGSize(width: 1, height: 1)
    @Published private(set) var statusText = "Loading model..."
    @Published private(set) var modelText = ""
    @Published private(set) var errorText: String?
    @Published private(set) var cameraReady = false
    @Published private(set) var settings: DetectorSettings

    let camera: CameraController
    private let pipeline: DetectionPipeline

    private var generation = 0
    private var useFrontCamera = false
    private var started = false
    private var frameCount = 0
    private var lastFpsTime = CACurrentMediaTime()
    private var lastDetectMs = 0.0

    init() {
        let pipeline = DetectionPipeline()
        self.pipeline = pipeline
        settings = DetectorSettings.load()
        camera = CameraController(frameQueue: pipeline.queue)
        camera.frameHandler = { [pipeline] pixelBuffer in pipeline.process(pixelBuffer) }
        pipeline.onResult = { [weak self] result in self?.handle(result) }
        pipeline.onModelLoaded = { [weak self] result, generation in self?.handleLoaded(result, generation: generation) }
    }

    /// Как в Android: сначала грузим модель, параллельно спрашиваем доступ к камере.
    func start() {
        guard !started else { return }
        started = true
        loadCurrentModel()
        CameraController.requestAccess { [weak self] granted in
            guard let self else { return }
            if granted {
                self.startCamera()
            } else {
                self.errorText = "Need permission on camera (Settings → Privacy → Camera)."
            }
        }
    }

    func apply(preset: AccuracyPreset) {
        var updated = settings
        updated.model = preset.model
        apply(settings: updated)
    }

    func apply(settings newSettings: DetectorSettings) {
        settings = newSettings
        settings.save()
        loadCurrentModel()
    }

    func switchCamera() {
        guard cameraReady else { return }
        useFrontCamera.toggle()
        detections = []
        startCamera()
    }

    // MARK: - Private

    private func loadCurrentModel() {
        generation += 1
        detections = []
        errorText = nil
        statusText = "Loading model..."
        modelText = settings.model.fileStem
        pipeline.loadModel(settings.model, preference: settings.accelerator, generation: generation)
    }

    private func startCamera() {
        cameraReady = false
        camera.start(position: useFrontCamera ? .front : .back) { [weak self] error in
            guard let self else { return }
            if let error {
                self.errorText = error.localizedDescription
                // Например, на симуляторе камеры нет: оставляем кнопку активной только при живой сессии.
                self.cameraReady = self.camera.session.isRunning
            } else {
                self.cameraReady = true
            }
        }
    }

    private func handleLoaded(_ result: Result<LoadedModelInfo, Error>, generation: Int) {
        guard generation == self.generation else { return }
        switch result {
        case .success(let info):
            let note = info.note.map { " (\($0))" } ?? ""
            modelText = "\(info.spec.fileStem) · \(info.computeUnit.title)\(note)"
            statusText = "FPS: –"
            frameCount = 0
            lastFpsTime = CACurrentMediaTime()
        case .failure(let error):
            modelText = settings.model.fileStem
            statusText = "Model not loaded"
            errorText = error.localizedDescription
        }
    }

    private func handle(_ result: FrameResult) {
        guard result.generation == generation else { return }
        detections = result.detections
        frameSize = result.frameSize
        lastDetectMs = result.detectMs

        frameCount += 1
        let now = CACurrentMediaTime()
        if now - lastFpsTime >= 1 {
            statusText = String(format: "FPS: %ld | detect: %.0f ms", frameCount, lastDetectMs)
            frameCount = 0
            lastFpsTime = now
        }
    }
}
