import AVFoundation

/// Камера: превью + поток BGRA-кадров для инференса.
///
/// В отличие от Android, где поворот кадра делался в таблице letterbox
/// (`imageInfo.rotationDegrees`), здесь поворот в портрет и зеркалирование фронтальной
/// камеры делает `AVCaptureConnection` — кадры приходят уже "прямыми" и совпадают
/// с тем, что показывает превью, поэтому оверлей не нужно отражать вручную.
final class CameraController: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate, @unchecked Sendable {
    enum CameraError: LocalizedError {
        case noCamera(AVCaptureDevice.Position)
        case cannotAddInput
        case cannotAddOutput

        var errorDescription: String? {
            switch self {
            case .noCamera(let position): return "No \(position == .front ? "front" : "back") camera on this device"
            case .cannotAddInput: return "Cannot use the camera input"
            case .cannotAddOutput: return "Cannot capture video frames"
            }
        }
    }

    let session = AVCaptureSession()

    /// Вызывается на очереди `frameQueue` для каждого кадра, который не был отброшен.
    var frameHandler: ((CVPixelBuffer) -> Void)?

    private let sessionQueue = DispatchQueue(label: "camera.session")
    private let frameQueue: DispatchQueue
    private let videoOutput = AVCaptureVideoDataOutput()
    private var currentInput: AVCaptureDeviceInput?

    init(frameQueue: DispatchQueue) {
        self.frameQueue = frameQueue
        super.init()
    }

    static func requestAccess(_ completion: @escaping (Bool) -> Void) {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            completion(true)
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { granted in
                DispatchQueue.main.async { completion(granted) }
            }
        default:
            completion(false)
        }
    }

    /// (Пере)настраивает сессию на нужную камеру и запускает её. `completion` — на главной очереди.
    func start(position: AVCaptureDevice.Position, completion: @escaping (Error?) -> Void) {
        sessionQueue.async { [self] in
            var failure: Error?
            do {
                try configure(position: position)
                if !session.isRunning { session.startRunning() }
            } catch {
                failure = error
            }
            DispatchQueue.main.async { completion(failure) }
        }
    }

    func stop() {
        sessionQueue.async { [self] in
            if session.isRunning { session.stopRunning() }
        }
    }

    private func configure(position: AVCaptureDevice.Position) throws {
        guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: position) else {
            throw CameraError.noCamera(position)
        }
        let input = try AVCaptureDeviceInput(device: device)

        session.beginConfiguration()
        defer { session.commitConfiguration() }

        // 640×480 (4:3) — как ResolutionSelector(640×480, RATIO_4_3) в Android.
        // После поворота в портрет кадр 480×640 совпадает со входом модели, и letterbox вырождается в копию.
        if session.canSetSessionPreset(.vga640x480) {
            session.sessionPreset = .vga640x480
        }

        if let old = currentInput {
            session.removeInput(old)
            currentInput = nil
        }
        guard session.canAddInput(input) else { throw CameraError.cannotAddInput }
        session.addInput(input)
        currentInput = input

        if !session.outputs.contains(videoOutput) {
            videoOutput.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
            // Аналог STRATEGY_KEEP_ONLY_LATEST: пока делегат занят, новые кадры отбрасываются.
            videoOutput.alwaysDiscardsLateVideoFrames = true
            videoOutput.setSampleBufferDelegate(self, queue: frameQueue)
            guard session.canAddOutput(videoOutput) else { throw CameraError.cannotAddOutput }
            session.addOutput(videoOutput)
        }

        if let connection = videoOutput.connection(with: .video) {
            if #available(iOS 17.0, *) {
                if connection.isVideoRotationAngleSupported(90) { connection.videoRotationAngle = 90 }
            } else if connection.isVideoOrientationSupported {
                connection.videoOrientation = .portrait
            }
            if connection.isVideoMirroringSupported {
                connection.automaticallyAdjustsVideoMirroring = false
                connection.isVideoMirrored = position == .front
            }
        }
    }

    // MARK: AVCaptureVideoDataOutputSampleBufferDelegate

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        frameHandler?(pixelBuffer)
    }
}
