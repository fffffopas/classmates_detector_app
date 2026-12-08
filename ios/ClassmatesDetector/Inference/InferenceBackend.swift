import CoreVideo
import DetectorCore
import Foundation

/// Кадр камеры с захваченным (locked) базовым адресом. Живёт только внутри `CameraFrame.withLocked`.
struct CameraFrame {
    let pixelBuffer: CVPixelBuffer
    let base: UnsafePointer<UInt8>
    let width: Int
    let height: Int
    let rowStride: Int
    let pixelLayout: PixelLayout

    /// Блокирует буфер на чтение и вызывает `body`. Возвращает `nil`, если формат не BGRA.
    static func withLocked<R>(_ pixelBuffer: CVPixelBuffer, _ body: (CameraFrame) throws -> R) rethrows -> R? {
        guard CVPixelBufferGetPixelFormatType(pixelBuffer) == kCVPixelFormatType_32BGRA,
              !CVPixelBufferIsPlanar(pixelBuffer) else { return nil }
        guard CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly) == kCVReturnSuccess else { return nil }
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return nil }
        let frame = CameraFrame(
            pixelBuffer: pixelBuffer,
            base: UnsafePointer(base.assumingMemoryBound(to: UInt8.self)),
            width: CVPixelBufferGetWidth(pixelBuffer),
            height: CVPixelBufferGetHeight(pixelBuffer),
            rowStride: CVPixelBufferGetBytesPerRow(pixelBuffer),
            pixelLayout: .bgra
        )
        return try body(frame)
    }
}

/// Движок инференса. Реализации не потокобезопасны: используются из одной очереди.
protocol InferenceBackend: AnyObject {
    var computeUnit: ComputeUnit { get }
    /// Размер входа модели (берётся из самой модели, а не захардкожен).
    var inputWidth: Int { get }
    var inputHeight: Int { get }
    /// Форма первого выхода модели.
    var outputShape: [Int] { get }
    /// Сколько float-значений гарантированно доступно в выходном буфере.
    var outputCapacity: Int { get }
    /// Пояснение для UI, например о частичном откате на CPU.
    var note: String? { get }

    /// Препроцессинг кадра через `letterbox`, инференс и передача выхода в `handleOutput`.
    /// Указатель в `handleOutput` валиден только внутри замыкания.
    func run(
        frame: CameraFrame,
        letterbox: Letterbox,
        handleOutput: (UnsafeBufferPointer<Float>) -> Void
    ) throws
}

enum DetectorError: LocalizedError {
    case modelNotBundled(String)
    case unsupportedComputeUnit(ComputeUnit, String)
    case unsupportedModel(String)
    case allBackendsFailed(model: String, reasons: [String])

    var errorDescription: String? {
        switch self {
        case .modelNotBundled(let file):
            return "\(file) is not in the app bundle. Run `python download_yolo.py full --platform ios` and rebuild."
        case .unsupportedComputeUnit(let unit, let why):
            return "\(unit.title) is unavailable: \(why)"
        case .unsupportedModel(let why):
            return "Unsupported model: \(why)"
        case .allBackendsFailed(let model, let reasons):
            return "Could not load \(model) on any accelerator:\n" + reasons.joined(separator: "\n")
        }
    }
}
