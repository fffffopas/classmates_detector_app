import CoreML
import CoreVideo
import DetectorCore
import Foundation

/// NPU-путь: Core ML-модель (`yolo26*.mlpackage`, Xcode компилирует её в `.mlmodelc`)
/// с `computeUnits = .cpuAndNeuralEngine`.
///
/// Почему не `.tflite`: в LiteRT для iOS поддержка Apple Neural Engine пока не
/// поставляется, а единственный публичный путь к ANE на iOS — Core ML.
/// Core ML сам решает, какие слои уйдут на ANE; неподдержанные выполняются на CPU.
final class CoreMLBackend: InferenceBackend {
    let computeUnit: ComputeUnit = .npu
    let inputWidth: Int
    let inputHeight: Int
    private(set) var outputShape: [Int]
    private(set) var outputCapacity: Int
    let note: String? = "Core ML"

    private let model: MLModel
    private let inputName: String
    private let outputName: String
    private let pool: CVPixelBufferPool
    private var scratch: [Float] = []

    init(compiledModelURL: URL) throws {
        let config = MLModelConfiguration()
        config.computeUnits = .cpuAndNeuralEngine
        let mlModel = try MLModel(contentsOf: compiledModelURL, configuration: config)
        let description = mlModel.modelDescription

        guard let input = description.inputDescriptionsByName.first(where: { $0.value.type == .image }),
              let constraint = input.value.imageConstraint else {
            throw DetectorError.unsupportedModel("Core ML model has no image input")
        }
        guard let output = description.outputDescriptionsByName
            .filter({ $0.value.type == .multiArray })
            .min(by: { $0.key < $1.key }) else {
            throw DetectorError.unsupportedModel("Core ML model has no multi-array output")
        }

        let width = constraint.pixelsWide
        let height = constraint.pixelsHigh
        let attributes: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: width,
            kCVPixelBufferHeightKey as String: height,
            kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any](),
        ]
        var createdPool: CVPixelBufferPool?
        guard CVPixelBufferPoolCreate(nil, nil, attributes as CFDictionary, &createdPool) == kCVReturnSuccess,
              let pixelPool = createdPool else {
            throw DetectorError.unsupportedModel("cannot allocate \(width)x\(height) pixel buffers")
        }

        model = mlModel
        inputName = input.key
        outputName = output.key
        inputWidth = width
        inputHeight = height
        pool = pixelPool
        outputShape = output.value.multiArrayConstraint?.shape.map(\.intValue) ?? []
        outputCapacity = outputShape.reduce(1, *)

        // Прогрев: первая инференция на ANE включает компиляцию под устройство (может занять секунды),
        // заодно узнаём фактическую форму выхода (у гибких моделей в описании её может не быть).
        let blank = try makeInputBuffer { base, stride in
            memset(base, Int32(Letterbox.padValue), stride * height)
        }
        let warmup = try predict(blank)
        outputShape = warmup.shape.map(\.intValue)
        outputCapacity = warmup.count
    }

    func run(
        frame: CameraFrame,
        letterbox: Letterbox,
        handleOutput: (UnsafeBufferPointer<Float>) -> Void
    ) throws {
        let input: CVPixelBuffer
        if letterbox.isIdentity && frame.pixelLayout == .bgra
            && frame.width == inputWidth && frame.height == inputHeight {
            // Кадр уже нужного размера (портрет 480×640 при входе 480×640): без копирования.
            input = frame.pixelBuffer
        } else {
            input = try makeInputBuffer { base, stride in
                letterbox.fillBGRA(from: frame.base, pixelLayout: frame.pixelLayout,
                                   into: base.assumingMemoryBound(to: UInt8.self), dstRowStride: stride)
            }
        }
        let array = try predict(input)
        withFloats(array, handleOutput)
    }

    private func predict(_ pixelBuffer: CVPixelBuffer) throws -> MLMultiArray {
        let features = try MLDictionaryFeatureProvider(dictionary: [inputName: MLFeatureValue(pixelBuffer: pixelBuffer)])
        let result = try model.prediction(from: features)
        guard let array = result.featureValue(for: outputName)?.multiArrayValue else {
            throw DetectorError.unsupportedModel("output '\(outputName)' is not a multi-array")
        }
        return array
    }

    private func makeInputBuffer(_ fill: (UnsafeMutableRawPointer, Int) -> Void) throws -> CVPixelBuffer {
        var created: CVPixelBuffer?
        guard CVPixelBufferPoolCreatePixelBuffer(nil, pool, &created) == kCVReturnSuccess, let buffer = created else {
            throw DetectorError.unsupportedModel("pixel buffer pool exhausted")
        }
        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        guard let base = CVPixelBufferGetBaseAddress(buffer) else {
            throw DetectorError.unsupportedModel("cannot lock pixel buffer")
        }
        fill(base, CVPixelBufferGetBytesPerRow(buffer))
        return buffer
    }

    /// Отдаёт содержимое `MLMultiArray` как плотный `Float`-буфер в порядке C (row-major).
    /// Плотный float32 передаётся без копирования; иначе (float16/double, шаги с выравниванием)
    /// — через переиспользуемый буфер.
    private func withFloats(_ array: MLMultiArray, _ body: (UnsafeBufferPointer<Float>) -> Void) {
        let shape = array.shape.map(\.intValue)
        let strides = array.strides.map(\.intValue)
        let count = array.count

        var dense = [Int](repeating: 1, count: shape.count)
        if shape.count > 1 {
            for d in stride(from: shape.count - 2, through: 0, by: -1) { dense[d] = dense[d + 1] * shape[d + 1] }
        }

        if array.dataType == .float32 && strides == dense {
            array.withUnsafeBufferPointer(ofType: Float.self) { buffer in
                body(UnsafeBufferPointer(rebasing: buffer.prefix(count)))
            }
            return
        }

        if scratch.count != count { scratch = [Float](repeating: 0, count: count) }
        let dataType = array.dataType
        array.withUnsafeBytes { raw in
            scratch.withUnsafeMutableBufferPointer { dst in
                let rank = shape.count
                var index = [Int](repeating: 0, count: rank)
                var offset = 0
                for i in 0..<count {
                    dst[i] = Self.element(raw, offset, dataType)
                    // "Одометр" по измерениям: без деления/остатка на каждый элемент.
                    var d = rank - 1
                    while d >= 0 {
                        index[d] += 1
                        offset += strides[d]
                        if index[d] < shape[d] { break }
                        offset -= strides[d] * shape[d]
                        index[d] = 0
                        d -= 1
                    }
                }
            }
        }
        scratch.withUnsafeBufferPointer(body)
    }

    @inline(__always)
    private static func element(_ raw: UnsafeRawBufferPointer, _ offset: Int, _ type: MLMultiArrayDataType) -> Float {
        switch type {
        case .float32:
            return raw.load(fromByteOffset: offset * 4, as: Float.self)
        case .double:
            return Float(raw.load(fromByteOffset: offset * 8, as: Double.self))
        case .int32:
            return Float(raw.load(fromByteOffset: offset * 4, as: Int32.self))
        case .float16:
            #if arch(arm64)
            return Float(raw.load(fromByteOffset: offset * 2, as: Float16.self))
            #else
            return 0
            #endif
        @unknown default:
            return 0
        }
    }
}
