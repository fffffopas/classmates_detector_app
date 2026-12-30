import DetectorCore
import Foundation
import LiteRT

/// `.tflite` через LiteRT CompiledModel API — тот же API, что в Android-версии
/// (`CompiledModel.create(..., Options(Accelerator.GPU))`).
///
/// - CPU: XNNPACK.
/// - GPU: Metal (продукт `LiteRtMetalAccelerator` должен быть слинкован с приложением);
///   неподдержанные операции LiteRT сам откатывает на CPU.
/// - NPU: в LiteRT для iOS (v2.4.x) Neural Engine пока не поставляется — для NPU используется Core ML.
final class LiteRTBackend: InferenceBackend {
    let computeUnit: ComputeUnit
    let inputWidth: Int
    let inputHeight: Int
    let outputShape: [Int]
    let outputCapacity: Int
    private(set) var note: String?

    private let model: CompiledModel
    private let inputs: [TensorBuffer]
    private let outputs: [TensorBuffer]
    private let inputLayout: TensorLayout
    private let inputElementCount: Int

    private static var cpuThreads: Int {
        // Как и XNNPACK по умолчанию на мобильных: не больше 4 потоков, чтобы не задевать efficiency-ядра.
        max(1, min(4, ProcessInfo.processInfo.activeProcessorCount))
    }

    init(modelURL: URL, computeUnit: ComputeUnit) throws {
        self.computeUnit = computeUnit

        let options = try Options()
        switch computeUnit {
        case .gpu:
            try options.setHardwareAccelerators([.gpu, .cpu])
        case .cpu:
            try options.setHardwareAccelerators([.cpu])
            let cpu = try CpuOptions()
            try cpu.setKernelMode(.delegate)
            try cpu.setNumThreads(Self.cpuThreads)
            try options.addConcreteOptions(cpu)
        case .npu:
            throw DetectorError.unsupportedComputeUnit(.npu, "LiteRT for iOS has no Neural Engine support yet")
        }

        let environment = try Environment()
        let compiled = try CompiledModel(filePath: modelURL.path, environment: environment, options: options)

        let inType = try compiled.inputTensorType(inputIndex: 0)
        guard inType.elementType == .float32 else {
            throw DetectorError.unsupportedModel("input tensor is \(inType.elementType), expected float32")
        }
        guard let input = TensorLayout.detect(inputShape: inType.layout.dimensions) else {
            throw DetectorError.unsupportedModel("input shape \(inType.layout.dimensions) is not an RGB image")
        }
        inputLayout = input.layout
        inputWidth = input.width
        inputHeight = input.height
        inputElementCount = 3 * input.width * input.height

        let outType = try compiled.outputTensorType(outputIndex: 0)
        guard outType.elementType == .float32 else {
            throw DetectorError.unsupportedModel("output tensor is \(outType.elementType), expected float32")
        }
        outputShape = outType.layout.dimensions

        let inBuffers = try compiled.createInputBuffers()
        let outBuffers = try compiled.createOutputBuffers()
        guard let inBuffer = inBuffers.first,
              inBuffer.size >= 3 * input.width * input.height * MemoryLayout<Float>.stride,
              let outBuffer = outBuffers.first else {
            throw DetectorError.unsupportedModel("unexpected tensor buffer sizes")
        }
        outputCapacity = outBuffer.size / MemoryLayout<Float>.stride
        inputs = inBuffers
        outputs = outBuffers
        model = compiled

        if computeUnit == .gpu, let full = try? compiled.isFullyAccelerated(), !full {
            note = "partly on CPU"
        }
    }

    func run(
        frame: CameraFrame,
        letterbox: Letterbox,
        handleOutput: (UnsafeBufferPointer<Float>) -> Void
    ) throws {
        let input = inputs[0]
        let inPtr = try input.lock(mode: .write)
        letterbox.fillTensor(
            from: frame.base,
            pixelLayout: frame.pixelLayout,
            into: inPtr.bindMemory(to: Float.self, capacity: inputElementCount),
            layout: inputLayout
        )
        try input.unlock()

        try model.run(inputs: inputs, outputs: outputs)

        let output = outputs[0]
        let outPtr = try output.lock(mode: .read)
        defer { try? output.unlock() }
        handleOutput(UnsafeBufferPointer(
            start: outPtr.bindMemory(to: Float.self, capacity: outputCapacity),
            count: outputCapacity
        ))
    }
}
