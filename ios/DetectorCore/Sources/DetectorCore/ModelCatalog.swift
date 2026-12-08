/// Размер модели YOLO26.
public enum ModelSize: String, CaseIterable, Codable, Sendable {
    case n, s, m, l, x
}

/// Выбранная модель. Имена файлов совпадают с Android: `yolo26<size>[q].<ext>`.
public struct ModelSpec: Equatable, Hashable, Codable, Sendable {
    public var size: ModelSize
    public var quantized: Bool

    public init(size: ModelSize, quantized: Bool) {
        self.size = size
        self.quantized = quantized
    }

    /// Имя файла без расширения: `yolo26n`, `yolo26mq`, …
    public var fileStem: String { "yolo26\(size.rawValue)\(quantized ? "q" : "")" }

    /// Разбирает `yolo26n`, `yolo26nq`, `yolo26nq.tflite`.
    public init?(fileName: String) {
        var stem = fileName
        for ext in [".tflite", ".mlpackage", ".mlmodelc"] where stem.hasSuffix(ext) {
            stem.removeLast(ext.count)
        }
        guard stem.hasPrefix("yolo26") else { return nil }
        stem.removeFirst("yolo26".count)
        let quantized = stem.hasSuffix("q")
        if quantized { stem.removeLast() }
        guard let size = ModelSize(rawValue: stem) else { return nil }
        self.init(size: size, quantized: quantized)
    }
}

/// Пресеты меню "Parameters" (как в Android `MainActivity.modelFiles` / `quantizeFlag`).
public enum AccuracyPreset: Int, CaseIterable, Sendable {
    case low, mid, high, extra, max

    public var title: String {
        switch self {
        case .low: return "Low accuracy"
        case .mid: return "Mid accuracy"
        case .high: return "High accuracy"
        case .extra: return "Extra accuracy"
        case .max: return "Max accuracy"
        }
    }

    public var model: ModelSpec {
        switch self {
        case .low: return ModelSpec(size: .n, quantized: false)
        case .mid: return ModelSpec(size: .s, quantized: false)
        case .high: return ModelSpec(size: .m, quantized: true)
        case .extra: return ModelSpec(size: .l, quantized: true)
        case .max: return ModelSpec(size: .x, quantized: true)
        }
    }
}

/// Вычислительное устройство, на котором фактически работает модель.
public enum ComputeUnit: String, CaseIterable, Codable, Sendable {
    /// LiteRT, XNNPACK на CPU (`.tflite`).
    case cpu
    /// LiteRT, Metal GPU (`.tflite`).
    case gpu
    /// Core ML на Apple Neural Engine (`.mlpackage` → `.mlmodelc`).
    case npu

    public var title: String {
        switch self {
        case .cpu: return "CPU"
        case .gpu: return "GPU"
        case .npu: return "NPU"
        }
    }
}

/// Пожелание пользователя по ускорителю.
public enum AcceleratorPreference: String, CaseIterable, Codable, Sendable {
    case auto, cpu, gpu, npu

    public var title: String {
        switch self {
        case .auto: return "Auto"
        case .cpu: return "CPU"
        case .gpu: return "GPU (Metal)"
        case .npu: return "NPU (Neural Engine)"
        }
    }

    /// Порядок попыток с откатом вниз, как в Android: NPU → GPU → CPU.
    ///
    /// `auto` повторяет логику Android: NPU пробуется только для квантизованных моделей,
    /// иначе GPU → CPU.
    public func fallbackChain(for spec: ModelSpec) -> [ComputeUnit] {
        switch self {
        case .auto: return spec.quantized ? [.npu, .gpu, .cpu] : [.gpu, .cpu]
        case .npu: return [.npu, .gpu, .cpu]
        case .gpu: return [.gpu, .cpu]
        case .cpu: return [.cpu]
        }
    }
}
