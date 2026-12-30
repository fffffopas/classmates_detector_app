/// Форма выхода YOLO, определяемая по форме тензора, а не по флагу "quantized".
///
/// В Android-версии путь постобработки выбирался флагом `quantize`. Это работает
/// лишь потому, что ultralytics при INT8-экспорте в LiteRT отключает end2end-голову.
/// Определение по форме надёжнее и одинаково подходит для LiteRT и Core ML.
public enum YoloOutputFormat: Equatable, Sendable {
    /// NMS-free голова YOLO26: `[K, 6]` (K = max_det экспорта, сейчас 1000), строки `(x1, y1, x2, y2, score, class)` в пикселях входа.
    case endToEnd(rows: Int)
    /// Сырой выход `(cx, cy, w, h, scores…)`: `[4 + C, N]` (channelsFirst) или `[N, 4 + C]`.
    case raw(anchors: Int, classes: Int, channelsFirst: Bool)

    /// Максимальное число строк, при котором `[K, 6]` считается end2end-выходом.
    static let maxEndToEndRows = 4096

    public enum ShapeError: Error, Equatable, CustomStringConvertible {
        case unsupported([Int])
        public var description: String {
            switch self {
            case .unsupported(let shape): return "Unsupported YOLO output shape \(shape)"
            }
        }
    }

    public init(shape: [Int]) throws {
        // Отбрасываем ведущие единичные измерения (batch).
        var dims = shape
        while dims.count > 2, dims.first == 1 { dims.removeFirst() }
        guard dims.count == 2, dims[0] > 0, dims[1] > 0 else { throw ShapeError.unsupported(shape) }
        let (a, b) = (dims[0], dims[1])

        if b == 6 && a <= Self.maxEndToEndRows {
            self = .endToEnd(rows: a)
        } else if a < b && a > 4 {
            self = .raw(anchors: b, classes: a - 4, channelsFirst: true)
        } else if b < a && b > 4 {
            self = .raw(anchors: a, classes: b - 4, channelsFirst: false)
        } else {
            throw ShapeError.unsupported(shape)
        }
    }

    /// Ожидаемое число float-значений в выходе.
    public var elementCount: Int {
        switch self {
        case .endToEnd(let rows): return rows * 6
        case .raw(let anchors, let classes, _): return anchors * (4 + classes)
        }
    }
}

/// Параметры постобработки (значения по умолчанию совпадают с Android-версией).
public struct DetectorConfig: Equatable, Sendable {
    public var scoreThreshold: Float = 0.35
    public var iouThreshold: Float = 0.5
    /// 0 = person; `nil` = все классы.
    public var targetClass: Int? = 0
    public var maxK: Int = 150
    public var maxDetections: Int = 100

    public init() {}
}

/// Превращает выход модели в список детекций в координатах прямого кадра.
/// Не потокобезопасен (держит буферы `PostProcess`).
public final class YoloDecoder {
    public let format: YoloOutputFormat
    public let config: DetectorConfig
    private let inputWidth: Float
    private let inputHeight: Float
    private var post: PostProcess?
    private var coordScale: (x: Float, y: Float)?

    public init(format: YoloOutputFormat, config: DetectorConfig, inputWidth: Int, inputHeight: Int) {
        self.format = format
        self.config = config
        self.inputWidth = Float(inputWidth)
        self.inputHeight = Float(inputHeight)
        if case .raw(let anchors, _, _) = format {
            post = PostProcess(numAnchors: anchors, maxK: config.maxK, maxDetections: config.maxDetections)
        }
    }

    /// Масштаб координат сырого выхода: (1, 1) — пиксели, (W, H) — нормализованные. `nil` до первого кадра.
    public var detectedCoordinateScale: (x: Float, y: Float)? { coordScale }

    public func decode(_ out: UnsafeBufferPointer<Float>, letterbox: Letterbox) -> [Detection] {
        precondition(out.count >= format.elementCount, "Output buffer is smaller than the model output")
        switch format {
        case .endToEnd(let rows):
            return decodeEndToEnd(out, rows: rows, letterbox: letterbox)
        case .raw(let anchors, let classes, let channelsFirst):
            return decodeRaw(out, anchors: anchors, classes: classes, channelsFirst: channelsFirst, letterbox: letterbox)
        }
    }

    private func decodeEndToEnd(_ out: UnsafeBufferPointer<Float>, rows: Int, letterbox: Letterbox) -> [Detection] {
        var result: [Detection] = []
        for i in 0..<rows {
            let o = i * 6
            let score = out[o + 4]
            guard score >= config.scoreThreshold else { continue }
            let cls = Int(out[o + 5])
            if let target = config.targetClass, cls != target { continue }
            result.append(Detection(
                box: letterbox.toUpright(x1: out[o], y1: out[o + 1], x2: out[o + 2], y2: out[o + 3]),
                score: score,
                classId: cls
            ))
            if result.count >= config.maxDetections { break }
        }
        return result
    }

    private func decodeRaw(
        _ out: UnsafeBufferPointer<Float>,
        anchors: Int,
        classes: Int,
        channelsFirst: Bool,
        letterbox: Letterbox
    ) -> [Detection] {
        guard let pp = post else { return [] }

        // INT8-экспорт ultralytics нормализует координаты к [0, 1] (иначе квантование
        // "съедает" score). Определяем один раз по максимальной ширине рамки.
        if coordScale == nil {
            let stride = 4 + classes
            var maxW: Float = 0
            for i in 0..<anchors {
                let v = channelsFirst ? out[2 * anchors + i] : out[i * stride + 2]
                if v > maxW { maxW = v }
            }
            coordScale = maxW <= 2 ? (inputWidth, inputHeight) : (1, 1)
        }
        let scale = coordScale ?? (1, 1)

        let cand = pp.decode(
            out, anchors: anchors, numClasses: classes, channelsFirst: channelsFirst,
            threshold: config.scoreThreshold, targetClass: config.targetClass,
            sx: scale.x, sy: scale.y
        )
        let kept = pp.nms(candidates: cand, iouThreshold: config.iouThreshold)

        var result: [Detection] = []
        result.reserveCapacity(kept)
        for j in 0..<kept {
            let o = j * 4
            result.append(Detection(
                box: letterbox.toUpright(x1: pp.outBox[o], y1: pp.outBox[o + 1], x2: pp.outBox[o + 2], y2: pp.outBox[o + 3]),
                score: pp.outScore[j],
                classId: Int(pp.outCls[j])
            ))
        }
        return result
    }
}
