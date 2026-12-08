/// Прямоугольник в координатах "прямого" (уже повёрнутого) кадра, в пикселях.
public struct BoundingBox: Equatable, Sendable {
    public var left: Float
    public var top: Float
    public var right: Float
    public var bottom: Float

    public init(left: Float, top: Float, right: Float, bottom: Float) {
        self.left = left
        self.top = top
        self.right = right
        self.bottom = bottom
    }

    public var width: Float { right - left }
    public var height: Float { bottom - top }
}

/// Одна детекция: рамка, уверенность и индекс класса COCO.
public struct Detection: Equatable, Sendable {
    public var box: BoundingBox
    public var score: Float
    public var classId: Int

    public init(box: BoundingBox, score: Float, classId: Int) {
        self.box = box
        self.score = score
        self.classId = classId
    }

    public var label: String { CocoLabels.name(for: classId) }
}

public enum CocoLabels {
    public static let all: [String] = [
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
        "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
        "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
        "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
        "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
        "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
        "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
        "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
        "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
        "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
        "toothbrush",
    ]

    public static func name(for classId: Int) -> String {
        all.indices.contains(classId) ? all[classId] : "id\(classId)"
    }
}
