/// Порядок байтов в 4-канальном пикселе исходного кадра.
public enum PixelLayout: Sendable {
    /// Android CameraX `RGBA_8888`.
    case rgba
    /// iOS `kCVPixelFormatType_32BGRA`.
    case bgra

    /// Смещения каналов R, G, B внутри 4-байтного пикселя.
    var channelOffsets: (r: Int, g: Int, b: Int) {
        switch self {
        case .rgba: return (0, 1, 2)
        case .bgra: return (2, 1, 0)
        }
    }
}

/// Раскладка входного тензора модели.
public enum TensorLayout: Sendable, Equatable {
    /// `[1, 3, H, W]` — экспорт ultralytics `format="litert"` (litert-torch сохраняет раскладку PyTorch).
    case nchw
    /// `[1, H, W, 3]` — классический TFLite-экспорт через TensorFlow.
    case nhwc

    /// Определяет раскладку и размер входа по форме тензора.
    /// - Returns: `nil`, если форма не похожа на RGB-изображение с batch = 1.
    public static func detect(inputShape: [Int]) -> (layout: TensorLayout, width: Int, height: Int)? {
        guard inputShape.count == 4, inputShape[0] == 1 else { return nil }
        if inputShape[1] == 3 { return (.nchw, inputShape[3], inputShape[2]) }
        if inputShape[3] == 3 { return (.nhwc, inputShape[2], inputShape[1]) }
        return nil
    }
}

/// Letterbox-препроцессинг: поворот кадра, масштабирование с сохранением
/// пропорций (nearest neighbour) и дополнение серым (114) до размера входа модели.
///
/// Порт `YoloDetector.rebuildMap` из Android-версии: для каждого пикселя входа
/// модели заранее считается байтовое смещение исходного пикселя (или -1 для
/// полей). Таблица пересчитывается только при смене размера/шага/поворота кадра,
/// а покадровая работа сводится к одному проходу с табличными чтениями.
///
/// Класс не потокобезопасен: используйте его из одной очереди.
public final class Letterbox {
    public static let padValue: UInt8 = 114

    public let inputWidth: Int
    public let inputHeight: Int

    /// Размер кадра после поворота (в нём возвращаются рамки детекций).
    public private(set) var uprightWidth = 0
    public private(set) var uprightHeight = 0
    public private(set) var scale: Float = 1
    public private(set) var padX: Float = 0
    public private(set) var padY: Float = 0
    /// Кадр уже совпадает со входом модели: без поворота, масштаба и полей.
    public private(set) var isIdentity = false

    private var srcMap: [Int32]
    private var mapKey: (w: Int, h: Int, stride: Int, rotation: Int)?

    private static let lut: [Float] = (0..<256).map { Float($0) / 255 }

    public init(inputWidth: Int, inputHeight: Int) {
        precondition(inputWidth > 0 && inputHeight > 0, "Input size must be positive")
        self.inputWidth = inputWidth
        self.inputHeight = inputHeight
        self.srcMap = [Int32](repeating: -1, count: inputWidth * inputHeight)
    }

    /// Готовит таблицу под геометрию кадра. Дешёвый no-op, если геометрия не менялась.
    /// - Parameters:
    ///   - rowStride: байт на строку исходного буфера (может быть больше `width * 4`).
    ///   - rotation: на сколько градусов по часовой стрелке повернуть кадр, чтобы он стал прямым (0/90/180/270).
    public func configure(frameWidth w: Int, frameHeight h: Int, rowStride: Int, rotation: Int) {
        precondition(w > 0 && h > 0 && rowStride >= w * 4, "Invalid frame geometry")
        precondition([0, 90, 180, 270].contains(rotation), "Rotation must be a multiple of 90")
        if let k = mapKey, k.w == w, k.h == h, k.stride == rowStride, k.rotation == rotation { return }

        let swap = rotation % 180 != 0
        let uw = swap ? h : w
        let uh = swap ? w : h
        let s = min(Float(inputWidth) / Float(uw), Float(inputHeight) / Float(uh))
        let px = (Float(inputWidth) - Float(uw) * s) / 2
        let py = (Float(inputHeight) - Float(uh) * s) / 2

        srcMap.withUnsafeMutableBufferPointer { map in
            for oy in 0..<inputHeight {
                let uy = Int(((Float(oy) + 0.5 - py) / s).rounded(.down))
                for ox in 0..<inputWidth {
                    let idx = oy * inputWidth + ox
                    let ux = Int(((Float(ox) + 0.5 - px) / s).rounded(.down))
                    guard ux >= 0, ux < uw, uy >= 0, uy < uh else {
                        map[idx] = -1
                        continue
                    }
                    let sx: Int
                    let sy: Int
                    switch rotation {
                    case 90: sx = uy; sy = h - 1 - ux
                    case 180: sx = w - 1 - ux; sy = h - 1 - uy
                    case 270: sx = w - 1 - uy; sy = ux
                    default: sx = ux; sy = uy
                    }
                    map[idx] = Int32(sy * rowStride + sx * 4)
                }
            }
        }

        uprightWidth = uw
        uprightHeight = uh
        scale = s
        padX = px
        padY = py
        isIdentity = rotation == 0 && uw == inputWidth && uh == inputHeight
        mapKey = (w, h, rowStride, rotation)
    }

    /// Заполняет float-тензор `[0, 1]` (RGB) из кадра. `dst` должен вмещать `3 * inputWidth * inputHeight` значений.
    public func fillTensor(
        from src: UnsafePointer<UInt8>,
        pixelLayout: PixelLayout,
        into dst: UnsafeMutablePointer<Float>,
        layout: TensorLayout
    ) {
        precondition(mapKey != nil, "configure(...) must be called first")
        let n = inputWidth * inputHeight
        let (ro, go, bo) = pixelLayout.channelOffsets
        srcMap.withUnsafeBufferPointer { map in
            Letterbox.lut.withUnsafeBufferPointer { lut in
                let pad = lut[Int(Letterbox.padValue)]
                switch layout {
                case .nchw:
                    for i in 0..<n {
                        let o = Int(map[i])
                        if o < 0 {
                            dst[i] = pad; dst[n + i] = pad; dst[2 * n + i] = pad
                        } else {
                            dst[i] = lut[Int(src[o + ro])]
                            dst[n + i] = lut[Int(src[o + go])]
                            dst[2 * n + i] = lut[Int(src[o + bo])]
                        }
                    }
                case .nhwc:
                    for i in 0..<n {
                        let o = Int(map[i])
                        let d = 3 * i
                        if o < 0 {
                            dst[d] = pad; dst[d + 1] = pad; dst[d + 2] = pad
                        } else {
                            dst[d] = lut[Int(src[o + ro])]
                            dst[d + 1] = lut[Int(src[o + go])]
                            dst[d + 2] = lut[Int(src[o + bo])]
                        }
                    }
                }
            }
        }
    }

    /// Заполняет BGRA-изображение размера входа модели (для Core ML, где вход — картинка).
    public func fillBGRA(
        from src: UnsafePointer<UInt8>,
        pixelLayout: PixelLayout,
        into dst: UnsafeMutablePointer<UInt8>,
        dstRowStride: Int
    ) {
        precondition(mapKey != nil, "configure(...) must be called first")
        precondition(dstRowStride >= inputWidth * 4, "Destination row stride is too small")
        let (ro, go, bo) = pixelLayout.channelOffsets
        let pad = Letterbox.padValue
        srcMap.withUnsafeBufferPointer { map in
            for oy in 0..<inputHeight {
                let row = dst + oy * dstRowStride
                let base = oy * inputWidth
                for ox in 0..<inputWidth {
                    let o = Int(map[base + ox])
                    let d = row + ox * 4
                    if o < 0 {
                        d[0] = pad; d[1] = pad; d[2] = pad
                    } else {
                        d[0] = src[o + bo]; d[1] = src[o + go]; d[2] = src[o + ro]
                    }
                    d[3] = 255
                }
            }
        }
    }

    /// Переводит рамку из координат входа модели в координаты прямого кадра (с обрезкой по краям).
    public func toUpright(x1: Float, y1: Float, x2: Float, y2: Float) -> BoundingBox {
        let w = Float(uprightWidth)
        let h = Float(uprightHeight)
        return BoundingBox(
            left: ((x1 - padX) / scale).clamped(0, w),
            top: ((y1 - padY) / scale).clamped(0, h),
            right: ((x2 - padX) / scale).clamped(0, w),
            bottom: ((y2 - padY) / scale).clamped(0, h)
        )
    }
}

extension Float {
    @inline(__always)
    func clamped(_ lo: Float, _ hi: Float) -> Float { Swift.min(Swift.max(self, lo), hi) }
}
