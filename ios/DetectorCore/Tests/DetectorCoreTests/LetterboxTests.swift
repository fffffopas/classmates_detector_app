import XCTest
@testable import DetectorCore

final class LetterboxTests: XCTestCase {
    /// Кадр `w×h`, где в каждом пикселе R = x, G = y, B = 7 (раскладка RGBA или BGRA).
    private func frame(w: Int, h: Int, stride: Int, layout: PixelLayout) -> [UInt8] {
        var buf = [UInt8](repeating: 0, count: stride * h)
        let (ro, go, bo) = layout.channelOffsets
        for y in 0..<h {
            for x in 0..<w {
                let o = y * stride + x * 4
                buf[o + ro] = UInt8(x); buf[o + go] = UInt8(y); buf[o + bo] = 7; buf[o + 3] = 255
            }
        }
        return buf
    }

    private func tensor(_ lb: Letterbox, _ src: [UInt8], _ pixel: PixelLayout, _ layout: TensorLayout) -> [Float] {
        var dst = [Float](repeating: -1, count: 3 * lb.inputWidth * lb.inputHeight)
        src.withUnsafeBufferPointer { s in
            dst.withUnsafeMutableBufferPointer { d in
                lb.fillTensor(from: s.baseAddress!, pixelLayout: pixel, into: d.baseAddress!, layout: layout)
            }
        }
        return dst
    }

    func testIdentityCopiesPixelsInNCHW() {
        let lb = Letterbox(inputWidth: 4, inputHeight: 3)
        let stride = 4 * 4 + 8  // шаг строки с выравниванием
        let src = frame(w: 4, h: 3, stride: stride, layout: .bgra)
        lb.configure(frameWidth: 4, frameHeight: 3, rowStride: stride, rotation: 0)
        XCTAssertTrue(lb.isIdentity)
        let t = tensor(lb, src, .bgra, .nchw)
        let n = 12
        for y in 0..<3 {
            for x in 0..<4 {
                let i = y * 4 + x
                XCTAssertEqual(t[i], Float(x) / 255, accuracy: 1e-6)          // R
                XCTAssertEqual(t[n + i], Float(y) / 255, accuracy: 1e-6)      // G
                XCTAssertEqual(t[2 * n + i], 7 / 255, accuracy: 1e-6)          // B
            }
        }
    }

    func testNHWCMatchesNCHW() {
        let lb = Letterbox(inputWidth: 4, inputHeight: 3)
        let src = frame(w: 4, h: 3, stride: 16, layout: .rgba)
        lb.configure(frameWidth: 4, frameHeight: 3, rowStride: 16, rotation: 0)
        let chw = tensor(lb, src, .rgba, .nchw)
        let hwc = tensor(lb, src, .rgba, .nhwc)
        let n = 12
        for i in 0..<n {
            for c in 0..<3 { XCTAssertEqual(hwc[3 * i + c], chw[c * n + i]) }
        }
    }

    func testPaddingAndInverseMapping() {
        // Кадр 4×2 в вход 4×4: scale = 1, сверху и снизу по одной строке поля.
        let lb = Letterbox(inputWidth: 4, inputHeight: 4)
        let src = frame(w: 4, h: 2, stride: 16, layout: .rgba)
        lb.configure(frameWidth: 4, frameHeight: 2, rowStride: 16, rotation: 0)
        XCTAssertFalse(lb.isIdentity)
        XCTAssertEqual(lb.scale, 1)
        XCTAssertEqual(lb.padY, 1)
        let t = tensor(lb, src, .rgba, .nchw)
        let pad = Float(Letterbox.padValue) / 255
        for x in 0..<4 {
            XCTAssertEqual(t[x], pad, accuracy: 1e-6)                 // строка 0 — поле
            XCTAssertEqual(t[3 * 4 + x], pad, accuracy: 1e-6)         // строка 3 — поле
            XCTAssertEqual(t[1 * 4 + x], Float(x) / 255, accuracy: 1e-6)
        }
        let box = lb.toUpright(x1: 1, y1: 1, x2: 3, y2: 3)
        XCTAssertEqual(box, BoundingBox(left: 1, top: 0, right: 3, bottom: 2))
        // Координаты за пределами кадра обрезаются.
        XCTAssertEqual(lb.toUpright(x1: -5, y1: -5, x2: 50, y2: 50), BoundingBox(left: 0, top: 0, right: 4, bottom: 2))
    }

    func testRotation90() {
        // Исходный кадр 3×2 (landscape), поворот на 90° по часовой → прямой кадр 2×3.
        let lb = Letterbox(inputWidth: 2, inputHeight: 3)
        let src = frame(w: 3, h: 2, stride: 12, layout: .rgba)
        lb.configure(frameWidth: 3, frameHeight: 2, rowStride: 12, rotation: 90)
        XCTAssertEqual(lb.uprightWidth, 2)
        XCTAssertEqual(lb.uprightHeight, 3)
        let t = tensor(lb, src, .rgba, .nchw)
        let n = 6
        // При повороте по часовой: прямой (ux, uy) ← исходный (sx = uy, sy = h - 1 - ux).
        for uy in 0..<3 {
            for ux in 0..<2 {
                let i = uy * 2 + ux
                XCTAssertEqual(t[i], Float(uy) / 255, accuracy: 1e-6)           // R = sx
                XCTAssertEqual(t[n + i], Float(1 - ux) / 255, accuracy: 1e-6)   // G = sy
            }
        }
    }

    func testDownscaleUsesFloorNearestNeighbour() {
        // 8×8 → 4×4: каждый выходной пиксель берёт исходный с координатой floor((o + 0.5) * 2) = 2o + 1.
        let lb = Letterbox(inputWidth: 4, inputHeight: 4)
        let src = frame(w: 8, h: 8, stride: 32, layout: .rgba)
        lb.configure(frameWidth: 8, frameHeight: 8, rowStride: 32, rotation: 0)
        XCTAssertEqual(lb.scale, 0.5)
        let t = tensor(lb, src, .rgba, .nchw)
        for ox in 0..<4 { XCTAssertEqual(t[ox], Float(2 * ox + 1) / 255, accuracy: 1e-6) }
        XCTAssertEqual(lb.toUpright(x1: 0, y1: 0, x2: 4, y2: 4), BoundingBox(left: 0, top: 0, right: 8, bottom: 8))
    }

    func testFillBGRAWritesOpaquePaddedImage() {
        let lb = Letterbox(inputWidth: 2, inputHeight: 2)
        let src = frame(w: 2, h: 1, stride: 8, layout: .rgba)
        lb.configure(frameWidth: 2, frameHeight: 1, rowStride: 8, rotation: 0)
        // 2×1 в 2×2: scale 1, padY 0.5 → строка 0 — кадр, строка 1 — поле.
        // Проверяем инварианты: каждый пиксель либо поле (114), либо исходный пиксель, альфа = 255.
        var dst = [UInt8](repeating: 0, count: 2 * 12)
        src.withUnsafeBufferPointer { s in
            dst.withUnsafeMutableBufferPointer { d in
                lb.fillBGRA(from: s.baseAddress!, pixelLayout: .rgba, into: d.baseAddress!, dstRowStride: 12)
            }
        }
        for y in 0..<2 {
            for x in 0..<2 {
                let o = y * 12 + x * 4
                XCTAssertEqual(dst[o + 3], 255)
                let isPad = dst[o] == Letterbox.padValue && dst[o + 1] == Letterbox.padValue && dst[o + 2] == Letterbox.padValue
                let isPixel = dst[o] == 7 && dst[o + 2] == UInt8(x)  // B = 7, R = x
                XCTAssertTrue(isPad || isPixel, "pixel (\(x), \(y)) = \(dst[o..<o + 4])")
            }
        }
    }

    func testDetectInputLayout() {
        XCTAssertEqual(TensorLayout.detect(inputShape: [1, 3, 640, 480])?.layout, .nchw)
        XCTAssertEqual(TensorLayout.detect(inputShape: [1, 3, 640, 480])?.width, 480)
        XCTAssertEqual(TensorLayout.detect(inputShape: [1, 640, 480, 3])?.layout, .nhwc)
        XCTAssertEqual(TensorLayout.detect(inputShape: [1, 640, 480, 3])?.height, 640)
        XCTAssertNil(TensorLayout.detect(inputShape: [1, 640, 480]))
        XCTAssertNil(TensorLayout.detect(inputShape: [2, 3, 640, 480]))
    }
}
