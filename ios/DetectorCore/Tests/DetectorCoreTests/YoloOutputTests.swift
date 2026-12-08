import XCTest
@testable import DetectorCore

final class YoloOutputTests: XCTestCase {
    func testFormatFromShape() throws {
        XCTAssertEqual(try YoloOutputFormat(shape: [1, 300, 6]), .endToEnd(rows: 300))
        XCTAssertEqual(try YoloOutputFormat(shape: [1, 1000, 6]), .endToEnd(rows: 1000))  // ultralytics 8.4: max_det = 1000
        XCTAssertEqual(try YoloOutputFormat(shape: [1, 84, 6300]), .raw(anchors: 6300, classes: 80, channelsFirst: true))
        XCTAssertEqual(try YoloOutputFormat(shape: [1, 6300, 84]), .raw(anchors: 6300, classes: 80, channelsFirst: false))
        XCTAssertEqual(try YoloOutputFormat(shape: [300, 6]), .endToEnd(rows: 300))
        XCTAssertThrowsError(try YoloOutputFormat(shape: [1, 4, 4]))
        XCTAssertThrowsError(try YoloOutputFormat(shape: [1, 2, 3, 4]))
        XCTAssertThrowsError(try YoloOutputFormat(shape: [1000]))
    }

    private func identityLetterbox(_ w: Int, _ h: Int) -> Letterbox {
        let lb = Letterbox(inputWidth: w, inputHeight: h)
        lb.configure(frameWidth: w, frameHeight: h, rowStride: w * 4, rotation: 0)
        return lb
    }

    func testEndToEndFiltersByScoreAndClass() {
        var config = DetectorConfig()
        config.targetClass = 0
        let decoder = YoloDecoder(format: .endToEnd(rows: 3), config: config, inputWidth: 480, inputHeight: 640)
        let out: [Float] = [
            10, 20, 110, 220, 0.9, 0,   // person
            10, 20, 110, 220, 0.9, 2,   // car — отбрасывается targetClass
            30, 40, 50, 60, 0.2, 0,     // ниже порога
        ]
        let dets = out.withUnsafeBufferPointer { decoder.decode($0, letterbox: identityLetterbox(480, 640)) }
        XCTAssertEqual(dets, [Detection(box: BoundingBox(left: 10, top: 20, right: 110, bottom: 220), score: 0.9, classId: 0)])
        XCTAssertEqual(dets.first?.label, "person")
    }

    func testRawDetectsNormalizedCoordinates() {
        let decoder = YoloDecoder(
            format: .raw(anchors: 2, classes: 1, channelsFirst: true),
            config: DetectorConfig(), inputWidth: 480, inputHeight: 640
        )
        // [5, 2]: cx, cy, w, h, score для двух якорей; координаты нормализованы.
        let out: [Float] = [
            0.5, 0.1,
            0.5, 0.1,
            0.25, 0.05,
            0.5, 0.05,
            0.9, 0.1,
        ]
        let dets = out.withUnsafeBufferPointer { decoder.decode($0, letterbox: identityLetterbox(480, 640)) }
        XCTAssertEqual(decoder.detectedCoordinateScale?.x, 480)
        XCTAssertEqual(dets.count, 1)
        XCTAssertEqual(dets[0].box, BoundingBox(left: 180, top: 160, right: 300, bottom: 480))
    }

    func testRawPixelCoordinatesAreKept() {
        let decoder = YoloDecoder(
            format: .raw(anchors: 1, classes: 1, channelsFirst: false),
            config: DetectorConfig(), inputWidth: 480, inputHeight: 640
        )
        let out: [Float] = [240, 320, 100, 200, 0.8]
        let dets = out.withUnsafeBufferPointer { decoder.decode($0, letterbox: identityLetterbox(480, 640)) }
        XCTAssertEqual(decoder.detectedCoordinateScale?.x, 1)
        XCTAssertEqual(dets.first?.box, BoundingBox(left: 190, top: 220, right: 290, bottom: 420))
    }

    func testModelSpecNamesMatchAndroid() {
        XCTAssertEqual(ModelSpec(size: .n, quantized: false).fileStem, "yolo26n")
        XCTAssertEqual(ModelSpec(size: .x, quantized: true).fileStem, "yolo26xq")
        XCTAssertEqual(ModelSpec(fileName: "yolo26mq.tflite"), ModelSpec(size: .m, quantized: true))
        XCTAssertEqual(ModelSpec(fileName: "yolo26s"), ModelSpec(size: .s, quantized: false))
        XCTAssertNil(ModelSpec(fileName: "yolo11n.tflite"))
        XCTAssertEqual(AccuracyPreset.allCases.map(\.model.fileStem), ["yolo26n", "yolo26s", "yolo26mq", "yolo26lq", "yolo26xq"])
    }

    func testFallbackChains() {
        let float = ModelSpec(size: .n, quantized: false)
        let quant = ModelSpec(size: .m, quantized: true)
        XCTAssertEqual(AcceleratorPreference.auto.fallbackChain(for: float), [.gpu, .cpu])
        XCTAssertEqual(AcceleratorPreference.auto.fallbackChain(for: quant), [.npu, .gpu, .cpu])
        XCTAssertEqual(AcceleratorPreference.npu.fallbackChain(for: float), [.npu, .gpu, .cpu])
        XCTAssertEqual(AcceleratorPreference.cpu.fallbackChain(for: quant), [.cpu])
    }
}
