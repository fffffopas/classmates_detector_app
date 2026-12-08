import XCTest
@testable import DetectorCore

final class PostProcessTests: XCTestCase {
    /// Строит channelsFirst-выход `[4 + C, N]` из списка якорей `(cx, cy, w, h, scores)`.
    private func channelsFirst(_ anchors: [(Float, Float, Float, Float, [Float])], classes: Int) -> [Float] {
        let n = anchors.count
        var out = [Float](repeating: 0, count: (4 + classes) * n)
        for (i, a) in anchors.enumerated() {
            out[i] = a.0; out[n + i] = a.1; out[2 * n + i] = a.2; out[3 * n + i] = a.3
            for c in 0..<classes { out[(4 + c) * n + i] = a.4[c] }
        }
        return out
    }

    private func channelsLast(_ anchors: [(Float, Float, Float, Float, [Float])], classes: Int) -> [Float] {
        anchors.flatMap { [$0.0, $0.1, $0.2, $0.3] + $0.4 }
    }

    func testDecodeConvertsCenterToCornersAndAppliesThreshold() {
        let anchors: [(Float, Float, Float, Float, [Float])] = [
            (50, 60, 20, 40, [0.9, 0.1]),
            (10, 10, 4, 4, [0.2, 0.1]),   // ниже порога
        ]
        let pp = PostProcess(numAnchors: 2)
        for layoutCF in [true, false] {
            let out = layoutCF ? channelsFirst(anchors, classes: 2) : channelsLast(anchors, classes: 2)
            let cnt = out.withUnsafeBufferPointer {
                pp.decode($0, anchors: 2, numClasses: 2, channelsFirst: layoutCF,
                          threshold: 0.35, targetClass: nil, sx: 1, sy: 1)
            }
            XCTAssertEqual(cnt, 1)
            let kept = pp.nms(candidates: cnt, iouThreshold: 0.5)
            XCTAssertEqual(kept, 1)
            XCTAssertEqual(Array(pp.outBox[0..<4]), [40, 40, 60, 80])
            XCTAssertEqual(pp.outScore[0], 0.9, accuracy: 1e-6)
            XCTAssertEqual(pp.outCls[0], 0)
        }
    }

    func testTargetClassIgnoresOtherClasses() {
        let anchors: [(Float, Float, Float, Float, [Float])] = [(5, 5, 2, 2, [0.1, 0.95])]
        let out = channelsFirst(anchors, classes: 2)
        let pp = PostProcess(numAnchors: 1)
        let onlyPerson = out.withUnsafeBufferPointer {
            pp.decode($0, anchors: 1, numClasses: 2, channelsFirst: true, threshold: 0.35, targetClass: 0, sx: 1, sy: 1)
        }
        XCTAssertEqual(onlyPerson, 0)
        let all = out.withUnsafeBufferPointer {
            pp.decode($0, anchors: 1, numClasses: 2, channelsFirst: true, threshold: 0.35, targetClass: nil, sx: 1, sy: 1)
        }
        XCTAssertEqual(all, 1)
    }

    func testNmsSuppressesOverlapsOfSameClassOnly() {
        let anchors: [(Float, Float, Float, Float, [Float])] = [
            (50, 50, 20, 20, [0.80, 0.0]),
            (51, 50, 20, 20, [0.90, 0.0]),  // перекрывает первый, score выше
            (51, 50, 20, 20, [0.0, 0.85]),  // то же место, но другой класс
            (200, 200, 20, 20, [0.70, 0.0]),
        ]
        let out = channelsFirst(anchors, classes: 2)
        let pp = PostProcess(numAnchors: anchors.count)
        let cnt = out.withUnsafeBufferPointer {
            pp.decode($0, anchors: anchors.count, numClasses: 2, channelsFirst: true,
                      threshold: 0.35, targetClass: nil, sx: 1, sy: 1)
        }
        XCTAssertEqual(cnt, 4)
        let kept = pp.nms(candidates: cnt, iouThreshold: 0.5)
        XCTAssertEqual(kept, 3)
        XCTAssertEqual(Array(pp.outScore[0..<3]), [0.90, 0.85, 0.70])
        XCTAssertEqual(Array(pp.outCls[0..<3]), [0, 1, 0])
    }

    func testNmsRespectsMaxDetectionsAndMaxK() {
        // 10 непересекающихся рамок со score 0.40 … 0.85.
        let anchors: [(Float, Float, Float, Float, [Float])] = (0..<10).map {
            (Float($0) * 100 + 10, 10, 10, 10, [0.40 + Float($0) * 0.05])
        }
        let out = channelsFirst(anchors, classes: 1)

        let limited = PostProcess(numAnchors: 10, maxK: 150, maxDetections: 3)
        var cnt = out.withUnsafeBufferPointer {
            limited.decode($0, anchors: 10, numClasses: 1, channelsFirst: true, threshold: 0.35, targetClass: nil, sx: 1, sy: 1)
        }
        XCTAssertEqual(limited.nms(candidates: cnt, iouThreshold: 0.5), 3)
        XCTAssertEqual(limited.outScore[0], 0.85, accuracy: 1e-5)

        let topK = PostProcess(numAnchors: 10, maxK: 4, maxDetections: 100)
        cnt = out.withUnsafeBufferPointer {
            topK.decode($0, anchors: 10, numClasses: 1, channelsFirst: true, threshold: 0.35, targetClass: nil, sx: 1, sy: 1)
        }
        XCTAssertEqual(topK.nms(candidates: cnt, iouThreshold: 0.5), 4)
        XCTAssertEqual(topK.outScore[3], 0.70, accuracy: 1e-5)
    }

    func testDecodeScalesNormalizedCoordinates() {
        let anchors: [(Float, Float, Float, Float, [Float])] = [(0.5, 0.5, 0.25, 0.5, [0.9])]
        let out = channelsFirst(anchors, classes: 1)
        let pp = PostProcess(numAnchors: 1)
        let cnt = out.withUnsafeBufferPointer {
            pp.decode($0, anchors: 1, numClasses: 1, channelsFirst: true, threshold: 0.35, targetClass: nil, sx: 480, sy: 640)
        }
        XCTAssertEqual(pp.nms(candidates: cnt, iouThreshold: 0.5), 1)
        XCTAssertEqual(Array(pp.outBox[0..<4]), [180, 160, 300, 480])
    }

    func testNmsWithNoCandidates() {
        XCTAssertEqual(PostProcess(numAnchors: 5).nms(candidates: 0, iouThreshold: 0.5), 0)
    }
}
