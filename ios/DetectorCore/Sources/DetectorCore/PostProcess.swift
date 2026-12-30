/// Декодирование "сырого" выхода YOLO и class-aware greedy NMS.
///
/// Порт `PostProcess` из Android-версии. Все буферы выделяются один раз
/// в конструкторе, покадровая работа не аллоцирует память.
public final class PostProcess {
    public let maxCandidates: Int
    /// NMS рассматривает только `maxK` кандидатов с наибольшим score.
    public let maxK: Int
    public let maxDetections: Int

    private var candBox: [Float]
    private var candScore: [Float]
    private var candCls: [Int32]
    private var keys: [UInt64]

    public private(set) var outBox: [Float]
    public private(set) var outScore: [Float]
    public private(set) var outCls: [Int32]

    public init(numAnchors: Int, maxK: Int = 150, maxDetections: Int = 100) {
        precondition(numAnchors > 0 && maxK > 0 && maxDetections > 0)
        maxCandidates = numAnchors
        self.maxK = maxK
        self.maxDetections = maxDetections
        candBox = [Float](repeating: 0, count: numAnchors * 4)
        candScore = [Float](repeating: 0, count: numAnchors)
        candCls = [Int32](repeating: 0, count: numAnchors)
        keys = [UInt64](repeating: 0, count: numAnchors)
        outBox = [Float](repeating: 0, count: maxDetections * 4)
        outScore = [Float](repeating: 0, count: maxDetections)
        outCls = [Int32](repeating: 0, count: maxDetections)
    }

    /// Сырой выход YOLO `(cx, cy, w, h, score_0 … score_{C-1})` → кандидаты в формате xyxy выше порога.
    ///
    /// - Parameters:
    ///   - out: выход модели; `channelsFirst` = `[4 + C, N]`, иначе `[N, 4 + C]`.
    ///   - n: число якорей `N` (не больше `numAnchors` из конструктора).
    ///   - targetClass: учитывать только этот класс; `nil` — все классы.
    ///   - sx, sy: множители координат (для нормализованных к [0, 1] выходов — размер входа).
    /// - Returns: число кандидатов.
    public func decode(
        _ out: UnsafeBufferPointer<Float>,
        anchors n: Int,
        numClasses: Int,
        channelsFirst: Bool,
        threshold: Float,
        targetClass: Int?,
        sx: Float,
        sy: Float
    ) -> Int {
        precondition(n <= maxCandidates, "More anchors than PostProcess was sized for")
        let stride = 4 + numClasses
        precondition(out.count >= stride * n, "Output buffer is smaller than [4 + C, N]")
        let c0 = targetClass ?? 0
        let c1 = targetClass ?? (numClasses - 1)
        precondition(c0 >= 0 && c1 < numClasses, "targetClass is out of range")

        var cnt = 0
        candBox.withUnsafeMutableBufferPointer { box in
            candScore.withUnsafeMutableBufferPointer { score in
                candCls.withUnsafeMutableBufferPointer { cls in
                    for i in 0..<n {
                        var best: Float = 0
                        var bestC = -1
                        for c in c0...c1 {
                            let s = channelsFirst ? out[(4 + c) * n + i] : out[i * stride + 4 + c]
                            if s > best { best = s; bestC = c }
                        }
                        if bestC < 0 || best < threshold { continue }

                        let cx, cy, w, h: Float
                        if channelsFirst {
                            cx = out[i]; cy = out[n + i]; w = out[2 * n + i]; h = out[3 * n + i]
                        } else {
                            let o = i * stride
                            cx = out[o]; cy = out[o + 1]; w = out[o + 2]; h = out[o + 3]
                        }

                        let b = cnt * 4
                        box[b] = (cx - w / 2) * sx
                        box[b + 1] = (cy - h / 2) * sy
                        box[b + 2] = (cx + w / 2) * sx
                        box[b + 3] = (cy + h / 2) * sy
                        score[cnt] = best
                        cls[cnt] = Int32(bestC)
                        cnt += 1
                    }
                }
            }
        }
        return cnt
    }

    /// Class-aware greedy NMS над первыми `candidates` кандидатами из `decode`.
    /// Результат лежит в `outBox` / `outScore` / `outCls`, отсортирован по убыванию score.
    /// - Returns: число оставленных детекций.
    public func nms(candidates cand: Int, iouThreshold: Float) -> Int {
        precondition(cand <= maxCandidates)
        guard cand > 0 else { return 0 }

        // score >= 0, поэтому порядок битовых представлений Float совпадает с порядком значений:
        // упаковываем (score, index) в один UInt64 и сортируем без замыканий и аллокаций.
        keys.withUnsafeMutableBufferPointer { k in
            for i in 0..<cand {
                k[i] = (UInt64(candScore[i].bitPattern) << 32) | UInt64(UInt32(i))
            }
            k[0..<cand].sort()
        }

        let lowest = max(0, cand - maxK)
        var kept = 0
        candBox.withUnsafeBufferPointer { cb in
            outBox.withUnsafeMutableBufferPointer { ob in
                outScore.withUnsafeMutableBufferPointer { os in
                    outCls.withUnsafeMutableBufferPointer { oc in
                        var s = cand - 1
                        while s >= lowest && kept < maxDetections {
                            defer { s -= 1 }
                            let i = Int(keys[s] & 0xFFFF_FFFF)
                            let b = i * 4
                            let x1 = cb[b], y1 = cb[b + 1], x2 = cb[b + 2], y2 = cb[b + 3]
                            let area = (x2 - x1) * (y2 - y1)
                            let cls = candCls[i]

                            var suppressed = false
                            for j in 0..<kept where oc[j] == cls {
                                let o = j * 4
                                let iw = min(x2, ob[o + 2]) - max(x1, ob[o])
                                let ih = min(y2, ob[o + 3]) - max(y1, ob[o + 1])
                                if iw <= 0 || ih <= 0 { continue }
                                let inter = iw * ih
                                let areaJ = (ob[o + 2] - ob[o]) * (ob[o + 3] - ob[o + 1])
                                let union = area + areaJ - inter
                                if union > 0 && inter / union > iouThreshold {
                                    suppressed = true
                                    break
                                }
                            }
                            if suppressed { continue }

                            let o = kept * 4
                            ob[o] = x1; ob[o + 1] = y1; ob[o + 2] = x2; ob[o + 3] = y2
                            os[kept] = candScore[i]
                            oc[kept] = cls
                            kept += 1
                        }
                    }
                }
            }
        }
        return kept
    }
}
