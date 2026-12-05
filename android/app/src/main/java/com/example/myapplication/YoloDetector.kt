package com.example.myapplication

import com.google.ai.edge.litert.BuiltinNpuAcceleratorProvider
import com.google.ai.edge.litert.Environment
import com.google.ai.edge.litert.NpuCompatibilityChecker
import android.content.Context
import android.graphics.RectF
import android.util.Log
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.TensorBuffer
import kotlin.math.floor
import kotlin.math.min

data class Detection(val box: RectF, val score: Float, val classId: Int)

class PostProcess(
    numAnchors: Int,
    private val maxK: Int = 150,
    private val maxDet: Int = 100
) {
    private val candBox = FloatArray(numAnchors * 4)
    private val candScore = FloatArray(numAnchors)
    private val candCls = IntArray(numAnchors)
    private val keys = LongArray(numAnchors)

    val outBox = FloatArray(maxDet * 4)
    val outScore = FloatArray(maxDet)
    val outCls = IntArray(maxDet)

    /** Сырой выход YOLO -> кандидаты (xyxy) выше порога. Возвращает их число. */
    fun decode(
        out: FloatArray, n: Int, numClasses: Int, channelsFirst: Boolean,
        threshold: Float, targetClass: Int, sx: Float, sy: Float
    ): Int {
        val stride = 4 + numClasses
        var cnt = 0
        val c0 = if (targetClass >= 0) targetClass else 0
        val c1 = if (targetClass >= 0) targetClass else numClasses - 1

        for (i in 0 until n) {
            var best = 0f
            var bestC = -1
            for (c in c0..c1) {
                val s = if (channelsFirst) out[(4 + c) * n + i] else out[i * stride + 4 + c]
                if (s > best) { best = s; bestC = c }
            }
            if (bestC < 0 || best < threshold) continue

            val cx: Float; val cy: Float; val w: Float; val h: Float
            if (channelsFirst) {
                cx = out[i]; cy = out[n + i]; w = out[2 * n + i]; h = out[3 * n + i]
            } else {
                val o = i * stride
                cx = out[o]; cy = out[o + 1]; w = out[o + 2]; h = out[o + 3]
            }

            val b = cnt * 4
            candBox[b] = (cx - w / 2f) * sx
            candBox[b + 1] = (cy - h / 2f) * sy
            candBox[b + 2] = (cx + w / 2f) * sx
            candBox[b + 3] = (cy + h / 2f) * sy
            candScore[cnt] = best
            candCls[cnt] = bestC
            cnt++
        }
        return cnt
    }

    /** Class-aware greedy NMS. */
    fun nms(cand: Int, iouThr: Float): Int {
        for (i in 0 until cand) {
            keys[i] = (candScore[i].toRawBits().toLong() shl 32) or i.toLong()
        }
        java.util.Arrays.sort(keys, 0, cand)

        val lowest = maxOf(0, cand - maxK)
        var kept = 0
        for (s in cand - 1 downTo lowest) {
            if (kept >= maxDet) break
            val i = (keys[s] and 0xFFFFFFFFL).toInt()
            val b = i * 4
            val x1 = candBox[b]; val y1 = candBox[b + 1]
            val x2 = candBox[b + 2]; val y2 = candBox[b + 3]
            val area = (x2 - x1) * (y2 - y1)
            val cls = candCls[i]

            var suppressed = false
            for (j in 0 until kept) {
                if (outCls[j] != cls) continue
                val o = j * 4
                val iw = minOf(x2, outBox[o + 2]) - maxOf(x1, outBox[o])
                val ih = minOf(y2, outBox[o + 3]) - maxOf(y1, outBox[o + 1])
                if (iw <= 0f || ih <= 0f) continue
                val inter = iw * ih
                val areaJ = (outBox[o + 2] - outBox[o]) * (outBox[o + 3] - outBox[o + 1])
                val union = area + areaJ - inter
                if (union > 0f && inter / union > iouThr) { suppressed = true; break }
            }
            if (suppressed) continue

            val o = kept * 4
            outBox[o] = x1; outBox[o + 1] = y1; outBox[o + 2] = x2; outBox[o + 3] = y2
            outScore[kept] = candScore[i]
            outCls[kept] = cls
            kept++
        }
        return kept
    }
}

class YoloDetector(
    context: Context,
    modelName: String = "yolo26s.tflite",          // end2end, выход [300, 6]
   // без end2end, выход [84, N]
    private val inputW: Int = 480,
    private val inputH: Int = 640,
    private val threshold: Float = 0.35f,
    private val quantize: Boolean = false,
    private val iouThreshold: Float = 0.5f,
    private val numClasses: Int = 80,
    private val targetClass: Int = 0,              // 0 = person, -1 = все классы
    private val channelsFirst: Boolean = true      // [1, 84, N]; если [1, N, 84] -> false
) {
    private val model: CompiledModel
    private val inputs: List<TensorBuffer>
    private val outputs: List<TensorBuffer>

    private val n = inputW * inputH

    private val lut = FloatArray(256) { it / 255f }
    private val chw = FloatArray(3 * n)

    private val srcMap = IntArray(n)
    private var mapW = -1
    private var mapH = -1
    private var mapStride = -1
    private var mapRot = -1

    private var uw = 0
    private var uh = 0
    private var scale = 1f
    private var padX = 0f
    private var padY = 0f

    // только для quantize = true
    private var post: PostProcess? = null
    private var boxScaleX = 1f
    private var boxScaleY = 1f
    private var scaleChecked = false

    init {
        var m: CompiledModel? = null
        var accel = ""

        if (quantize) {
            try {
                if (NpuCompatibilityChecker.Qualcomm.isDeviceSupported()) {
                    val env = Environment.create(BuiltinNpuAcceleratorProvider(context))
                    m = CompiledModel.create(
                        context.assets, modelName, CompiledModel.Options(Accelerator.NPU), env
                    )
                    accel = "NPU"
                } else {
                    Log.w("Yolo", "Устройство не поддерживается для Qualcomm NPU")
                }
            } catch (e: Throwable) {
                Log.w("Yolo", "NPU не поднялся", e)
                m = null
            }
        }

        if (m == null) {
            for ((name, acc) in listOf("GPU" to Accelerator.GPU, "CPU" to Accelerator.CPU)) {
                try {
                    m = CompiledModel.create(context.assets, modelName, CompiledModel.Options(acc))
                    accel = name
                    break
                } catch (e: Exception) {
                    Log.w("Yolo", "$name не поднялся", e)
                }
            }
        }

        model = m ?: error("Не удалось создать модель ни на одном ускорителе")
        inputs = model.createInputBuffers()
        outputs = model.createOutputBuffers()
        Log.d("Yolo", "Model: $modelName, Accelerator: $accel, quantize=$quantize")
    }

    private fun rebuildMap(w: Int, h: Int, stride: Int, rotation: Int) {
        val swap = rotation % 180 != 0
        uw = if (swap) h else w
        uh = if (swap) w else h
        scale = min(inputW / uw.toFloat(), inputH / uh.toFloat())
        padX = (inputW - uw * scale) / 2f
        padY = (inputH - uh * scale) / 2f

        for (oy in 0 until inputH) {
            val uy = floor((oy + 0.5f - padY) / scale).toInt()
            for (ox in 0 until inputW) {
                val ux = floor((ox + 0.5f - padX) / scale).toInt()
                val idx = oy * inputW + ox
                if (ux !in 0 until uw || uy !in 0 until uh) {
                    srcMap[idx] = -1
                    continue
                }
                val sx: Int
                val sy: Int
                when (rotation) {
                    90 -> { sx = uy; sy = h - 1 - ux }
                    180 -> { sx = w - 1 - ux; sy = h - 1 - uy }
                    270 -> { sx = w - 1 - uy; sy = ux }
                    else -> { sx = ux; sy = uy }
                }
                srcMap[idx] = sy * stride + sx * 4
            }
        }
        mapW = w; mapH = h; mapStride = stride; mapRot = rotation
    }

    /** Координаты из пространства входа модели -> в исходный (повёрнутый) кадр. */
    private fun toBox(x1: Float, y1: Float, x2: Float, y2: Float) = RectF(
        ((x1 - padX) / scale).coerceIn(0f, uw.toFloat()),
        ((y1 - padY) / scale).coerceIn(0f, uh.toFloat()),
        ((x2 - padX) / scale).coerceIn(0f, uw.toFloat()),
        ((y2 - padY) / scale).coerceIn(0f, uh.toFloat())
    )

    fun detect(rgba: ByteArray, w: Int, h: Int, rowStride: Int, rotation: Int): List<Detection> {
        if (w != mapW || h != mapH || rowStride != mapStride || rotation != mapRot) {
            rebuildMap(w, h, rowStride, rotation)
        }

        val padVal = lut[114]
        for (i in 0 until n) {
            val o = srcMap[i]
            if (o < 0) {
                chw[i] = padVal; chw[n + i] = padVal; chw[2 * n + i] = padVal
            } else {
                chw[i] = lut[rgba[o].toInt() and 0xFF]
                chw[n + i] = lut[rgba[o + 1].toInt() and 0xFF]
                chw[2 * n + i] = lut[rgba[o + 2].toInt() and 0xFF]
            }
        }
        inputs[0].writeFloat(chw)
        model.run(inputs, outputs)
        val out = outputs[0].readFloat()

        return if (quantize) postRaw(out) else postEnd2End(out)
    }

    /** Старый путь: модель уже с NMS, выход [300, 6]. */
    private fun postEnd2End(out: FloatArray): List<Detection> {
        val result = ArrayList<Detection>()
        var maxScore = 0f; var maxCls = -1
        for (i in 0 until 300) {
            val o = i * 6
            if (out[o + 4] > maxScore) { maxScore = out[o + 4]; maxCls = out[o + 5].toInt() }

            if (out[o + 5].toInt() != 0) continue
            val score = out[o + 4]
            if (score < threshold) continue

            result.add(
                Detection(toBox(out[o], out[o + 1], out[o + 2], out[o + 3]), score, out[o + 5].toInt())
            )
        }
        //Log.d("Yolo", "out.size=${out.size} maxScore=$maxScore cls=$maxCls result=${result.size}")
        return result
    }

    /** Новый путь: сырой выход, декодирование + свой NMS. */
    private fun postRaw(out: FloatArray): List<Detection> {
        val stride = 4 + numClasses
        val numAnchors = out.size / stride
        val pp = post ?: PostProcess(numAnchors).also { post = it }

        // Координаты в tflite-экспорте обычно нормализованы (0..1); определяем один раз.
        if (!scaleChecked) {
            var mx = 0f
            for (i in 0 until numAnchors) {
                val v = if (channelsFirst) out[2 * numAnchors + i] else out[i * stride + 2]
                if (v > mx) mx = v
            }
            val normalized = mx <= 2f
            boxScaleX = if (normalized) inputW.toFloat() else 1f
            boxScaleY = if (normalized) inputH.toFloat() else 1f
            scaleChecked = true
            Log.d("Yolo", "out.size=${out.size} anchors=$numAnchors normalized=$normalized")
        }

        val cand = pp.decode(
            out, numAnchors, numClasses, channelsFirst,
            threshold, targetClass, boxScaleX, boxScaleY
        )
        val kept = pp.nms(cand, iouThreshold)

        val result = ArrayList<Detection>(kept)
        for (j in 0 until kept) {
            val o = j * 4
            result.add(
                Detection(
                    toBox(pp.outBox[o], pp.outBox[o + 1], pp.outBox[o + 2], pp.outBox[o + 3]),
                    pp.outScore[j], pp.outCls[j]
                )
            )
        }
        return result
    }

    fun close() {
        inputs.forEach { it.close() }
        outputs.forEach { it.close() }
        model.close()
    }
}

val COCO_LABELS = listOf(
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
    "toothbrush"
)