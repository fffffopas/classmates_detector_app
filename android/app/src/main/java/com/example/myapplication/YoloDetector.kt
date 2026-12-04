package com.example.myapplication

import android.content.Context
import android.graphics.RectF
import android.icu.util.MeasureUnit
import android.util.Log
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.TensorBuffer
import com.google.ai.edge.litert.CompiledModel
import kotlin.math.min
import kotlin.math.floor


data class Detection(val box: RectF, val score: Float, val classId: Int)

class YoloDetector(
    context: Context,
    modelName: String = "yolo26m.tflite",
    //private val inputSize: Int = 640, // ----------
    private val inputW: Int = 480,
    private val inputH: Int = 640,
    private val threshold: Float = 0.35f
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

    init {
        var m: CompiledModel
        var accel: String

        try{
            m = CompiledModel.create(
                context.assets, modelName, CompiledModel.Options(Accelerator.GPU)
            )
            accel = "GPU"
        } catch (e: Exception){
            Log.w("Yolo", "GPU не поднялся, будет CPU", e)
            m = CompiledModel.create(
                context.assets, modelName, CompiledModel.Options(Accelerator.CPU)
            )
            accel = "CPU"
        }
        model = m
        inputs = model.createInputBuffers()
        outputs = model.createOutputBuffers()
        Log.d("Yolo", "Accelerator: $accel")
    }

    private fun rebuildMap(w: Int, h: Int, stride: Int, rotation: Int){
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
                if (ux !in 0 until uw || uy !in 0 until uh){
                    srcMap[idx] = -1
                    continue
                }

                val sx: Int
                val sy: Int
                when (rotation){
                    90 -> { sx = uy; sy = h - 1 - ux}
                    180 -> {sx = w - 1 - ux; sy = h - 1 - uy}
                    270 -> {sx = w - 1 - uy; sy = ux}
                    else -> {sx = ux; sy = uy}

                }
                srcMap[idx] = sy * stride + sx * 4
            }
        }
        mapW = w
        mapH = h
        mapStride = stride
        mapRot = rotation
    }

    fun detect(rgba: ByteArray, w: Int, h: Int, rowStride: Int, rotation: Int): List<Detection>{
        if (w != mapW || h!= mapH || rowStride != mapStride || rotation != mapRot){
            rebuildMap(w, h, rowStride, rotation)
        }

// в detect(), вместо цикла с floatBuf.put(i, ...):
        val padVal = lut[114]
        for (i in 0 until n) {
            val o = srcMap[i]
            if (o < 0){
                chw[i] = padVal; chw[n + i] = padVal; chw[2 * n + i] = padVal
            }else {

                chw[i] = lut[rgba[o].toInt() and 0xFF]
                chw[n + i] = lut[rgba[o + 1].toInt() and 0xFF]
                chw[2 * n + i] = lut[rgba[o + 2].toInt() and 0xFF]
            }
        }
        inputs[0].writeFloat(chw)
        model.run(inputs, outputs)
        val out = outputs[0].readFloat()
        val result = ArrayList<Detection>()

        var maxScore = 0f; var maxCls = -1
        for (i in 0 until 300){
            if (out[i*6+4] > maxScore) { maxScore = out[i*6+4]; maxCls = out[i*6+5].toInt() }

            val o = i * 6
            if (out[o + 5].toInt() != 0) continue
            val score = out[o + 4]
            if (score < threshold) continue

            val x1 = out[o]; val y1 = out[o + 1]; val x2 = out[o + 2]; val y2 = out[o + 3]

            val box = RectF(
                ((x1 - padX) / scale).coerceIn(0f, uw.toFloat()),
                ((y1 - padY) / scale).coerceIn(0f, uh.toFloat()),
                ((x2 - padX) / scale).coerceIn(0f, uw.toFloat()),
                ((y2 - padY) / scale).coerceIn(0f, uh.toFloat())
            )

            result.add(Detection(box, score, out[o + 5].toInt()))
        }
        Log.d("Yolo", "out.size=${out.size} maxScore=$maxScore cls=$maxCls first=${out.take(6)} result=${result.size}")


        return result
    }
    fun close(){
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