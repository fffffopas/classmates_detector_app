package com.example.myapplication

import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.min

internal class OsnetCrop(private val channelsLast: Boolean) {
    private val xOffsets = IntArray(WIDTH)
    private val nextXOffsets = IntArray(WIDTH)
    private val xWeights = FloatArray(WIDTH)
    private val channelStride = if (channelsLast) 1 else WIDTH * HEIGHT
    private val pixelStride = if (channelsLast) 3 else 1

    fun fill(rgba: ByteArray, width: Int, height: Int, rowStride: Int, rotation: Int,
             left: Float, top: Float, right: Float, bottom: Float,
             pixels: FloatArray, offset: Int = 0): Boolean {
        if (!left.isFinite() || !top.isFinite() || !right.isFinite() || !bottom.isFinite() ||
            right <= left || bottom <= top) return false

        val swap = rotation == 90 || rotation == 270
        val uprightWidth = if (swap) height else width
        val uprightHeight = if (swap) width else height
        val x0 = floor(left).toInt().coerceIn(0, uprightWidth)
        val y0 = floor(top).toInt().coerceIn(0, uprightHeight)
        val x1 = ceil(right).toInt().coerceIn(0, uprightWidth)
        val y1 = ceil(bottom).toInt().coerceIn(0, uprightHeight)
        if (x1 <= x0 || y1 <= y0) return false

        // YOLO boxes use upright coordinates. Read from the same raw RGBA frame, including row padding.
        val origin: Int
        val stepX: Int
        val stepY: Int
        when (rotation) {
            90 -> { origin = (height - 1) * rowStride; stepX = -rowStride; stepY = 4 }
            180 -> { origin = (height - 1) * rowStride + (width - 1) * 4; stepX = -4; stepY = -rowStride }
            270 -> { origin = (width - 1) * 4; stepX = rowStride; stepY = -4 }
            else -> { origin = 0; stepX = 4; stepY = rowStride }
        }

        val scaleX = (x1 - x0).toFloat() / WIDTH
        val scaleY = (y1 - y0).toFloat() / HEIGHT
        for (x in 0 until WIDTH) {
            val sourceX = (x0 + (x + 0.5f) * scaleX - 0.5f).coerceIn(x0.toFloat(), (x1 - 1).toFloat())
            val ix = sourceX.toInt()
            xOffsets[x] = ix * stepX
            nextXOffsets[x] = min(ix + 1, x1 - 1) * stepX
            xWeights[x] = sourceX - ix
        }

        var index = offset
        for (y in 0 until HEIGHT) {
            val sourceY = (y0 + (y + 0.5f) * scaleY - 0.5f).coerceIn(y0.toFloat(), (y1 - 1).toFloat())
            val iy = sourceY.toInt()
            val row = origin + iy * stepY
            val nextRow = origin + min(iy + 1, y1 - 1) * stepY
            val weightY = sourceY - iy

            for (x in 0 until WIDTH) {
                val a = row + xOffsets[x]
                val b = row + nextXOffsets[x]
                val c = nextRow + xOffsets[x]
                val d = nextRow + nextXOffsets[x]
                val weightX = xWeights[x]
                val invX = 1f - weightX
                pixels[index] = sample(rgba, a, b, c, d, invX, weightX, weightY) * SCALE[0] + BIAS[0]
                pixels[index + channelStride] =
                    sample(rgba, a+1, b+1, c+1, d+1, invX, weightX, weightY) * SCALE[1] + BIAS[1]
                pixels[index + 2 * channelStride] =
                    sample(rgba, a+2, b+2, c+2, d+2, invX, weightX, weightY) * SCALE[2] + BIAS[2]
                index += pixelStride
            }
        }
        return true
    }

    private fun sample(src: ByteArray, a: Int, b: Int, c: Int, d: Int,
                       invX: Float, wx: Float, wy: Float): Float {
        val top = (src[a].toInt() and 255) * invX + (src[b].toInt() and 255) * wx
        val bottom = (src[c].toInt() and 255) * invX + (src[d].toInt() and 255) * wx
        return top + (bottom - top) * wy
    }

    companion object {
        const val WIDTH = 128
        const val HEIGHT = 256
        const val ELEMENTS = WIDTH * HEIGHT * 3
        private val MEAN = floatArrayOf(0.485f, 0.456f, 0.406f)
        private val STD = floatArrayOf(0.229f, 0.224f, 0.225f)
        private val SCALE = FloatArray(3) { 1f / (255f * STD[it]) }
        private val BIAS = FloatArray(3) { -MEAN[it] / STD[it] }
    }
}
