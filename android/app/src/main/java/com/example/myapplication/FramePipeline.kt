package com.example.myapplication

import java.util.Locale

internal class CameraFrame {
    var bytes = ByteArray(0)
    var width = 0
    var height = 0
    var stride = 0
    var rotation = 0
    var generation = 0

    fun resize(size: Int) {
        if (bytes.size != size) bytes = ByteArray(size)
    }
}

// One producer, one consumer. The producer may replace only the waiting frame.
internal class LatestFrames {
    private var waiting = CameraFrame()
    private var active = CameraFrame()
    private var pending = false
    private var running = false

    @Synchronized
    fun offer(write: (CameraFrame) -> Unit): Boolean {
        pending = false
        write(waiting)
        pending = true
        if (running) return false
        running = true
        return true
    }

    @Synchronized
    fun take(): CameraFrame? {
        if (!pending) {
            running = false
            return null
        }
        pending = false
        val next = waiting
        waiting = active
        active = next
        return active
    }
}

internal class FrameStats {
    private var start = -1L
    private var camera = 0
    private var inference = 0
    private var batches = 0
    private var yolo = 0L
    private var crop = 0L
    private var osnet = 0L

    @Synchronized
    fun camera(now: Long) {
        if (start < 0) start = now
        camera++
    }

    @Synchronized
    fun batch(cropNs: Long, runNs: Long) {
        crop += cropNs
        osnet += runNs
        batches++
    }

    @Synchronized
    fun result(now: Long, runNs: Long): String? {
        inference++
        yolo += runNs
        val duration = now - start
        if (camera == 0 || duration < 1_000_000_000L) return null
        val rate = 1e9 / duration
        val batchMs = 1e-6 / batches.coerceAtLeast(1)
        val label = String.format(Locale.US,
            "Camera: %.1f FPS\nInference: %.1f FPS\nYOLO run: %.1f ms\nCrop: %.1f ms\nOSNet run: %.1f ms",
            camera * rate, inference * rate, yolo * 1e-6 / inference, crop * batchMs, osnet * batchMs)
        start = now
        camera = 0
        inference = 0
        batches = 0
        yolo = 0
        crop = 0
        osnet = 0
        return label
    }
}
