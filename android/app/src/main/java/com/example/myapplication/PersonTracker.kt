package com.example.myapplication

import android.graphics.RectF

internal class PersonTrack(var box: RectF) {
    var submittedBox = box
    var lastSubmitted = -4L
    @Volatile var embedding: FloatArray? = null
}

// Greedy one-to-one matching between consecutive YOLO frames. Only the YOLO thread
// updates boxes. The embedding worker receives a snapshot of the submitted boxes.
internal class PersonTracker {
    private var previous = mutableListOf<PersonTrack>()
    private var frame = 0L

    fun update(detections: List<Detection>, everyFrame: Boolean): List<PersonTrack> {
        frame++
        if (detections.isEmpty()) {
            previous.clear()
            return emptyList()
        }
        val current = ArrayList<PersonTrack>(detections.size)
        for (d in detections) {
            val b = d.box
            var best = -1
            var score = 0.4f
            for (i in previous.indices) {
                val a = previous[i].box
                val w = minOf(a.right, b.right) - maxOf(a.left, b.left)
                val h = minOf(a.bottom, b.bottom) - maxOf(a.top, b.top)
                if (w <= 0 || h <= 0) continue
                val intersection = w * h
                val iou = intersection / (a.width() * a.height() + b.width() * b.height() - intersection)
                if (iou > score) {
                    score = iou
                    best = i
                }
            }
            val track = if (best < 0) PersonTrack(b) else previous.removeAt(best)
            track.box = b
            current.add(track)
        }
        previous = current
        if (everyFrame) return current.toList()
        return current.filter { frame - it.lastSubmitted >= 4 }
    }

    fun submitted(tracks: List<PersonTrack>) {
        tracks.forEach {
            it.lastSubmitted = frame
            it.submittedBox = it.box
        }
    }
}
