package com.example.myapplication

import org.junit.Assert.*
import org.junit.Test

class FramePipelineTest {
    @Test fun replacesOnlyWaitingFrameAndRestartsWhenIdle() {
        val frames = LatestFrames()
        assertTrue(frames.offer { it.width = 1 })
        val first = frames.take()!!
        assertFalse(frames.offer { it.width = 2 })
        assertFalse(frames.offer { it.width = 3 })
        assertEquals(1, first.width)
        val latest = frames.take()!!
        assertNotSame(first, latest)
        assertEquals(3, latest.width)
        assertNull(frames.take())
        assertTrue(frames.offer { it.width = 4 })
        assertSame(first, frames.take())
    }

    @Test fun averagesOnlyCompletedBatchesAndResetsAllCounters() {
        val stats = FrameStats()
        stats.camera(0)
        stats.camera(100_000_000)
        assertNull(stats.result(500_000_000, 10_000_000))
        stats.camera(600_000_000)
        stats.batch(1_500_000, 4_000_000)
        assertEquals("Camera: 3.0 FPS\nInference: 2.0 FPS\nYOLO run: 15.0 ms\nCrop: 1.5 ms\nOSNet run: 4.0 ms",
            stats.result(1_000_000_000, 20_000_000))
        stats.camera(1_100_000_000)
        assertEquals("Camera: 1.0 FPS\nInference: 1.0 FPS\nYOLO run: 8.0 ms\nCrop: 0.0 ms\nOSNet run: 0.0 ms",
            stats.result(2_000_000_000, 8_000_000))
    }
}
