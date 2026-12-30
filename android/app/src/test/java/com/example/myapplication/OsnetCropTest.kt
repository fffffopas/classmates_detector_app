package com.example.myapplication

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class OsnetCropTest {
    @Test
    fun samplesUprightCoordinatesWithPaddedCameraRows() {
        // Raw frame: [10, 20, 30], [40, 50, 60] in the red channel, with padding after each row.
        val rgba = ByteArray(32)
        for (y in 0 until 2) {
            for (x in 0 until 3) rgba[y * 16 + x * 4] = ((y * 3 + x + 1) * 10).toByte()
        }
        val crop = OsnetCrop(channelsLast = false)
        val pixels = FloatArray(OsnetCrop.ELEMENTS)
        for ((rotation, red) in listOf(0 to 10, 90 to 40, 180 to 60, 270 to 30)) {
            assertTrue(crop.fill(rgba, 3, 2, 16, rotation, -1f, 0f, 1f, 1f, pixels))
            val expected = (red / 255f - 0.485f) / 0.229f
            assertEquals(expected, pixels.first(), 1e-6f)
            assertEquals(expected, pixels[128 * 256 - 1], 1e-6f)
        }
        assertFalse(crop.fill(rgba, 3, 2, 16, 0, 3f, 0f, 5f, 1f, pixels))
    }

    @Test
    fun resizesAndPlacesRgbChannelsInTensorOrder() {
        val rgba = byteArrayOf(0, 64, 32, -1, -1, 64, 32, -1)
        val crop = OsnetCrop(channelsLast = true)
        val pixels = FloatArray(OsnetCrop.ELEMENTS)
        assertTrue(crop.fill(rgba, 2, 1, 8, 0, 0f, 0f, 2f, 1f, pixels))
        assertEquals((0.5f + 1f / 128f - 0.485f) / 0.229f, pixels[64 * 3], 1e-6f)
        assertEquals((64f / 255f - 0.456f) / 0.224f, pixels[1], 1e-6f)
        assertEquals((32f / 255f - 0.406f) / 0.225f, pixels[2], 1e-6f)
    }

    @Test
    fun writesEachPersonIntoTheirOwnBatchSlot() {
        val rgba = byteArrayOf(0, 32, 64, -1, -1, 32, 64, -1)
        val crop = OsnetCrop(channelsLast = false)
        val pixels = FloatArray(2 * OsnetCrop.ELEMENTS)
        assertTrue(crop.fill(rgba, 2, 1, 8, 0, 0f, 0f, 1f, 1f, pixels))
        assertTrue(crop.fill(rgba, 2, 1, 8, 0, 1f, 0f, 2f, 1f, pixels, OsnetCrop.ELEMENTS))
        assertEquals((0f - 0.485f) / 0.229f, pixels[0], 1e-6f)
        assertEquals((1f - 0.485f) / 0.229f, pixels[OsnetCrop.ELEMENTS], 1e-6f)
    }
}
