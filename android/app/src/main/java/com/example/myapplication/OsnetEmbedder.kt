package com.example.myapplication

import android.content.res.AssetManager
import android.util.Log
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.TensorBuffer
import com.google.ai.edge.litert.TensorType
import java.io.FileNotFoundException

internal class OsnetEmbedder private constructor(private val assets: AssetManager, private val preferred: Accelerator) : AutoCloseable {
    private val batches = LinkedHashMap<Int, Batch>(4, 0.75f, true)
    // YOLO already filters person detections. Preserve slot order for the tracker.
    fun runPeople(frame: CameraFrame, tracks: List<PersonTrack>, stats: FrameStats) {
        if (tracks.isEmpty()) return
        val capacity = BATCH_SIZES.first { it >= tracks.size }
        val batch = batches[capacity] ?: loadBatch(capacity)
        val start = System.nanoTime()
        val accepted = ArrayList<PersonTrack>(tracks.size)
        for (track in tracks) {
            val box = track.submittedBox
            if (batch.crop.fill(frame.bytes, frame.width, frame.height, frame.stride, frame.rotation,
                    box.left, box.top, box.right, box.bottom, batch.pixels, accepted.size * OsnetCrop.ELEMENTS)) {
                accepted.add(track)
            }
        }
        if (accepted.isEmpty()) return
        val cropNs = System.nanoTime() - start
        batch.pixels.fill(0f, fromIndex = accepted.size * OsnetCrop.ELEMENTS)
        val result = try {
            batch.network.run(batch.pixels)
        } catch (e: Exception) {
            if (batch.network.accelerator != Accelerator.GPU) throw e
            Log.w(TAG, "GPU run failed for batch $capacity; trying CPU", e)
            val cpu = Network.load(assets, capacity, Accelerator.CPU)
            batch.network.close()
            batch.network = cpu
            cpu.run(batch.pixels)
        }
        stats.batch(cropNs, result.runNs)
        accepted.forEachIndexed { index, track ->
            val startIndex = index * EMBEDDING_SIZE
            track.embedding = result.vectors.copyOfRange(startIndex, startIndex + EMBEDDING_SIZE)
        }
    }

    private class Result(val vectors: FloatArray, val runNs: Long)

    private fun loadBatch(capacity: Int): Batch {
        // Keep common sizes warm, without retaining multiple large activation buffers.
        if (capacity > 32 || batches.keys.any { it > 32 }) {
            close()
        } else if (batches.size == 3) {
            val oldest = batches.entries.iterator()
            oldest.next().value.network.close()
            oldest.remove()
        }
        val network = try {
            Network.load(assets, capacity, preferred)
        } catch (e: Exception) {
            if (preferred != Accelerator.GPU) throw e
            Log.w(TAG, "GPU unavailable for batch $capacity; trying CPU", e)
            Network.load(assets, capacity, Accelerator.CPU)
        }
        Log.d(TAG, "Batch $capacity uses ${network.accelerator}")
        return Batch(network, OsnetCrop(network.channelsLast), FloatArray(capacity * OsnetCrop.ELEMENTS)).also {
            batches[capacity] = it
        }
    }

    override fun close() {
        batches.values.forEach { it.network.close() }
        batches.clear()
    }

    private class Batch(var network: Network, val crop: OsnetCrop, val pixels: FloatArray)

    private class Network(
        val accelerator: Accelerator,
        val channelsLast: Boolean,
        private val model: CompiledModel,
        private val inputs: List<TensorBuffer>,
        private val outputs: List<TensorBuffer>
    ) : AutoCloseable {
        fun run(pixels: FloatArray): Result {
            inputs.single().writeFloat(pixels)
            val start = System.nanoTime()
            model.run(inputs, outputs)
            val vectors = outputs.single().readFloat()
            return Result(vectors, System.nanoTime() - start)
        }

        override fun close() {
            inputs.forEach { it.close() }
            outputs.forEach { it.close() }
            model.close()
        }

        companion object {
            fun load(assets: AssetManager, batch: Int, accelerator: Accelerator): Network {
                val name = if (batch == 1) ASSET_NAME else "osnet_batch_$batch.tflite"
                val model = CompiledModel.create(assets, name, CompiledModel.Options(accelerator))
                var inputs = emptyList<TensorBuffer>()
                var outputs = emptyList<TensorBuffer>()
                try {
                    val input = model.getInputTensorType("args_0")
                    val shape = input.layout?.dimensions
                    val channelsLast = shape == listOf(batch, OsnetCrop.HEIGHT, OsnetCrop.WIDTH, 3)
                    require(input.elementType == TensorType.ElementType.FLOAT &&
                        (channelsLast || shape == listOf(batch, 3, OsnetCrop.HEIGHT, OsnetCrop.WIDTH))) {
                        "$name has unexpected input shape $shape or type ${input.elementType}"
                    }
                    val output = model.getOutputTensorType("output_0")
                    require(output.elementType == TensorType.ElementType.FLOAT &&
                        output.layout?.dimensions == listOf(batch, EMBEDDING_SIZE)) {
                        "$name must output float32 [$batch, $EMBEDDING_SIZE]"
                    }
                    inputs = model.createInputBuffers()
                    outputs = model.createOutputBuffers()
                    require(inputs.size == 1 && outputs.size == 1) { "$name must have one input and one output" }
                    return Network(accelerator, channelsLast, model, inputs, outputs)
                } catch (e: Exception) {
                    inputs.forEach { it.close() }
                    outputs.forEach { it.close() }
                    model.close()
                    throw e
                }
            }
        }
    }

    companion object {
        private const val TAG = "OSNet"
        private const val ASSET_NAME = "osnet.tflite"
        private const val EMBEDDING_SIZE = 512
        private val BATCH_SIZES = intArrayOf(1, 2, 4, 8, 16, 32, 64, 128, 256, 300)

        fun load(assets: AssetManager, preferred: Accelerator): OsnetEmbedder? {
            try {
                assets.openFd(ASSET_NAME).close()
            } catch (_: FileNotFoundException) {
                Log.i(TAG, "$ASSET_NAME unavailable; skipping embeddings")
                return null
            }
            return OsnetEmbedder(assets, preferred)
        }
    }
}
