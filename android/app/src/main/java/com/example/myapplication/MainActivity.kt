package com.example.myapplication

import android.content.Intent
import android.os.Process
import android.os.Handler
import android.os.Looper
import android.os.Bundle
import android.os.PerformanceHintManager
import android.os.SystemClock
import android.util.Log
import android.util.Size
import android.widget.Button
import android.widget.TextView
import android.widget.Toast
import android.widget.PopupMenu
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import com.google.ai.edge.litert.Accelerator
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

class MainActivity : AppCompatActivity() {

    private val modelFiles = listOf(
        "yolo26n.tflite",
        "yolo26s.tflite",
        "yolo26m.tflite",
    )
    private val quantizeFlag = listOf(
        false, false, false,
    )
    private var currentModel = modelFiles[0]
    private var currentQuant = quantizeFlag[0]
    @Volatile
    private var detector: YoloDetector? = null
    private var osnet: OsnetEmbedder? = null
    private lateinit var fpsText: TextView
    private lateinit var overlay: OverlayView
    private lateinit var previewView: PreviewView
    private val frames = LatestFrames()
    private val ui = Handler(Looper.getMainLooper())
    private val overlayToken = Any()
    @Volatile private var generation = 0
    @Volatile private var stats = FrameStats()
    private var trackerGeneration = -1
    private var tracker = PersonTracker()
    private val embeddingExecutor = Executors.newSingleThreadExecutor()
    private val embeddingFrame = CameraFrame()
    private val embeddingBusy = AtomicBoolean()
    private var embeddingDevice: Accelerator? = null
    @Volatile private var embeddingsAvailable = true
    @Volatile private var destroyed = false
    @Volatile private var cameraId = 0
    private var hintSession: PerformanceHintManager.Session? = null

    private val analysisExecutor = Executors.newSingleThreadExecutor()
    private val inferenceExecutor = Executors.newSingleThreadExecutor()
    private val processingScope =
        CoroutineScope(SupervisorJob() + inferenceExecutor.asCoroutineDispatcher())

    @Volatile private var everyFrame = false
    private var useFront = false
    private val switching = AtomicBoolean(false)

    private val settingsLauncher =
        registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { res ->
            if (res.resultCode == RESULT_OK) {
                val data = res.data ?: return@registerForActivityResult
                val model = data.getStringExtra(SettingsActivity.EXTRA_MODEL) ?: return@registerForActivityResult
                everyFrame = data.getBooleanExtra(SettingsActivity.EXTRA_EVERY_FRAME, false)
                switchModel(model, data.getBooleanExtra(SettingsActivity.EXTRA_QUANT, false))
            }
        }
    private val permissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted){
                startCamera()
                findViewById<Button>(R.id.switchButton).isEnabled = true
            }
            else Toast.makeText(this, "Need permission on camera", Toast.LENGTH_SHORT).show()
        }
    private fun resetPipeline() {
        stats = FrameStats()
        generation++
        overlay.update(emptyList(), 1, 1)
        fpsText.text = ""
    }

    private fun switchModel(model: String, quant: Boolean) {
        if (currentModel == model && currentQuant == quant) return
        currentModel = model
        currentQuant = quant
        switching.set(true)
        resetPipeline()
        fpsText.text = "Loading model..."
        processingScope.launch {
            detector?.close()
            detector = null
            detector = YoloDetector(this@MainActivity, model, quantize = quant)
            switching.set(false)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContentView(R.layout.activity_main)
        ViewCompat.setOnApplyWindowInsetsListener(findViewById(R.id.main)) { v, insets ->
            val systemBars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            v.setPadding(systemBars.left, systemBars.top, systemBars.right, systemBars.bottom)
            insets
        }

        fpsText = findViewById(R.id.fpsText)
        overlay = findViewById(R.id.overlayView)
        previewView = findViewById(R.id.previewView)

        val settingsText = findViewById<TextView>(R.id.settingsText)
        settingsText.setOnClickListener {view ->
            val popup = PopupMenu(this, view)
            popup.menu.add(0, 0, 0, "Low accuracy")
            popup.menu.add(0, 1, 1, "Mid accuracy")
            popup.menu.add(0, 2, 2, "High accuracy")
            popup.menu.add(0, 3, 3, "Advanced...")

            popup.setOnMenuItemClickListener { item ->
                if (item.itemId == 3){
                    settingsLauncher.launch(
                        Intent(this, SettingsActivity::class.java)
                            .putExtra(SettingsActivity.EXTRA_MODEL, currentModel)
                            .putExtra(SettingsActivity.EXTRA_QUANT, currentQuant)
                            .putExtra(SettingsActivity.EXTRA_EVERY_FRAME, everyFrame)
                    )
                }else{
                    switchModel(modelFiles[item.itemId], quantizeFlag[item.itemId])
                }
                true
            }
            popup.show()
        }

        val switchButton = findViewById<Button>(R.id.switchButton)
        switchButton.isEnabled = false
        switchButton.setOnClickListener {
            useFront = !useFront
            overlay.mirror = !overlay.mirror
            overlay.update(emptyList(), 1, 1)
            startCamera()
        }

        fpsText.text = "Loading model..."
        processingScope.launch {
            detector = YoloDetector(this@MainActivity, modelName = currentModel, quantize = currentQuant)
            val pm = getSystemService(PerformanceHintManager::class.java)
            hintSession = pm?.createHintSession(intArrayOf(Process.myTid()), 33_000_000L)
            withContext(Dispatchers.Main) {
                permissionLauncher.launch(android.Manifest.permission.CAMERA)
            }
        }
    }

    private fun startCamera() {
        val id = ++cameraId
        resetPipeline()
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            if (destroyed || id != cameraId) return@addListener
            val cameraProvider = providerFuture.get()

            // один селектор для Preview и Analysis, чтобы совпадали пропорции
            val resolutionSelector = ResolutionSelector.Builder()
                .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
                .setResolutionStrategy(
                    ResolutionStrategy(
                        Size(640, 480),
                        ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER
                    )
                )
                .build()

            val preview = Preview.Builder()
                .setResolutionSelector(resolutionSelector)
                .build()
                .also { it.setSurfaceProvider(previewView.surfaceProvider) }

            val analysis = ImageAnalysis.Builder()
                .setResolutionSelector(resolutionSelector)
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()

            analysis.setAnalyzer(analysisExecutor) { imageProxy ->
                try {
                    val epoch = generation
                    if (destroyed || id != cameraId || switching.get() || detector == null) return@setAnalyzer
                    stats.camera(System.nanoTime())
                    val plane = imageProxy.planes[0]
                    val buffer = plane.buffer
                    val launchWorker = frames.offer { frame ->
                        frame.resize(buffer.remaining())
                        buffer.get(frame.bytes)
                        frame.width = imageProxy.width
                        frame.height = imageProxy.height
                        frame.stride = plane.rowStride
                        frame.rotation = imageProxy.imageInfo.rotationDegrees
                        frame.generation = epoch
                    }
                    if (launchWorker) processingScope.launch { drainFrames() }
                } catch (e: Exception) {
                    Log.w("Camera", "Frame copy failed", e)
                } finally {
                    imageProxy.close()
                }
            }
            val selector = if (useFront) CameraSelector.DEFAULT_FRONT_CAMERA
                            else CameraSelector.DEFAULT_BACK_CAMERA

            cameraProvider.unbindAll()
            cameraProvider.bindToLifecycle(
                this,
                selector,
                preview,
                analysis
            )
        }, ContextCompat.getMainExecutor(this))
    }

    private fun drainFrames() {
        while (!destroyed) {
            val frame = frames.take() ?: break
            val window = stats
            if (switching.get() || frame.generation != generation) continue
            val det = detector ?: continue
            try {
                val start = System.nanoTime()
                val detections = det.detect(frame.bytes, frame.width, frame.height, frame.stride, frame.rotation)
                val epoch = frame.generation
                if (epoch != generation || destroyed) continue
                if (trackerGeneration != epoch) {
                    tracker = PersonTracker()
                    trackerGeneration = epoch
                }
                submitPeople(frame, tracker.update(detections, everyFrame), det.accelerator, window)
                val end = System.nanoTime()
                hintSession?.reportActualWorkDuration(end - start)
                val label = window.result(end, det.runNs)
                if (label != null) ui.post {
                    if (!destroyed && epoch == generation) fpsText.text = label
                }
                val swap = frame.rotation % 180 != 0
                val width = if (swap) frame.height else frame.width
                val height = if (swap) frame.width else frame.height
                ui.removeCallbacksAndMessages(overlayToken)
                ui.postAtTime({
                    if (!destroyed && epoch == generation) overlay.update(detections, width, height)
                }, overlayToken, SystemClock.uptimeMillis())
            } catch (e: Exception) {
                Log.e("Yolo", "Frame processing failed", e)
            }
        }
    }

    // Only one embedding job may own the snapshot. Busy tracks remain due next frame.
    private fun submitPeople(frame: CameraFrame, tracks: List<PersonTrack>,
                             yoloDevice: Accelerator, window: FrameStats) {
        if (tracks.isEmpty() || !embeddingsAvailable || !embeddingBusy.compareAndSet(false, true)) return
        tracker.submitted(tracks)
        val snapshot = embeddingFrame
        snapshot.resize(frame.bytes.size)
        frame.bytes.copyInto(snapshot.bytes)
        snapshot.width = frame.width
        snapshot.height = frame.height
        snapshot.stride = frame.stride
        snapshot.rotation = frame.rotation
        snapshot.generation = frame.generation
        val preferred = if (yoloDevice == Accelerator.GPU) Accelerator.CPU else Accelerator.GPU
        embeddingExecutor.execute {
            try {
                if (destroyed || snapshot.generation != generation) return@execute
                if (embeddingDevice != preferred) {
                    osnet?.close()
                    osnet = OsnetEmbedder.load(assets, preferred)
                    embeddingDevice = preferred
                    embeddingsAvailable = osnet != null
                }
                osnet?.runPeople(snapshot, tracks, window)
            } catch (e: Exception) {
                Log.w("OSNet", "Inference failed; disabling embeddings", e)
                embeddingsAvailable = false
                osnet?.close()
                osnet = null
            } finally {
                embeddingBusy.set(false)
            }
        }
    }

    override fun onResume() {
        super.onResume()
        if (detector != null) resetPipeline()
    }

    override fun onDestroy() {
        destroyed = true
        super.onDestroy()
        ui.removeCallbacksAndMessages(null)
        processingScope.cancel()
        analysisExecutor.shutdown()
        inferenceExecutor.execute {
            embeddingExecutor.execute { osnet?.close() }
            embeddingExecutor.shutdown()
            detector?.close()
            hintSession?.close()
        }
        inferenceExecutor.shutdown()
    }
}
