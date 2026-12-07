package com.example.myapplication

import android.content.Intent
import android.os.Process
import android.os.Build
import android.os.Bundle
import android.os.PerformanceHintManager
import android.os.SystemClock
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
        "yolo26mq.tflite",
        "yolo26lq.tflite",
        "yolo26xq.tflite",

    )
    private val quantizeFlag = listOf(
        false, false, true, true, true
    )
    private var currentModel = modelFiles[0]
    private var currentQuant = quantizeFlag[0]
    @Volatile
    private var detector: YoloDetector? = null
    private lateinit var fpsText: TextView
    private lateinit var overlay: OverlayView
    private lateinit var previewView: PreviewView
    private var frameBytes = ByteArray(0)
    private var hintSession: PerformanceHintManager.Session? = null

    private var frameCount = 0
    private var lastFpsTime = SystemClock.elapsedRealtime()

    @Volatile private var toBitmapMs = 0L
    @Volatile private var allDetectMs = 0L

    private val analysisExecutor = Executors.newSingleThreadExecutor()
    private val inferenceExecutor = Executors.newSingleThreadExecutor()
    private val processingScope =
        CoroutineScope(SupervisorJob() + inferenceExecutor.asCoroutineDispatcher())

    private val busy = AtomicBoolean(false)
    private var useFront = false
    private val switching = AtomicBoolean(false)

    private val settingsLauncher =
        registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { res ->
            if (res.resultCode == RESULT_OK) {
                val data = res.data ?: return@registerForActivityResult
                currentModel = data.getStringExtra(SettingsActivity.EXTRA_MODEL) ?: return@registerForActivityResult
                currentQuant = data.getBooleanExtra(SettingsActivity.EXTRA_QUANT, false)
                switchModel()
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
    private fun switchModel(){
        switching.set(true)
        overlay.update(emptyList(), 1, 1)
        fpsText.text = "Loading model..."
        processingScope.launch {
            detector?.close()
            detector = null
            detector = YoloDetector(this@MainActivity, currentModel, quantize = currentQuant)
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
            popup.menu.add(0, 3, 3, "Extra accuracy")
            popup.menu.add(0, 4, 4, "Max accuracy")
            popup.menu.add(0, 5, 5, "Advanced...")

            popup.setOnMenuItemClickListener { item ->
                if (item.itemId == 5){
                    settingsLauncher.launch(
                        Intent(this, SettingsActivity::class.java)
                            .putExtra(SettingsActivity.EXTRA_MODEL, currentModel)
                            .putExtra(SettingsActivity.EXTRA_QUANT, currentQuant)
                    )
                }else{
                    currentModel = modelFiles[item.itemId]
                    currentQuant = quantizeFlag[item.itemId]
                    switchModel()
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
            if (Build.VERSION.SDK_INT >= 31){
                val pm = getSystemService(PerformanceHintManager::class.java)
                hintSession = pm?.createHintSession(intArrayOf(Process.myTid()), 33_000_000L)
            }
            withContext(Dispatchers.Main) {
                permissionLauncher.launch(android.Manifest.permission.CAMERA)
            }
        }
    }

    private fun startCamera() {
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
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
                if (switching.get() || detector == null || !busy.compareAndSet(false, true)) {
                    imageProxy.close()
                    return@setAnalyzer
                }
                val w: Int; val h: Int; val stride: Int; val rotation: Int;
                try {
                    val plane = imageProxy.planes[0]
                    val buf = plane.buffer
                    val size = buf.remaining()
                    if (frameBytes.size != size) frameBytes = ByteArray(size)
                    buf.get(frameBytes)
                    w = imageProxy.width
                    h = imageProxy.height
                    stride = plane.rowStride
                    rotation = imageProxy.imageInfo.rotationDegrees
                }catch (e: Exception){
                    busy.set(false)
                    return@setAnalyzer
                }finally {
                    imageProxy.close()
                }
                processingScope.launch {
                    try {
                        val t0 = SystemClock.elapsedRealtime()

                        val det = detector ?: return@launch
                        val dets = det.detect(frameBytes, w, h, stride, rotation)
                        allDetectMs = SystemClock.elapsedRealtime() - t0
                        if (Build.VERSION.SDK_INT >= 31){
                            hintSession?.reportActualWorkDuration(allDetectMs * 1_000_000L)
                        }


                        val swap = rotation % 180 != 0
                        val uw = if (swap) h else w
                        val uh = if (swap) w else h

                        withContext(Dispatchers.Main) {
                            overlay.update(dets, uw, uh)
                            frameCount++
                            val now = SystemClock.elapsedRealtime()
                            if (now - lastFpsTime >= 1000) {
                                fpsText.text = "FPS: $frameCount | toBitmap: $toBitmapMs | detect: $allDetectMs"
                                frameCount = 0
                                lastFpsTime = now
                            }
                        }
                    } finally {
                        busy.set(false)
                    }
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

    override fun onDestroy() {
        super.onDestroy()
        if(Build.VERSION.SDK_INT >= 31){
            hintSession?.close()
        }
        processingScope.cancel()
        analysisExecutor.shutdown()
        inferenceExecutor.execute { detector?.close() }
        inferenceExecutor.shutdown()
    }
}