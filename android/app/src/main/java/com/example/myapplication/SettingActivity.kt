package com.example.myapplication

import android.app.Activity
import android.content.Intent
import android.os.Bundle
import android.view.View
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.Spinner
import androidx.appcompat.app.AppCompatActivity
import androidx.appcompat.widget.SwitchCompat

class SettingsActivity : AppCompatActivity() {
    private val models = listOf("yolo26n", "yolo26s", "yolo26m", "yolo26l", "yolo26x")

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_settings)

        val spinner = findViewById<Spinner>(R.id.modelSpinner)
        val quantSwitch = findViewById<SwitchCompat>(R.id.quantSwitch)

        val everyFrame = findViewById<SwitchCompat>(R.id.everyFrameSwitch)
        everyFrame.isChecked = intent.getBooleanExtra(EXTRA_EVERY_FRAME, false)

        spinner.adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, models)

        // Текущая модель может прийти как "yolo26nq.tflite" или "yolo26n"
        val cur = intent.getStringExtra(EXTRA_MODEL)
            ?.removeSuffix(".tflite")
            .orEmpty()
        val curQuant = intent.getBooleanExtra(EXTRA_QUANT, false) || cur.endsWith("q")
        val baseName = cur.removeSuffix("q")

        spinner.setSelection(models.indexOf(baseName).coerceAtLeast(0))
        quantSwitch.isChecked = curQuant

        findViewById<Button>(R.id.applyButton).setOnClickListener {
            val base = models[spinner.selectedItemPosition]
            val quant = quantSwitch.isChecked
            val fileName = if (quant) "${base}q.tflite" else "$base.tflite"

            setResult(
                Activity.RESULT_OK,
                Intent()
                    .putExtra(EXTRA_MODEL, fileName)
                    .putExtra(EXTRA_QUANT, quant)
                    .putExtra(EXTRA_EVERY_FRAME, everyFrame.isChecked)
            )
            finish()
        }
    }

    companion object {
        const val EXTRA_EVERY_FRAME = "every_frame"
        const val EXTRA_MODEL = "model"
        const val EXTRA_QUANT = "quant"
    }
}