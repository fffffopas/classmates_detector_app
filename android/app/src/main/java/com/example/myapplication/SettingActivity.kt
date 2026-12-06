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

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_settings)

        val models = assets.list("")?.filter { it.endsWith(".tflite") }?.sorted() ?: emptyList()
        val spinner = findViewById<Spinner>(R.id.modelSpinner)
        val quantSwitch = findViewById<SwitchCompat>(R.id.quantSwitch)

        spinner.adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, models)

        val curModel = intent.getStringExtra(EXTRA_MODEL)
        spinner.setSelection(models.indexOf(curModel).coerceAtLeast(0))
        quantSwitch.isChecked = intent.getBooleanExtra(EXTRA_QUANT, false)

        var first = true
        spinner.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(p: AdapterView<*>?, v: View?, pos: Int, id: Long) {
                if (first) { first = false; return }
                quantSwitch.isChecked = models[pos].removeSuffix(".tflite").endsWith("q")
            }
            override fun onNothingSelected(p: AdapterView<*>?) {}
        }

        findViewById<Button>(R.id.applyButton).setOnClickListener {
            val name = models.getOrNull(spinner.selectedItemPosition)
            if (name != null) {
                setResult(Activity.RESULT_OK, Intent()
                    .putExtra(EXTRA_MODEL, name)
                    .putExtra(EXTRA_QUANT, quantSwitch.isChecked))
            }
            finish()
        }
    }

    companion object {
        const val EXTRA_MODEL = "model"
        const val EXTRA_QUANT = "quant"
    }
}