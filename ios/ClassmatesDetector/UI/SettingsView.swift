import DetectorCore
import SwiftUI

/// Экран "Advanced..." (порт `SettingsActivity`): размер модели, квантизация и — новое для iOS — ускоритель.
struct SettingsView: View {
    let onApply: (DetectorSettings) -> Void

    @Environment(\.dismiss) private var dismiss
    @State private var size: ModelSize
    @State private var quantized: Bool
    @State private var accelerator: AcceleratorPreference

    init(settings: DetectorSettings, onApply: @escaping (DetectorSettings) -> Void) {
        self.onApply = onApply
        _size = State(initialValue: settings.model.size)
        _quantized = State(initialValue: settings.model.quantized)
        _accelerator = State(initialValue: settings.accelerator)
    }

    private var spec: ModelSpec { ModelSpec(size: size, quantized: quantized) }

    var body: some View {
        NavigationStack {
            Form {
                Section("Model") {
                    Picker("Size", selection: $size) {
                        ForEach(ModelSize.allCases, id: \.self) { size in
                            Text("yolo26\(size.rawValue)").tag(size)
                        }
                    }
                    Toggle("Quantized model", isOn: $quantized)
                }

                Section {
                    Picker("Accelerator", selection: $accelerator) {
                        ForEach(AcceleratorPreference.allCases, id: \.self) { pref in
                            Text(pref.title).tag(pref)
                        }
                    }
                    Text("Will try: " + accelerator.fallbackChain(for: spec).map(\.title).joined(separator: " → "))
                        .font(.footnote)
                        .foregroundColor(.secondary)
                } footer: {
                    Text("CPU and GPU run the .tflite model with LiteRT. NPU runs the Core ML model on the Apple Neural Engine. If a step fails, the next one is used.")
                }

                Section("Files in the app") {
                    availabilityRow("\(spec.fileStem).tflite", detail: "CPU / GPU", present: ModelLocator.tfliteURL(spec) != nil)
                    availabilityRow("\(spec.fileStem).mlpackage", detail: "NPU", present: ModelLocator.coreMLURL(spec) != nil)
                }
            }
            .navigationTitle("Settings")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") { dismiss() }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Apply") {
                        onApply(DetectorSettings(model: spec, accelerator: accelerator))
                        dismiss()
                    }
                }
            }
        }
    }

    private func availabilityRow(_ name: String, detail: String, present: Bool) -> some View {
        HStack {
            Image(systemName: present ? "checkmark.circle.fill" : "xmark.circle")
                .foregroundColor(present ? .green : .red)
            VStack(alignment: .leading) {
                Text(name).font(.body.monospaced())
                Text(detail).font(.caption).foregroundColor(.secondary)
            }
        }
    }
}
