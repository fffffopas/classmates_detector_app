import DetectorCore
import SwiftUI
import UIKit

/// Главный экран (порт `MainActivity` + `activity_main.xml`).
struct ContentView: View {
    @StateObject private var model = DetectorViewModel()
    @State private var showSettings = false

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()

            // Превью и оверлей имеют одинаковую геометрию — иначе рамки разъедутся.
            CameraPreviewView(session: model.camera.session)
                .ignoresSafeArea()
            DetectionOverlay(detections: model.detections, frameSize: model.frameSize)
                .ignoresSafeArea()

            VStack(spacing: 12) {
                HStack(alignment: .top) {
                    parametersMenu
                    Spacer()
                    Text(model.modelText)
                        .font(.caption.monospaced())
                        .foregroundColor(.white)
                        .padding(6)
                        .background(Color.black.opacity(0.6))
                }

                if let error = model.errorText {
                    Text(error)
                        .font(.footnote)
                        .foregroundColor(.white)
                        .padding(10)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(Color.red.opacity(0.8))
                }

                Spacer()

                Button("Сменить камеру") { model.switchCamera() }
                    .buttonStyle(.borderedProminent)
                    .disabled(!model.cameraReady)
                    .padding(.bottom, 24)

                HStack {
                    Spacer()
                    Text(model.statusText)
                        .font(.footnote.monospacedDigit())
                        .lineLimit(1)
                        .foregroundColor(.green)
                        .padding(6)
                        .background(Color.black.opacity(0.6))
                }
            }
            .padding(16)
        }
        .sheet(isPresented: $showSettings) {
            SettingsView(settings: model.settings) { model.apply(settings: $0) }
        }
        .onAppear {
            UIApplication.shared.isIdleTimerDisabled = true
            model.start()
        }
        .onDisappear {
            UIApplication.shared.isIdleTimerDisabled = false
        }
    }

    private var parametersMenu: some View {
        Menu {
            ForEach(AccuracyPreset.allCases, id: \.self) { preset in
                Button(preset.title) { model.apply(preset: preset) }
            }
            Divider()
            Button("Advanced...") { showSettings = true }
        } label: {
            Text("Parameters")
                .foregroundColor(.white)
                .padding(10)
                .background(Color.black.opacity(0.6))
        }
    }
}
