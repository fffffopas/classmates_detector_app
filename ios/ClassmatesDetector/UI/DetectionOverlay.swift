import DetectorCore
import SwiftUI

/// Рамки детекций поверх превью (порт `OverlayView.onDraw`).
/// `frameSize` — размер прямого кадра, в координатах которого лежат рамки.
struct DetectionOverlay: View {
    let detections: [Detection]
    let frameSize: CGSize

    var body: some View {
        Canvas { context, size in
            guard frameSize.width > 0, frameSize.height > 0 else { return }
            // Та же формула вписывания, что у превью с resizeAspect.
            let s = min(size.width / frameSize.width, size.height / frameSize.height)
            let dx = (size.width - frameSize.width * s) / 2
            let dy = (size.height - frameSize.height * s) / 2

            for detection in detections {
                let b = detection.box
                let rect = CGRect(
                    x: CGFloat(b.left) * s + dx,
                    y: CGFloat(b.top) * s + dy,
                    width: CGFloat(b.width) * s,
                    height: CGFloat(b.height) * s
                )
                context.stroke(Path(rect), with: .color(.green), lineWidth: 2)

                let label = Text(verbatim: "\(detection.label) \(Int(detection.score * 100))%")
                    .font(.system(size: 15, weight: .semibold))
                    .foregroundColor(.blue)
                context.draw(label, at: CGPoint(x: rect.minX, y: max(rect.minY - 3, 18)), anchor: .bottomLeading)
            }
        }
        .allowsHitTesting(false)
    }
}
