// swift-tools-version: 5.9
//
// Платформенно-независимая часть детектора: letterbox-препроцессинг,
// декодирование выхода YOLO, NMS, каталог моделей.
// Не зависит от UIKit/AVFoundation/CoreML/LiteRT, поэтому собирается и
// тестируется командой `swift test` как на macOS, так и на Linux.

import PackageDescription

let package = Package(
    name: "DetectorCore",
    platforms: [
        .iOS(.v16),
        .macOS(.v13),
    ],
    products: [
        .library(name: "DetectorCore", targets: ["DetectorCore"]),
    ],
    targets: [
        .target(name: "DetectorCore"),
        .testTarget(name: "DetectorCoreTests", dependencies: ["DetectorCore"]),
    ]
)
