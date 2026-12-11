// swift-tools-version:5.9
// The Swift client (client/swift). It sits at the repo root so Xcode can add the package by URL.
import PackageDescription

let package = Package(
    name: "SirenaWakeWord",
    platforms: [.iOS(.v16), .macOS(.v14)],
    products: [
        .library(name: "SirenaWakeWord", targets: ["SirenaWakeWord"]),
    ],
    dependencies: [
        .package(
            url: "https://github.com/microsoft/onnxruntime-swift-package-manager",
            from: "1.20.0"
        ),
    ],
    targets: [
        .target(
            name: "SirenaWakeWord",
            dependencies: [
                .product(name: "onnxruntime", package: "onnxruntime-swift-package-manager"),
            ],
            path: "client/swift/Sources/SirenaWakeWord"
        ),
        .testTarget(
            name: "SirenaWakeWordTests",
            dependencies: ["SirenaWakeWord"],
            path: "client/swift/Tests/SirenaWakeWordTests"
        ),
    ]
)
