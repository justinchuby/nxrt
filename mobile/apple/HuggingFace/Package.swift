// swift-tools-version: 6.1
import PackageDescription

// Keep third-party resolution out of the offline SDK dependency graph.
let package = Package(
  name: "NXRTHuggingFace",
  platforms: [.iOS(.v16), .macOS(.v13)],
  products: [.library(name: "NXRTHuggingFace", targets: ["NXRTHuggingFace"])],
  dependencies: [
    .package(name: "NXRT", path: ".."),
    .package(url: "https://github.com/huggingface/swift-huggingface.git", exact: "1.0.3"),
  ],
  targets: [
    .target(name: "NXRTHuggingFace", dependencies: [
      .product(name: "HuggingFace", package: "swift-huggingface"),
      .product(name: "NXRTModelSource", package: "NXRT"),
      .product(name: "NXRTHub", package: "NXRT"),
    ]),
    .testTarget(name: "NXRTHuggingFaceTests", dependencies: ["NXRTHuggingFace"]),
  ]
)
