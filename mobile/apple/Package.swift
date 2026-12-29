// swift-tools-version: 6.0
import PackageDescription

let package = Package(
  name: "NXRT",
  platforms: [.iOS(.v16), .macOS(.v13)],
  products: [
    .library(name: "NXRTHub", targets: ["NXRTHub"]),
    .library(name: "NXRTText", targets: ["NXRTText"]),
    .library(name: "NXRT", targets: ["NXRT"]),
    .library(name: "PlaygroundKit", targets: ["PlaygroundKit"]),
  ],
  targets: [
    .binaryTarget(name: "CNXRT", path: "Artifacts/CNXRT.xcframework"),
    .target(
      name: "NXRT", dependencies: ["CNXRT"],
      linkerSettings: [
        .linkedFramework("Accelerate"), .linkedLibrary("c++"),
      ]),
    .target(name: "NXRTText", dependencies: ["NXRT", "CNXRT"]),
    .target(name: "NXRTHub", dependencies: ["CNXRT"]),
    .target(name: "PlaygroundKit", dependencies: ["NXRT", "NXRTHub"]),
    .testTarget(name: "NXRTTests", dependencies: ["NXRT", "PlaygroundKit", "NXRTHub", "NXRTText"]),
  ]
)
