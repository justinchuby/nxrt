// swift-tools-version: 6.0
import PackageDescription

let package = Package(
  name: "NXRT",
  platforms: [.iOS(.v16), .macOS(.v13)],
  products: [.library(name: "NXRT", targets: ["NXRT"])],
  targets: [
    .binaryTarget(name: "CNXRT", path: "Artifacts/CNXRT.xcframework"),
    .target(
      name: "NXRT", dependencies: ["CNXRT"],
      linkerSettings: [
        .linkedFramework("Accelerate"), .linkedLibrary("c++"),
      ]),
    .testTarget(name: "NXRTTests", dependencies: ["NXRT"]),
  ]
)
