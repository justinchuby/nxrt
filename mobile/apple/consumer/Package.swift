// swift-tools-version: 6.0
import PackageDescription

let package = Package(
  name: "Consumer",
  platforms: [.macOS(.v13), .iOS(.v16)],
  dependencies: [.package(path: "../sdk/apple")],
  targets: [
    .executableTarget(
      name: "Check",
      dependencies: [
        .product(name: "NXRT", package: "apple"),
        .product(name: "NXRTText", package: "apple"),
        .product(name: "NXRTHub", package: "apple"),
      ])
  ]
)
