// swift-tools-version: 6.0
import PackageDescription
import Foundation

let generation = ProcessInfo.processInfo.environment["NXRT_CHECK_GENAI"] == "1"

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
        .product(name: "NXRTModelSource", package: "apple"),
        .product(name: "NXRTHub", package: "apple"),
      ] + (generation ? [.product(name: "NXRTGenAI", package: "apple")] : []),
      swiftSettings: [.define("CHECK_HUB"), .define("CHECK_TEXT")]
        + (generation ? [.define("CHECK_GENAI")] : []))
  ]
)
