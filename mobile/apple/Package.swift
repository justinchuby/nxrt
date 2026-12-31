// swift-tools-version: 6.0
import PackageDescription
import Foundation

let package = Package(
  name: "NXRT",
  platforms: [.iOS(.v16), .macOS(.v13)],
  products: [
    .library(name: "NXRTModelSource", targets: ["NXRTModelSource"]),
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
    .target(name: "NXRTModelSource"),
    .target(name: "NXRTHub", dependencies: ["CNXRT", "NXRTModelSource"],
            linkerSettings: [.linkedFramework("Accelerate"), .linkedLibrary("c++")]),
    .target(name: "PlaygroundKit", dependencies: ["NXRT", "NXRTHub"]),
    .testTarget(name: "NXRTTests", dependencies: ["NXRT", "PlaygroundKit", "NXRTHub", "NXRTText", "NXRTModelSource"]),
  ]
)

// Resolve the products from this distribution's native inventory. No generator
// or environment variables are required when consuming an extracted package.
if FileManager.default.fileExists(
  atPath: Context.packageDirectory + "/Artifacts/CNXRT.xcframework/macos-arm64/Headers/nxrt_workflow.h"
) {
  for target in package.targets where ["PlaygroundKit", "NXRTTests"].contains(target.name) {
    target.dependencies.append("NXRTWorkflow")
    target.swiftSettings = [.define("NXRT_WORKFLOW")]
  }
  package.products.append(.library(name: "NXRTWorkflow", targets: ["NXRTWorkflow"]))
  package.targets.append(.target(name: "NXRTWorkflow", dependencies: ["NXRT", "CNXRT"]))
  package.targets.append(.testTarget(name: "NXRTWorkflowTests", dependencies: ["NXRTWorkflow", "NXRT"]))
}
if FileManager.default.fileExists(
  atPath: Context.packageDirectory + "/Artifacts/CNXRT.xcframework/macos-arm64/Headers/onnx_genai.h"
) {
  package.products.append(.library(name: "NXRTGenAI", targets: ["NXRTGenAI", "NXRTWorkflow"]))
  package.targets.append(.target(name: "NXRTGenAI", dependencies: ["NXRT", "CNXRT", "NXRTWorkflow"]))
  package.targets.append(.testTarget(name: "NXRTGenAITests", dependencies: ["NXRTGenAI", "NXRT", "NXRTWorkflow"]))
}
