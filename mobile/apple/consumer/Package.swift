// swift-tools-version: 6.0
import PackageDescription
import Foundation

let workflow = ProcessInfo.processInfo.environment["NXRT_CHECK_WORKFLOW"] == "1"

var products: [Target.Dependency] = [
  .product(name: "NXRT", package: "apple"),
  .product(name: "NXRTText", package: "apple"),
  .product(name: "NXRTModelSource", package: "apple"),
  .product(name: "NXRTHub", package: "apple"),
]
var settings: [SwiftSetting] = [.define("CHECK_HUB"), .define("CHECK_TEXT")]
if workflow {
  settings.append(.define("CHECK_WORKFLOW"))
  products.append(.product(name: "NXRTWorkflow", package: "apple"))
}

let package = Package(
  name: "Consumer",
  platforms: [.macOS(.v13), .iOS(.v16)],
  dependencies: [.package(path: "../sdk/apple")],
  targets: [.executableTarget(name: "Check", dependencies: products, swiftSettings: settings)]
)
