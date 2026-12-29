import Foundation
import NXRT
import NXRTHub

let arguments = CommandLine.arguments
precondition(arguments.count == 4, "Provide SDK version, model file and pinned Hub descriptor")
precondition(Session.runtimeVersion == arguments[1], "Wrapper and native SDK versions differ")
let file = URL(fileURLWithPath: arguments[2])
let model = try await Session.load(file, diagnostics: true)
let signature = try await model.signature()
precondition(signature.inputs.map(\.name) == ["X"])
precondition(signature.outputs.map(\.name) == ["Y"])
let input = Tensor([-1, 0, 2, 3], shape: [1, 4])
for _ in 0..<2 {
  let outputs = try await model.run(["X": input], outputs: ["Y"])
  let values = try outputs["Y"]?.floats()
  precondition(values == [0, 0, 2, 3], "Unexpected ReLU result")
}
let stats = try await model.diagnostics()
await model.close()
precondition(stats.successfulRuns == 2)
let descriptor = try Data(contentsOf: URL(fileURLWithPath: arguments[3]))
let pin = try HubArtifact(descriptor: descriptor, maxBytes: 1_000_000)
precondition(pin.url.host == "huggingface.co", "Hub SDK failed to restore the pin")
print("NXRT \(Session.runtimeVersion) standalone SwiftPM inference and Hub checks passed")
