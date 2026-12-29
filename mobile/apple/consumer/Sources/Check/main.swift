import Foundation
import NXRT
#if CHECK_HUB
import NXRTHub
#endif
#if CHECK_TEXT
import NXRTText
#endif

let arguments = CommandLine.arguments
precondition(arguments.count == 4, "Provide SDK version, model file and pinned Hub descriptor")
precondition(Session.runtimeVersion == arguments[1], "Wrapper and native SDK versions differ")
let file = URL(fileURLWithPath: arguments[2])
let host = try HostAdmission(limit: 1)
let model = try await Session.load(file, diagnostics: true, admission: host)
let assignment = try await model.executionRegion(at: 0)
precondition(!assignment.provider.isEmpty && assignment.device == "cpu")
let signature = try await model.signature()
precondition(signature.inputs.map(\.name) == ["X"])
precondition(signature.outputs.map(\.name) == ["Y"])
let input = Tensor([-1, 0, 2, 3], shape: [1, 4])
for _ in 0..<2 {
  let outputs = try await model.run(["X": input], outputs: ["Y"])
  let values = try outputs["Y"]?.floats()
  precondition(values == [0, 0, 2, 3], "Unexpected ReLU result")
}
try host.setLimit(0)
do {
  _ = try await model.run(["X": input], outputs: ["Y"])
  fatalError("A suspended host accepted another call")
} catch let error as NXRTError {
  precondition(error.message.contains("admission denied"))
}
let paused = try host.snapshot()
precondition(paused.active == 0 && paused.limit == 0)
try host.setLimit(1)
let stats = try await model.diagnostics()
await model.close()
precondition(stats.successfulRuns == 2)
print("NXRT standalone inference passed")
#if CHECK_HUB
let descriptor = try Data(contentsOf: URL(fileURLWithPath: arguments[3]))
let pin = try HubArtifact(descriptor: descriptor, maxBytes: 1_000_000)
precondition(pin.url.host == "huggingface.co", "Hub SDK failed to restore the pin")
print("NXRT Hub pin passed")
#endif
#if CHECK_TEXT
let json = #"{"version":"1.0","model":{"type":"WordLevel","vocab":{"[UNK]":0,"hi":1},"unk_token":"[UNK]"}}"#
let tokenizer = try Tokenizer(json: Data(json.utf8))
let ids = try tokenizer.encode("hi")
let text = try tokenizer.decode(ids)
precondition(ids == [1] && text == "hi")
print("NXRT \(Session.runtimeVersion) Text check passed")
#endif

let archive = file.deletingLastPathComponent().appendingPathComponent("external.nxrtpackage")
let add = try await Session.load(archive)
let result = try await add.run(["X": Tensor([3], shape: [1])], outputs: ["Y"])
await add.close()
let values = try result["Y"]?.floats()
precondition(values == [5], "Expected the package weight at the declared offset")

print("NXRT packaged external weight passed")

let history = file.deletingLastPathComponent().appendingPathComponent("history.nxrtpackage")
let owner = try StateOwner(.kvCache(capacity: 2))
let session = try await InvocationSession.load(history, owners: ["history": owner], admission: host)
let empty = try await session.empty("history")
let first = try await session.invoke(["x": Tensor([2, 4], shape: [1, 1, 1, 2])],
                                     states: ["history": empty], outputs: [], successors: ["next"])
guard let prefix = first.states["next"] else { fatalError("Missing KV successor") }
let next = try await session.invoke(["x": Tensor([0, 0], shape: [1, 1, 1, 2])],
                                    states: ["history": prefix], outputs: ["y"], successors: [])
await session.close()
let mean = try next.tensors["y"]?.floats()
precondition(mean == [1, 2], "Expected attention over both rows")
print("NXRT state handoff passed")

#if CHECK_GENAI
import NXRTGenAI

let package = file.deletingLastPathComponent().appendingPathComponent("generation.nxrtpackage")
let decoder = try await GenerationModel.load(package)
var events: [GenerationEvent] = []
for try await event in decoder.generate("user hello assistant", maxNewTokens: 3) {
  events.append(event)
}
await decoder.close()
precondition(events == [.token(id: 4, text: "reply"), .token(id: 5, text: ""), .finished(.eos)])
print("NXRT packaged generation passed")
#endif
