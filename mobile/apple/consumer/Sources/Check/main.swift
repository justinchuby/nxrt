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
let file = URL(fileURLWithPath: arguments[2])
func now() -> UInt64 { DispatchTime.now().uptimeNanoseconds }
let start = now()
precondition(Session.runtimeVersion == arguments[1], "Wrapper and native SDK versions differ")
let host = try HostAdmission(limit: 1)
let initialized = now()
let model = try await Session.load(file, diagnostics: true, admission: host)
let loaded = now()
let feeds = ["X": Tensor([-1, 0, 2, 3], shape: [1, 4])]
let fetches = ["Y"]
var samples: [UInt64] = []
var firstResult: UInt64 = 0
for index in 0..<12 {
  let before = now()
  let outputs = try await model.run(feeds, outputs: fetches)
  let values = try outputs["Y"]?.floats()
  let after = now()
  precondition(values == [0, 0, 2, 3], "Unexpected ReLU result")
  if index == 0 { firstResult = after - start }
  samples.append(after - before)
}
let assignment = try await model.executionRegion(at: 0)
precondition(!assignment.provider.isEmpty && assignment.device == "cpu")
let signature = try await model.signature()
precondition(signature.inputs.map(\.name) == ["X"])
precondition(signature.outputs.map(\.name) == ["Y"])
try host.setLimit(0)
do {
  _ = try await model.run(feeds, outputs: fetches)
  fatalError("A suspended host accepted another call")
} catch let error as NXRTError {
  precondition(error.message.contains("admission denied"))
}
let paused = try host.snapshot()
precondition(paused.active == 0 && paused.limit == 0)
try host.setLimit(1)
let stats = try await model.diagnostics()
await model.close()
precondition(stats.successfulRuns == 12)
let reopen = now()
let second = try await Session.load(file, diagnostics: true, admission: host)
let reloaded = now()
let again = try await second.run(feeds, outputs: fetches)["Y"]?.floats()
let completed = now()
await second.close()
precondition(again == [0, 0, 2, 3], "Unexpected reopened ReLU result")
let report: [String: Any] = [
  "initNs": initialized - start, "loadNs": loaded - initialized,
  "firstResultNs": firstResult, "runsNs": samples,
  "reloadNs": reloaded - reopen, "rerunNs": completed - reloaded,
]
let jsonReport = try JSONSerialization.data(withJSONObject: report, options: [.sortedKeys])
print("nxrtStartup=" + String(decoding: jsonReport, as: UTF8.self))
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

// Use an asymmetric red stripe to distinguish HWC, CHW and swapped axes.
let native = file.deletingLastPathComponent()
let recipe = native.deletingLastPathComponent().appendingPathComponent("catalog/mobilenet_input.onnx.textproto")
let area = 224 * 224
var rgb = Data(count: 3 * area)
for pixel in 0..<area {
  rgb[3 * pixel] = pixel % 224 < 112 ? 255 : 0
  rgb[3 * pixel + 1] = 128
}
let prepare = try await Session.load(recipe, diagnostics: true, admission: host)
let enabled = try await prepare.enableActivationMemoryPlan()
precondition(enabled)
let initial = try await prepare.diagnostics()
precondition(initial.plannedActivationBytes == nil && initial.successfulRuns == 0)
let prepared = try await prepare.run(["rgb": Tensor(dataType: 2, shape: [1, 224, 224, 3], bytes: rgb)],
                                     outputs: ["input"])
let plan = try await prepare.diagnostics()
await prepare.close()
guard let bytes = plan.plannedActivationBytes, bytes > 0, plan.successfulRuns == 1 else {
  fatalError("Missing activation estimate for RGB preprocessing")
}
print("NXRT image activation estimate · \(bytes) bytes")
guard let image = prepared["input"], image.shape == [1, 3, 224, 224] else {
  fatalError("Expected NCHW MobileNet input")
}
let pixels = try image.floats()
precondition(pixels[111] > 2 && pixels[112] < -2 && pixels[224] > 2)
let pool = try await Session.load(native.appendingPathComponent("image_mean.onnx.textproto"), admission: host)
let means = try await pool.run(prepared, outputs: ["means"])["means"]?.floats()
await pool.close()
let expected: [Float] = [(0.5 - 0.485) / 0.229, (128 / 255.0 - 0.456) / 0.224, -0.406 / 0.225]
precondition(means?.count == 3 && zip(means ?? [], expected).allSatisfy { abs($0 - $1) < 0.002 })
print("NXRT image handoff passed")

let integers = try await Session.load(file.deletingLastPathComponent().appendingPathComponent("integers.onnx.textproto"))
let index = try Tensor(int32: [Int32.min], shape: [])
for ids: [Int64] in [[Int64.min, -1, 0, Int64.max], []] {
  let tokens = try Tensor(int64: ids, shape: [Int64(ids.count)])
  let outputs = try await integers.run(["ids": tokens, "index": index], outputs: ["tokens", "position"])
  let roundtrip = try outputs["tokens"]?.int64s()
  let scalar = try outputs["position"]?.int32s()
  precondition(roundtrip == ids && scalar == [Int32.min] && outputs["position"]?.shape == [])
}
await integers.close()
for shape: [Int64] in [[0], [-1], [2], [Int64.max, Int64.max]] {
  precondition((try? Tensor(int64: [1], shape: shape)) == nil)
}
precondition((try? index.int64s()) == nil)
precondition((try? Tensor(dataType: 6, shape: [], bytes: Data([1])).int32s()) == nil)
precondition((try? Tensor([1], shape: [2]).floats()) == nil)
print("NXRT integer tensors passed")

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
let events = try await GenerationModel.withModel(package) { decoder in
  var result: [GenerationEvent] = []
  for try await event in decoder.generate("user hello assistant", maxNewTokens: 3) {
    result.append(event)
  }
  var chat: [GenerationEvent] = []
  for try await event in decoder.chat([.init(.user, "hello")], maxNewTokens: 3) {
    chat.append(event)
  }
  precondition(chat == result)
  return result
}
precondition(events == [.token(id: 4, text: "reply"), .token(id: 5, text: ""), .finished(.eos)])
let conversation = file.deletingLastPathComponent().appendingPathComponent("chat.nxrtpackage")
try await GenerationModel.withModel(conversation) { decoder in
  let first = ChatMessage(.user, "hello")
  let next = ChatMessage(.user, "hello hello")
  for (history, expected) in [([first], "reply"),
                              ([first, ChatMessage(.assistant, "reply"), next], "reply"),
                              ([next], "reply reply")] {
    var result = ""
    var terminal: GenerationEvent?
    for try await event in decoder.chat(history, maxNewTokens: 4) {
      if case .token(_, let text) = event { result += text }
      terminal = event
    }
    precondition(result == expected && terminal == .finished(.eos))
  }
}
print("NXRT packaged generation passed")
#endif
