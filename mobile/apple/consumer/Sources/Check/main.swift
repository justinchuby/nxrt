import Foundation
import NXRT
#if CHECK_WORKFLOW
import NXRTWorkflow
#endif
#if CHECK_HUB
import NXRTHub
import NXRTModelSource
#endif
#if CHECK_TEXT
import NXRTText
#endif

let arguments = CommandLine.arguments
if arguments.count == 6 && arguments[1] == "--replay" {
  let seconds = Int(arguments[4])
  guard let seconds, (0...30).contains(seconds) else { fatalError("Invalid sustained window") }
  let config = arguments[2].split(separator: "-")
  struct ReplayCase: Decodable {
    let recipe, input, output: String
    let shape, outputShape: [Int64]
    let expected: [Float]
    let tolerance: Float
  }
  let data = try Data(contentsOf: URL(fileURLWithPath: arguments[5]))
  let fixture = try JSONDecoder().decode(ReplayCase.self, from: data)
  precondition([3, 4].contains(config.count) && ["auto", "cpu"].contains(String(config[0])))
  let key = config.count == 4 ? String(config[3]) : "external"
  precondition(fixture.recipe == key + "-zero-v1")
  let limit = Int(config[1])!
  let admission = try ConcurrencyLimiter(limit: UInt32(config[2])!)
  let file = URL(fileURLWithPath: arguments[3])
  let zeros = [Float](repeating: 0, count: Int(fixture.shape.reduce(1, *)))
  let inputs = [fixture.input: Tensor(zeros, shape: fixture.shape)]
  let output = fixture.output
  let expected = fixture.expected
  let cpu = PlacementPolicy.require(.cpu)
  let candidate: PlacementPolicy = config[0] == "auto" ? .automatic : cpu
  var runs = [("candidate", candidate), ("reference", cpu)]
  if seconds > 0 { runs.append(("sustained", candidate)) }
  for (role, policy) in runs {
    let session = try await Session.load(file, diagnostics: true, maxLoadBytes: limit,
                                         placement: policy, admission: admission)
    let evidence = try await session.preparationReport()
    @MainActor func checkedRun() async throws -> Int64 {
      let y = try await session.run(inputs, outputs: [output])[output]!
      let values = try y.floats()
      precondition(y.shape == fixture.outputShape && values.count == expected.count)
      precondition(zip(values, expected).allSatisfy { abs($0 - $1) <= fixture.tolerance })
      let stats = try await session.diagnostics()
      return stats.lastRunNanoseconds!
    }
    var samples: [Int64] = []
    for _ in 0..<5 { samples.append(try await checkedRun()) }
    if role == "sustained" {
      let process = ProcessInfo.processInfo
      func conditions() -> [String: Any] {
        var sample: [String: Any] = ["lowPower": process.isLowPowerModeEnabled]
        switch process.thermalState {
        case .nominal: sample["thermal"] = "nominal"
        case .fair: sample["thermal"] = "fair"
        case .serious: sample["thermal"] = "serious"
        case .critical: sample["thermal"] = "critical"
        @unknown default: sample["thermal"] = "unavailable"
        }
        var info = mach_task_basic_info_data_t()
        let capacity = MemoryLayout<mach_task_basic_info_data_t>.size / MemoryLayout<integer_t>.size
        var size = mach_msg_type_number_t(capacity)
        let status = withUnsafeMutablePointer(to: &info) { pointer in
          pointer.withMemoryRebound(to: integer_t.self, capacity: capacity) {
            task_info(mach_task_self_, task_flavor_t(MACH_TASK_BASIC_INFO), $0, &size)
          }
        }
        if status == KERN_SUCCESS, size == capacity, info.resident_size > 0 {
          sample["rss"] = info.resident_size
        }
        return sample
      }
      var windows = [[String: Any]]()
      let before = conditions()
      var endpoint = before
      for _ in 0..<10 {
        if endpoint["thermal"] as? String == "critical" { break }
        let start = DispatchTime.now().uptimeNanoseconds
        var elapsed: UInt64 = 0
        var count = 0
        var mean = 0.0
        var m2 = 0.0
        repeat {
          let ns = Double(try await checkedRun())
          count += 1
          let delta = ns - mean
          mean += delta / Double(count)
          m2 += delta * (ns - mean)
          elapsed = DispatchTime.now().uptimeNanoseconds - start
        } while elapsed < UInt64(seconds) * 1_000_000_000
        endpoint = conditions()
        windows.append(["elapsedNs": elapsed, "checked": count, "meanNs": mean,
                        "stdDevNs": sqrt(m2 / Double(count)), "after": endpoint])
      }
      #if targetEnvironment(simulator)
      let environment = "simulator"
      #else
      let environment = "unknown"
      #endif
      let record: [String: Any] = [
        "schema": "nxrt.sustained.v1", "environment": environment, "os": process.operatingSystemVersionString,
        "before": before, "windows": windows, "config": arguments[2], "windowSeconds": seconds,
        "recipe": fixture.recipe,
        "runtime": Session.runtimeVersion, "route": evidence.routeSummary,
      ]
      let data = try JSONSerialization.data(withJSONObject: record, options: [.sortedKeys])
      print("nxrtSustained=" + String(decoding: data, as: UTF8.self))
    }
    await session.close()
    let warm = samples.dropFirst().sorted()
    print("NXRT replay \(role) \(evidence.routeSummary) ns \(samples) warm median \(Double(warm[1] + warm[2]) / 2)")
  }
  print("NXRT replay passed")
  exit(0)
}
#if CHECK_HUB
// The second process receives only the installation directory.
if arguments.count >= 3 && arguments[1] == "--package" {
  let directory = URL(fileURLWithPath: arguments[2], isDirectory: true)
  let budget: UInt64 = 65536
  let installing = arguments.count == 5
  if installing {
    let fixtures = URL(fileURLWithPath: arguments[3], isDirectory: true)
    let name = arguments[4]
    precondition(["external", "chat", "generation", "completion", "dual"].contains(name))
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
    let data = try Data(contentsOf: fixtures.appendingPathComponent(name + ".pin.json"))
    let pin = try HubArtifact(descriptor: data, maxBytes: budget)
    let source = LocalFileSource(fixtures.appendingPathComponent(name + ".nxrtpackage"))
    let installer = HubInstaller(directory: directory) { _ in source }
    _ = try await installer.install(pin, budget: budget)
  } else {
    precondition(arguments.count == 3)
  }
  let roots = try await ModelStore.shared.roots(in: directory)
  precondition(roots.count == 1)
  let mode = try await HubSelection.withInstalled(in: roots[0], maxBytes: budget) { files in
    precondition(files.count == 1)
    #if CHECK_WORKFLOW
    let choices = try await Model.withInspected(files[0]) { $0.generationChoices }
    precondition(!choices.isEmpty && Set(choices.map(\.chat)).count == choices.count,
                 "Expected at most one of each generation interface")
    for choice in choices {
      // Preparation consumes one inspection. Rebind each detached choice under the same lease.
      try await Model.withInspected(files[0]) { owner in
        let generator = try await owner.prepareGeneration(choice)
        let input: GenerationModel.Input = choice.chat
          ? .chat([.init(.user, "hello")], options: ChatOptions(maxRenderedBytes: 65536, maxOperations: 1000000))
          : .text("user hello hello assistant")
        try await generator.withGeneration(input, maxNewTokens: 3, queueItems: 1) { events in
          var reply = [TokenEvent]()
          for try await event in events { reply.append(event) }
          let ids: [UInt32] = choice.chat ? [4, 5] : [4, 4, 5]
          let rows = choice.chat ? [3, 4] : [4, 5, 6]
          precondition(reply.map(\.token) == ids && reply.last?.stopped == true &&
                       reply.last?.text == (choice.chat ? "reply" : "reply reply") &&
                       reply.map(\.consumed) == rows && reply.map(\.feedbackBytes) == rows.map { $0 * 4 },
                       "Unexpected installed generation response for \(choice.name)")
        }
      }
    }
    return choices.count == 2 ? "dual" : (choices[0].chat ? "chat" : "completion")
    #else
    let session = try await Session.load(files[0])
    let outputs = try await session.run(["X": Tensor([0], shape: [1])], outputs: ["Y"])
    let values = try outputs["Y"]?.floats()
    precondition(values == [2])
    await session.close()
    return "external"
    #endif
  }
  print("NXRT mode " + mode)
  if !installing {
    try await ModelStore.shared.remove(roots[0])
    precondition(!FileManager.default.fileExists(atPath: roots[0].path))
  }
  print(installing ? "NXRT package installed" : "NXRT package reopened")
  exit(0)
}
#endif
precondition(arguments.count == 4, "Provide SDK version, model file and pinned Hub descriptor")
let file = URL(fileURLWithPath: arguments[2])
func now() -> UInt64 { DispatchTime.now().uptimeNanoseconds }
let start = now()
precondition(Session.runtimeVersion == arguments[1], "Wrapper and native SDK versions differ")
let host = try ConcurrencyLimiter(limit: 1)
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
// Keep startup independent of this paired warm-call experiment.
@MainActor
func diagnosticsComparison() async throws -> [String: Any] {
  let plain = try await Session.load(file, admission: host)
  let timed = try await Session.load(file, diagnostics: true, admission: host)
  let batchSize = 32
  func batch(_ session: Session) async throws -> UInt64 {
    let start = now()
    for _ in 0..<batchSize {
      let values = try await session.run(feeds, outputs: fetches)["Y"]?.floats()
      precondition(values == [0, 0, 2, 3], "Unexpected ReLU result in diagnostics comparison")
    }
    return now() - start
  }
  for session in [plain, timed] {
    let region = try await session.executionRegion(at: 0)
    precondition(region.device == "cpu")
    _ = try await batch(session)
  }
  var off: [UInt64] = []
  var on: [UInt64] = []
  for pair in 0..<12 {
    if pair.isMultiple(of: 2) {
      off.append(try await batch(plain))
      on.append(try await batch(timed))
    } else {
      on.append(try await batch(timed))
      off.append(try await batch(plain))
    }
  }
  do {
    _ = try await plain.diagnostics()
    fatalError("Default session recorded diagnostics")
  } catch let error as NXRTError {
    precondition(error.message.contains("diagnostics disabled"))
  }
  let snapshot = try await timed.diagnostics()
  precondition(snapshot.successfulRuns == Int64((on.count + 1) * batchSize))
  await plain.close()
  await timed.close()
  return ["batchSize": batchSize, "offNs": off, "onNs": on]
}

let comparison = try await diagnosticsComparison()
let report: [String: Any] = [
  "diagnostics": comparison,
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
let selection = try HubSelection(pin, maxBytes: 1_000_000)
let restored = try HubSelection(descriptor: selection.descriptor, maxBytes: 1_000_000)
precondition(restored.files.first?.url == pin.url)
print("NXRT Hub pin passed")

func checkStore(_ input: URL) async throws {
  let library = URL.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
  let stage = library.appendingPathComponent("staging", isDirectory: true)
  try FileManager.default.createDirectory(at: stage, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: library) }
  let source: any ModelSource = LocalFileSource(input)
  let copy = try await source.stage(in: stage, policy: StagingPolicy(maxBytes: 65536))
  let name = "graph.onnx.textproto"
  try FileManager.default.moveItem(at: copy, to: stage.appendingPathComponent(name))
  let store = ModelStore.shared
  try await store.setLimit(65536, in: library)
  let root = try await store.publish(stage)
  let alias = library.appendingPathComponent("ModelLab-" + root.lastPathComponent.dropFirst(9).lowercased())
  let same = FileManager.default.fileExists(atPath: alias.path)
  let values = try await store.withLease(root) {
    try await store.withLease(same ? alias : root) {
      try await store.remove(same ? alias : root)
    }
    let listed = try await store.roots(in: library)
    let retired = try await store.budget(library)
    precondition(listed.isEmpty && retired.charged > 0)
    let session = try await Session.load(root.appendingPathComponent(name))
    let result = try await session.run(["X": Tensor([-1, 0, 2, 3], shape: [1, 4])], outputs: ["Y"])
    await session.close()
    return try result["Y"]?.floats()
  }
  let budget = try await store.budget(library)
  precondition(values == [0, 0, 2, 3] && budget.charged == 0)
}
try await checkStore(file)
print("NXRT offline model store passed")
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

// The owner authorizes handoff. Each matrix cell starts a fresh request.
@MainActor
func historyTrace(from source: URL, to destination: URL) async throws -> [Data] {
  let owners = ["history": try StateOwner(.kvCache(capacity: 2))]
  let shape: [Int64] = [1, 1, 1, 2]
  let x = ["x": Tensor([2, 4], shape: shape)]
  let zero = ["x": Tensor([0, 0], shape: shape)]
  let producer = try await InvocationSession.load(source, owners: owners, admission: host)
  let empty = try await producer.empty("history")
  let first = try await producer.invoke(x, states: ["history": empty], outputs: ["y"], successors: ["next"])
  guard let prefix = first.states["next"] else { fatalError("Missing KV successor") }
  await producer.close()

  let consumer = try await InvocationSession.load(destination, owners: owners, admission: host)
  let history = ["history": prefix]
  let branch = try await consumer.invoke(zero, states: history, outputs: ["y"], successors: [])
  let fresh = try await consumer.empty("history")
  let isolated = try await consumer.invoke(zero, states: ["history": fresh], outputs: ["y"], successors: [])
  let retry = try await consumer.invoke(x, states: history, outputs: ["y"], successors: [])
  await consumer.close()

  // Retain only the committed prefix across eviction. A denied update must
  // leave room for the one remaining row on every subsequent retry.
  for cycle in 0..<8 {
    let session = try await InvocationSession.load(destination, owners: owners, admission: host)
    let input = cycle.isMultiple(of: 2) ? zero : x
    let reference = cycle.isMultiple(of: 2) ? branch : retry
    try host.setLimit(0)
    do {
      _ = try await session.invoke(input, states: history, outputs: ["y"], successors: ["next"])
      fatalError("Suspended invocation unexpectedly committed")
    } catch let error as NXRTError {
      precondition(error.message.contains("admission denied"))
    }
    await session.close()
    let stopped = try host.snapshot()
    precondition(stopped.limit == 0 && stopped.active == 0)
    try host.setLimit(1)
    let replacement = try await InvocationSession.load(destination, owners: owners, admission: host)
    let resumed = try await replacement.invoke(input, states: history, outputs: ["y"], successors: ["next"])
    await replacement.close()
    precondition(resumed.states["next"] != nil)
    precondition(resumed.tensors["y"]?.bytes == reference.tensors["y"]?.bytes)
    let drained = try host.snapshot()
    precondition(drained.limit == 1 && drained.active == 0)
  }

  let expected: [[Float]] = [[2, 4], [1, 2], [0, 0], [2, 4]]
  return try zip([first, branch, isolated, retry], expected).map { result, values in
    guard let tensor = result.tensors["y"] else { fatalError("Missing attention output") }
    let actual = try tensor.floats()
    precondition(tensor.shape == shape && actual == values, "Unexpected KV handoff result")
    return tensor.bytes
  }
}

let direct = file.deletingLastPathComponent().appendingPathComponent("history.onnx.textproto")
let packaged = file.deletingLastPathComponent().appendingPathComponent("history.nxrtpackage")
let baseline = try await historyTrace(from: direct, to: direct)
for (source, destination) in [(direct, packaged), (packaged, direct), (packaged, packaged)] {
  let trace = try await historyTrace(from: source, to: destination)
  precondition(trace == baseline, "Direct and packaged KV handoffs differ")
}
print("NXRT state handoff passed")

#if CHECK_WORKFLOW

// Run the same graph through the public metadata contract of the packaged SDK.
do {
  let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
  defer { try? FileManager.default.removeItem(at: root) }
  let metadata = file.deletingLastPathComponent().appendingPathComponent("tests/workflow/inference_metadata.json")
  try FileManager.default.copyItem(at: metadata, to: root.appendingPathComponent("inference_metadata.json"))
  try FileManager.default.copyItem(at: file, to: root.appendingPathComponent("model.onnx.textproto"))
  let workflow = try await Workflow.load(root)
  let input = feeds["X"]!
  do {
    do {
      _ = try await workflow.run(["X": input], outputs: ["scores"])
      preconditionFailure("Workflow accepted a raw graph port")
    } catch is NXRTError {}
    for pass in 0...1 {
      if pass == 1 { try await workflow.reset() }
      let outputs = try await workflow.run(["pixels": input], outputs: ["scores"])
      let scores = try outputs["scores"]?.floats()
      precondition(scores == [0, 0, 2, 3])
    }
  } catch {
    await workflow.close()
    throw error
  }
  await workflow.close()
  do {
    try await workflow.reset()
    preconditionFailure("Closed workflow accepted reset")
  } catch is NXRTError {}
  print("NXRT workflow verified")
}

let package = file.deletingLastPathComponent().appendingPathComponent("generation.nxrtpackage")
let events = try await Model.withDecoder(package) { decoder in
  var result: [GenerationEvent] = []
  for try await event in decoder.generate("user hello assistant", maxNewTokens: 3) {
    result.append(event)
  }
  var chat: [GenerationEvent] = []
  for try await event in decoder.chat([.init(.user, "hello")], maxNewTokens: 3) {
    chat.append(event)
  }
  precondition(chat == result)
  for count in 0...2 {
    let sequence = decoder.generate("user hello assistant", maxNewTokens: 3)
    let iterator = sequence.makeAsyncIterator()
    for expected in result.prefix(count) {
      let token = try await iterator.next()
      precondition(token == expected)
    }
    await iterator.cancelAndWait()
    var retry: [GenerationEvent] = []
    for try await event in sequence { retry.append(event) }
    precondition(retry == result)
  }
  return result
}
precondition(events == [.token(id: 4, text: "reply"), .token(id: 5, text: ""), .finished(.eos)])
let conversation = file.deletingLastPathComponent().appendingPathComponent("chat.nxrtpackage")
try await Model.withDecoder(conversation) { decoder in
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
let stagedDecoder = native.appendingPathComponent("tiny-llm")
let localDecoder = native.appendingPathComponent("../../tests/fixtures/tiny-llm").standardizedFileURL
let decoderRoot = FileManager.default.fileExists(atPath: stagedDecoder.path) ? stagedDecoder : localDecoder
try await Model.withDecoder(decoderRoot) { decoder in
  let sequence = decoder.generate("a", maxNewTokens: 3)
  let paused = sequence.makeAsyncIterator()
  let first = try await paused.next()
  do {
    _ = try await sequence.makeAsyncIterator().next()
    preconditionFailure("Concurrent decoder turn accepted")
  } catch is NXRTError {}
  await paused.cancelAndWait()
  var retry: [GenerationEvent] = []
  for try await event in sequence { retry.append(event) }
  precondition(retry.count == 4 && retry.first == first && retry.last == .finished(.maxTokens))
  for try await _ in sequence { break }
  let active = sequence.makeAsyncIterator()
  let token = try await active.next()
  precondition(token == first)
  async let one: Void = decoder.close()
  async let two: Void = decoder.close()
  _ = await (one, two)
  do {
    _ = try await active.next()
    preconditionFailure("Closed decoder returned another event")
  } catch is CancellationError {}
}
print("NXRT packaged generation passed")
#endif

#if CHECK_WORKFLOW

func checkInspectedTensors(_ catalog: URL) async throws {
  let root = URL.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  let fm = FileManager.default
  try fm.createDirectory(at: root, withIntermediateDirectories: false)
  defer { try? fm.removeItem(at: root) }
  try fm.copyItem(at: catalog.appendingPathComponent("workflows/normalize/inference_metadata.json"),
                  to: root.appendingPathComponent("inference_metadata.json"))
  try fm.copyItem(at: catalog.appendingPathComponent("mobilenet_input.onnx.textproto"),
                  to: root.appendingPathComponent("model.onnx.textproto"))
  try await Model.withInspected(root, placement: .require(.webGPU)) { strict in
    let report = strict.workflowReport
    precondition(report.inputInterfaces.isEmpty)
    precondition(report.summary.contains("Unavailable · execution.device"))
    precondition(!report.summary.contains("Planned ·"))
  }
  try await Model.withInspected(root, placement: .prefer(.webGPU)) { inspected in
    let report = inspected.workflowReport
    precondition(report.inputInterfaces.count == 1)
    precondition(report.summary.contains("Planned · cpu_ep · cpu:0 · execution untested"))
    precondition(report.summary.contains("Declared I/O · 752640 B"))
    precondition(report.summary.contains("Fallback · "))
    let execution = report.inputInterfaces[0].execution
    precondition(execution.device == "cpu:0" && execution.fallback != nil)
    precondition(execution.workflowIOBytes == 224 * 224 * 3 * 5)
    precondition(inspected.speech == nil && inspected.descriptors.map(\.contract) == ["nxrt.tensor"])
    let prepared = try await inspected.prepareTensors()
    let plane = 224 * 224
    let mean: [Float] = [0.485, 0.456, 0.406]
    let std: [Float] = [0.229, 0.224, 0.225]
    for pixel: UInt8 in [0, 255] {
      let rgb = Tensor(dataType: 2, shape: [1, 224, 224, 3], bytes: Data(repeating: pixel, count: plane * 3))
      let outputs = try await prepared.run(["rgb": rgb], outputs: ["input"])
      guard let input = outputs["input"] else { fatalError("Missing normalized tensor") }
      precondition(input.shape == [1, 3, 224, 224])
      let values = try input.floats()
      for channel in 0..<3 {
        let expected = (Float(pixel) / 255 - mean[channel]) / std[channel]
        precondition(values[(channel * plane)..<((channel + 1) * plane)].allSatisfy { abs($0 - expected) < 1e-5 })
      }
    }
  }
}
try await checkInspectedTensors(URL(fileURLWithPath: arguments[3]).deletingLastPathComponent())
print("NXRT inspected tensors passed")

func checkProjection(_ native: URL) async throws {
  let root = URL.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  let fm = FileManager.default
  try fm.createDirectory(at: root, withIntermediateDirectories: false)
  defer { try? fm.removeItem(at: root) }
  try fm.copyItem(at: native.appendingPathComponent("tests/projection.yaml"),
                  to: root.appendingPathComponent("inference_metadata.yaml"))
  try fm.copyItem(at: native.appendingPathComponent("relu.onnx.textproto"),
                  to: root.appendingPathComponent("model.onnx.textproto"))
  let input = Tensor([-1, 2, 0, 3], shape: [1, 4])
  for (contract, arg, result) in [("nxrt.tensor", "features", "scores"),
                                  ("nxrt.projection", "sample", "confidence")] {
    let model = try await Model.inspect(root)
    guard let descriptor = model.descriptors.first(where: { $0.contract == contract }),
          let ports = descriptor.tensors, let key = ports.inputs.keys.first,
          let output = ports.outputs.keys.first else { fatalError("Missing declared tensor ports") }
    precondition(descriptor.entry == "evaluate" && descriptor.execution.workflowIOBytes == 32)
    precondition(ports.inputs.count == 1 && key == arg && ports.inputs[key]?.required == true)
    precondition(ports.inputs[key]?.shape == [.fixed(1), .fixed(4)])
    precondition(ports.outputs.count == 1 && output == result && ports.outputs[output]?.dtype == "float32")
    let prepared = try await model.prepareTensors(
      entry: contract == "nxrt.tensor" ? nil : descriptor.entry, contract: contract, version: descriptor.version)
    do {
      _ = try await prepared.run(["X": input], outputs: [output])
      preconditionFailure("Private graph input accepted")
    } catch is NXRTError {}
    if contract == "nxrt.tensor" {
      let direct = try await prepared.run([key: input], outputs: [output])[output]?.floats()
      guard let view = model.descriptors.first(where: { $0.contract == "nxrt.projection" }),
            let projection = view.entry, let alias = view.tensors?.inputs.keys.first,
            let requested = view.tensors?.outputs.keys.first else { fatalError("Missing projection") }
      do {
        _ = try await prepared.run([key: input], outputs: [requested], projection: projection)
        preconditionFailure("Projection accepted the original port")
      } catch is NXRTError {}
      let projected = try await prepared.run([alias: input], outputs: [requested], projection: projection)
      let mapped = try projected[requested]?.floats()
      precondition(mapped == direct && mapped == [0, 2, 0, 3])
      print("NXRT reused prepared program for projection")
    }
    let values = try await prepared.run([key: input], outputs: [output])[output]?.floats()
    precondition(values == [0, 2, 0, 3])
    await model.close()
  }
}
try await checkProjection(file.deletingLastPathComponent())
print("NXRT v3 program and projection passed")

func checkGeneration(_ assets: URL) async throws {
  let archive = assets.deletingLastPathComponent().appendingPathComponent("generation.nxrtpackage")
  let data = try Data(contentsOf: archive)
  let preview = try PackagePreview(tail: data, totalBytes: UInt64(data.count))
  precondition(!preview.hasManifest && preview.metadataDocuments == 1 && preview.declaredBytes > 0)
  do {
    _ = try PackagePreview(tail: data, totalBytes: UInt64(data.count + 1))
    preconditionFailure("Accepted an inconsistent directory offset")
  } catch let error as NXRTError { precondition(error.code != nil) }
  try await Model.checkTextGeneration(archive)
  let root = URL.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  let fm = FileManager.default
  try fm.createDirectory(at: root, withIntermediateDirectories: false)
  defer { try? fm.removeItem(at: root) }
  for name in ["inference_metadata.yaml", "dialog.jinja", "head.onnx.textproto", "text.json"] {
    try fm.copyItem(at: assets.appendingPathComponent("generation/" + name), to: root.appendingPathComponent(name))
  }
  try await Model.checkTextGeneration(root)
  let admission = try ConcurrencyLimiter(limit: 1)
  let model = try await Model.inspect(root, admission: admission)
  guard let (key, view) = model.descriptors.first?.generation.first else { fatalError("Missing generation view") }
  precondition(view.chat == true && key == "reply" && view.status == "needs_preparation" && view.maxRows == 16)
  precondition(view.inputRows == 3 && view.vocabSize == 3 && view.stopIDs == [])
  let prepared = try await model.prepareTensors()
  func logits() async throws -> [Float]? {
    let ids = try Tensor(int64: [0], shape: [1, 1])
    return try await prepared.run(["ids": ids], outputs: ["logits"])["logits"]?.floats()
  }
  func tokens(_ policy: String?, early: Bool = false, prompt: String = "a", limit: Int = 4) async throws -> [UInt32] {
    try await prepared.withTokens(prompt, interface: key, maxPromptTokens: 1, maxNewTokens: limit,
                                  samplingJSON: policy, queueItems: 1) { events in
      var result = [UInt32]()
      for try await event in events {
        precondition(event.text == nil && !event.stopped && event.consumed == result.count + 1)
        result.append(event.token)
        if early { break }
      }
      return result
    }
  }
  let before = try await logits()
  precondition(before == [0, 1, 0])
  let empty = try await tokens(nil, limit: 0)
  precondition(empty.isEmpty)
  do {
    _ = try await tokens(nil, limit: -1)
    preconditionFailure("Negative generation limit accepted")
  } catch is NXRTError {}
  let cancelled = try await tokens(nil, early: true)
  precondition(cancelled == [1])
  do {
    _ = try await tokens(nil, prompt: "a k")
    preconditionFailure("Oversized prompt accepted")
  } catch is NXRTError {}
  let policy = #"{"select":"categorical","seed":42,"stages":[{"top_k":3},{"temperature":4.0}]}"#
  let draw = try await tokens(policy)
  let rendered = try await prepared.withTokens("a", interface: key, maxPromptTokens: 1, maxNewTokens: 4,
                                                samplingJSON: policy, queueItems: 1, rendering: .generated) { events in
    var snapshots = [String]()
    for try await event in events {
      precondition(event.token == draw[snapshots.count])
      guard let text = event.text else { fatalError("Missing generated text") }
      snapshots.append(text)
    }
    return snapshots
  }
  precondition(rendered == ["a", "a k", "a k a", "a k a k"])
  let story = try await prepared.withTokens("a", interface: key, maxPromptTokens: 1, maxNewTokens: 4,
                                             samplingJSON: policy, queueItems: 1, rendering: .withPrompt) { events in
    var snapshots = [String]()
    for try await event in events {
      precondition(event.changed && event.feedbackBytes == 0 && event.elapsed >= .zero)
      guard let text = event.text else { fatalError("Missing story snapshot") }
      snapshots.append(text)
    }
    return snapshots
  }
  precondition(story == rendered.map { "a " + $0 })
  let history = [ChatMessage(.user, "a"), .init(.assistant, "k"), .init(.user, "a")]
  func chat(_ options: ChatOptions, ceiling: Int = 5) async throws -> [String] {
    try await prepared.withChat(history, interface: key, options: options, maxPromptTokens: ceiling,
                                maxNewTokens: 4, samplingJSON: policy, queueItems: 1) { events in
      var texts = [String]()
      for try await event in events {
        precondition(event.consumed == texts.count + ceiling && event.token == draw[texts.count])
        guard let text = event.text else { fatalError("Missing chat text") }
        texts.append(text)
      }
      return texts
    }
  }
  let options = ChatOptions(maxRenderedBytes: 128, maxOperations: 4096)
  for (limits, ceiling) in [(ChatOptions(maxRenderedBytes: 1, maxOperations: 4096), 4),
                             (ChatOptions(maxRenderedBytes: 128, maxOperations: 1), 4),
                             (options, 3)] {
    do {
      _ = try await chat(limits, ceiling: ceiling)
      preconditionFailure("Chat limit ignored")
    } catch is NXRTError {}
  }
  let conversation = try await chat(options, ceiling: 4)
  let tools = try await chat(ChatOptions(maxRenderedBytes: 128, maxOperations: 4096, toolsJSON: #"[{"name":"a"}]"#))
  precondition(conversation == rendered && tools == rendered)
  do {
    _ = try await tokens(#"{"select":"greedy","stages":[{"top_k":2}]}"#)
    preconditionFailure("Invalid sampling policy accepted")
  } catch is NXRTError {}
  let replay = try await tokens(policy)
  let greedy = try await tokens(nil)
  let after = try await logits()
  precondition(draw == [0, 1, 0, 1] && replay == draw && greedy == [1, 1, 1, 1] && after == before)
  await model.close()
  let driver = "pkg.nxrt.text.generate@1"
  do {
    let invalid = try await Model.inspect(root, disabledDrivers: ["missing-revision"])
    await invalid.close()
    preconditionFailure("Invalid driver accepted")
  } catch let error as NXRTError {
    precondition(error.message.contains("missing-revision"))
  }
  let restricted = try await Model.inspect(root, disabledDrivers: [driver, "example.other@2"])
  let disabled = restricted.descriptors.first?.generation[key]
  precondition(disabled?.status == "unavailable" && disabled?.reason?.contains(driver) == true)
  let report = restricted.workflowReport
  precondition(report.inputInterfaces.contains { $0.tensors != nil })
  precondition(report.summary.contains(driver) && report.summary.contains(key + " · "))
  let direct = try await restricted.prepareTensors()
  let input = try Tensor(int64: [0], shape: [1, 1])
  let raw = try await direct.run(["ids": input], outputs: ["logits"])
  do {
    try await direct.withTokens("a", interface: key, maxPromptTokens: 1, maxNewTokens: 4) { _ in
      preconditionFailure("Disabled generation started")
    }
  } catch let error as NXRTError {
    precondition(error.message.contains(driver) && error.message.contains(key))
  }
  let projected = try await direct.run(["tokens": input], outputs: ["scores"], projection: "raw")
  let scores = try projected["scores"]?.floats()
  let original = try raw["logits"]?.floats()
  precondition(scores == before && original == before)
  await restricted.close()

  let declaration = root.appendingPathComponent("inference_metadata.yaml")
  let required = try String(contentsOf: declaration, encoding: .utf8)
    .replacingOccurrences(of: "    contract:", with: "    requirement: required\n    contract:")
  try required.write(to: declaration, atomically: true, encoding: .utf8)
  let blocked = try await Model.inspect(root, disabledDrivers: [driver])
  precondition(blocked.descriptors.count == 2 && blocked.descriptors.allSatisfy {
    $0.availability.status == "unavailable" && $0.availability.reason?.contains(driver) == true
  })
  do {
    _ = try await blocked.prepareTensors()
    preconditionFailure("Prepared without a required driver")
  } catch is NXRTError {}
  await blocked.close()
  try fm.removeItem(at: root.appendingPathComponent("dialog.jinja"))
  do {
    try await Model.checkTextGeneration(root)
    preconditionFailure("Accepted a missing chat template")
  } catch let error as NXRTError {
    precondition(error.code != nil && error.message.contains("dialog.jinja"))
  }
  print("NXRT v3 resident generation passed", draw)
}
try await checkGeneration(file.deletingLastPathComponent().appendingPathComponent("tests"))
if let path = ProcessInfo.processInfo.environment["NXRT_PCM_CTC"] {
  let directory = URL(fileURLWithPath: path)
  let bytes = try Data(contentsOf: directory.appendingPathComponent("audio.f32"))
  let model = try await Model.inspect(directory, maxLoadBytes: 30_000_000)
  precondition(model.descriptors.contains { $0.entry == "ctc" && $0.contract == "pkg.nxrt.speech.ctc" })
  let recognizer = try await model.prepareCTC()
  let clip = Tensor(dataType: 1, shape: [1, Int64(bytes.count / 4)], bytes: bytes)
  let text = try await recognizer.transcribe(clip, sampleRate: 16_000)
  precondition(text == "where is my brother now")
  await model.close()
  print("NXRT PCM CTC passed")
}
if let path = ProcessInfo.processInfo.environment["NXRT_TINY_STORIES"] {
  let model = try await Model.inspect(URL(fileURLWithPath: path), maxLoadBytes: 16_000_000)
  let prepared = try await model.prepareTensors()
  let story = try await prepared.withTokens("Once upon a time", interface: "generate",
                                            maxPromptTokens: 64, maxNewTokens: 32, rendering: .withPrompt) { events in
    var count = 0
    var text = ""
    for try await event in events {
      precondition(event.consumed == 4 + count && event.feedbackBytes == event.consumed * 4096)
      guard let snapshot = event.text else { fatalError("Missing TinyStories snapshot") }
      text = snapshot
      count += 1
    }
    precondition(count == 32)
    return text
  }
  await model.close()
  precondition(story.hasPrefix("Once upon a time, there was a little girl"))
  print("NXRT TinyStories passed")
}

private enum CaptureFailure: Error { case disconnected }

private func checkSourceTermination(_ stream: TensorStreamModel) async throws {
  // An input sequence may report cancellation by returning nil. That is
  // different from an active producer reaching end of input.
  for failure in [false, true] {
    let packets = AsyncThrowingStream<Tensor, Error>(unfolding: {
      if failure { throw CaptureFailure.disconnected }
      withUnsafeCurrentTask { $0?.cancel() }
      return nil
    })
    let (traces, metrics) = AsyncStream<StreamMetrics>.makeStream()
    do {
      try await stream.withOutputs(
        packets, input: "pixels", output: "scores", inputBytes: 16, outputBytes: 16,
        queueItems: 1, onMetrics: { metrics.yield($0) }
      ) { events in
        for try await _ in events { preconditionFailure("Unexpected output after source stop") }
      }
      preconditionFailure("Source cancellation was lost at end of input")
    } catch is CancellationError where !failure {
    } catch CaptureFailure.disconnected where failure {}
    try Task.checkCancellation()
    metrics.finish()
    var snapshots = 0
    for await trace in traces {
      snapshots += 1
      precondition(trace.cancellationToOutcomeNs != nil && trace.firstPublicationNs == nil)
    }
    precondition(snapshots == 1)
  }
  print("NXRT source termination passed")
}

// Cancelling a child waiting for one output must wake the native reader
// even while its enclosing scope and the packet source are still open.
func checkReaderCancellation(_ stream: TensorStreamModel) async throws {
  let (packets, source) = AsyncStream<Tensor>.makeStream()
  let (traces, metrics) = AsyncStream<StreamMetrics>.makeStream()
  try await stream.withOutputs(
    packets, input: "pixels", output: "scores", inputBytes: 16, outputBytes: 16,
    queueItems: 1, onMetrics: { metrics.yield($0) }
  ) { events in
    let (started, signal) = AsyncStream<Void>.makeStream()
    let reader = Task {
      var iterator = events.makeAsyncIterator()
      signal.finish()
      return try await iterator.next()
    }
    for await _ in started {}
    let watchdog = Task {
      try await Task.sleep(for: .seconds(3))
      source.finish()
    }
    defer { watchdog.cancel() }
    // Give the child a chance to enter the native wait. The metrics check
    // distinguishes a cancelled run from normal EOF via the watchdog.
    try await Task.sleep(for: .milliseconds(100))
    reader.cancel()
    do {
      _ = try await reader.value
      preconditionFailure("The cancelled child delivered an event or normal end")
    } catch is CancellationError {}
  }
  metrics.finish()
  var snapshots = 0
  for await trace in traces {
    snapshots += 1
    precondition(trace.cancellationToOutcomeNs != nil && trace.firstPublicationNs == nil)
  }
  precondition(snapshots == 1)
  print("NXRT child reader cancellation passed")
}

func checkClassifier(_ native: URL) async throws {
  let root = URL.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  let fm = FileManager.default
  try fm.createDirectory(at: root, withIntermediateDirectories: false)
  defer { try? fm.removeItem(at: root) }
  try fm.copyItem(at: native.appendingPathComponent("tests/classifier.json"),
                  to: root.appendingPathComponent("inference_metadata.json"))
  try fm.copyItem(at: native.appendingPathComponent("relu.onnx.textproto"),
                  to: root.appendingPathComponent("model.onnx.textproto"))
  let input = Tensor([-1, 2, 0, 3], shape: [1, 4])
  let inspected = try await Model.inspect(root)
  let stream = try await Model.inspect(root).prepareTensorStream()
  try await checkSourceTermination(stream)
  try await checkReaderCancellation(stream)
  let expected: [Float] = [0, 2, 0, 3]
  for count in [1, 3] {
    let packets = AsyncStream<Tensor> { sink in
      for _ in 0..<3 { sink.yield(input) }
      sink.finish()
    }
    let (traces, sink) = AsyncStream<StreamMetrics>.makeStream()
    let received = try await stream.withOutputs(
      packets, input: "pixels", output: "scores", inputBytes: 16, outputBytes: 16,
      queueItems: 1, onMetrics: { sink.yield($0) }
    ) { events in
      var seen = 0
      for try await result in events {
        let values = try result.floats()
        precondition(values == expected)
        seen += 1
        if count == 1 { break }
      }
      return seen
    }
    sink.finish()
    var snapshots = 0
    for await trace in traces {
      snapshots += 1
      for queue in [trace.input, trace.output] {
        precondition(queue.peakItems == 1 && queue.peakBytes == 16 && queue.accepted >= count)
      }
      precondition(trace.firstPublicationNs != nil)
      precondition((trace.cancellationToOutcomeNs != nil) == (count == 1))
      if count == 3 { precondition(trace.input.accepted == 3 && trace.output.accepted == 3) }
    }
    precondition(received == count && snapshots == 1)
  }
  await stream.close()
  let upload = try await Model.inspect(root).prepareUpload()
  for offset in [1, 2] {
    let source = AsyncStream<TensorChunk> { sink in
      sink.yield(TensorChunk(offset: 0, values: Tensor([-1, 2], shape: [2])))
      sink.yield(TensorChunk(offset: offset, values: Tensor([0, 3], shape: [2])))
      sink.finish()
    }
    do {
      let result = try await upload.upload(source, input: "pixels", outputs: ["scores"],
                                           stagingBytes: 16, inputBytes: 8, outputBytes: 16, queueItems: 1)
      let values = try result["scores"]?.floats()
      precondition(offset == 2 && values == expected)
    } catch let error as NXRTError where offset == 1 {
      precondition(error.message.contains("resume at 2"))
    }
  }
  await upload.close()
  let classifier = try await inspected.prepareClassifier()
  let ranking = try await classifier.classify(input)
  await inspected.close()
  precondition(ranking.indices == [3, 1, 0, 2])
  let reopened = try await Model.inspect(root)
  let dynamic = try await reopened.prepareTensors(contract: "pkg.nxrt.classification")
  let result = try await dynamic.run(["input": input], outputs: ["probabilities"])
  let probabilities = try result["probabilities"]?.floats()
  precondition(probabilities == ranking.probabilities)
  await reopened.close()

  let manifest = root.appendingPathComponent("inference_metadata.json")
  try Data(contentsOf: native.appendingPathComponent("tests/publications.json")).write(to: manifest)
  let owner = try await Model.inspect(root)
  precondition(owner.descriptors.first?.contract == "nxrt.publications")
  let journal = try await owner.preparePublications()
  do {
    _ = try await journal.run(["pixels": input], maxItems: 5, maxBytes: 47)
    preconditionFailure("Oversized journal committed")
  } catch {
    precondition(String(describing: error).contains("before commit"))
  }
  let rows = try await journal.run(["pixels": input], maxItems: 5, maxBytes: 48)
  await journal.close()
  precondition(rows.map { $0.kind } == [.materialized, .event, .revision, .revision])
  precondition(rows.map { $0.output } == ["scores", "pulse", "draft", "draft"])
  precondition(rows.map { $0.operation } == [.replace, .none, .append, .finalize])
  precondition(rows.allSatisfy { !$0.provisional })
  precondition(rows[1].sequence == 1 && rows[1].stream == "pulse")
  precondition(rows[2].lineage == rows[3].base && rows[3].revision == 2)
  precondition(rows[2].transaction == rows[3].transaction && rows[3].payload == nil)
  for row in rows.prefix(3) {
    let data = try row.payload?.floats()
    precondition(data == [0, 2, 0, 3])
  }
  try Data(contentsOf: native.appendingPathComponent("tests/revisions.json")).write(to: manifest)
  let revisions = try await Model.inspect(root).preparePublications()
  let trace = try await revisions.run(["pixels": input], maxItems: 2, maxBytes: 16)
  await revisions.close()
  precondition(trace.map { $0.kind } == [.revision, .revision, .commit])
  precondition(trace.map { $0.provisional } == [true, true, false])
  precondition(trace.allSatisfy { $0.transaction == trace[2].transaction })
  precondition(trace[1].operation == .finalize && trace[2].payload == nil)
  let live = try await Model.inspect(root).preparePreview()
  for proceed in [false, true] {
    let result = try await live.preview(["pixels": input], maxItems: 2, maxBytes: 16, queueBytes: 16) { row in
      precondition(row.kind == .revision && row.provisional && row.output == "draft")
      return proceed
    }
    switch result.outcome {
    case .committed: precondition(proceed)
    case .aborted(let reason, let cursors, _):
      precondition(!proceed && reason == .cancellation)
      precondition(cursors.first?.output == "draft" && cursors.first?.head == 0)
    }
  }
  await live.close()
  print("NXRT publications passed")
}
try await checkClassifier(file.deletingLastPathComponent())
print("NXRT classification passed")

#if targetEnvironment(simulator)
private enum SpeechFailure: Error { case mismatch(String) }

private struct Packets: AsyncSequence, AsyncIteratorProtocol, Sendable {
  let pcm: [Float]
  let widths: [Int]
  var offset = 0
  var packet = 0

  func makeAsyncIterator() -> Self { self }

  mutating func next() async -> [Float]? {
    guard offset < pcm.count else { return nil }
    let end = Swift.min(offset + widths[packet % widths.count], pcm.count)
    defer { offset = end; packet += 1 }
    return Array(pcm[offset..<end])
  }
}

private struct Reference: Decodable {
  struct Unit: Decodable {
    let text: String
    let start, end: UInt64
  }
  let text, stop: String
  let origin, end: UInt64
  let rate: UInt32
  let units: [Unit]
}

private func oneCaption(_ speech: SpeechModel, pcm: [Float], widths: [Int]? = nil,
                        options: SpeechModel.Options) async throws -> CaptionWindow {
  try await speech.withCaptions(Packets(pcm: pcm, widths: widths ?? [pcm.count]), options: options) { captions in
    var it = captions.makeAsyncIterator()
    guard let result = try await it.next(), try await it.next() == nil else {
      throw SpeechFailure.mismatch("Expected one complete speech window")
    }
    return result
  }
}

private func checkSpeech(_ root: URL) async throws {
  let data = try Data(contentsOf: root.appendingPathComponent("expected.json"))
  let fixture = try JSONSerialization.jsonObject(with: data) as? [String: Any]
  let model = try await Model.inspect(root.appendingPathComponent("speech.nxrtpackage"))
  do {
    guard let capability = model.speech,
          let reference = fixture?["descriptor"] as? NSDictionary,
          let contract = reference["contract"] as? String,
          let descriptors = try JSONSerialization.jsonObject(with: model.descriptorData) as? [NSDictionary],
          descriptors.filter({ $0["contract"] as? String == contract }) == [reference] else {
      throw SpeechFailure.mismatch("Speech descriptor differs from Rust")
    }
    let speech = try await model.prepareSpeech()
    for language in ["en", "zh", "ja"] {
      guard let record = fixture?[language] else { throw SpeechFailure.mismatch("Missing reference for \(language)") }
      let expected = try JSONDecoder().decode(Reference.self, from: JSONSerialization.data(withJSONObject: record))
      let bytes = try Data(contentsOf: root.appendingPathComponent(language + ".pcm"))
      let pcm = bytes.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
      var options = SpeechModel.Options(sampleRate: expected.rate, maxWindowSamples: capability.windowSamples)
      options.origin = expected.origin
      options.timing = true
      options.queueItems = 1
      options.inputBytes = bytes.count
      if language == "en" {
        var invalidRate = options
        invalidRate.sampleRate = 1
        var tooSmall = options
        tooSmall.inputBytes = 4
        for bad in [invalidRate, tooSmall] {
          do {
            _ = try await oneCaption(speech, pcm: [0, 0], options: bad)
            throw SpeechFailure.mismatch("Invalid speech request accepted")
          } catch let error as NXRTError {
            precondition(!error.message.isEmpty)
          }
        }
        let second = try await Model.inspect(root.appendingPathComponent("speech.nxrtpackage"))
        let peer = try await second.prepareSpeech()
        var other = options
        other.origin = 0
        async let peerResult = oneCaption(peer, pcm: pcm, options: other)
        let primary = try await oneCaption(speech, pcm: pcm, options: options)
        let independent = try await peerResult
        await second.close()
        await second.close()
        precondition(primary.transcript == independent.transcript && independent.coverage.lowerBound == 0)
        precondition(primary.coverage.lowerBound == options.origin)
        guard let a = primary.units?.first, let b = independent.units?.first,
              a.samples.lowerBound == b.samples.lowerBound + options.origin else {
          throw SpeechFailure.mismatch("Independent caption clocks disagree")
        }
      }
      for widths in [[16], [272], [1600], [7, 131, 10, 1001, 911, 993], [pcm.count]] {
        let window = try await oneCaption(speech, pcm: pcm, widths: widths, options: options)
        guard window.transcript.utf8.elementsEqual(expected.text.utf8),
              window.stop == .end, expected.stop == "end", window.sampleRate == expected.rate,
              window.context == expected.origin..<expected.end, window.coverage == window.context,
              let units = window.units, units.count == expected.units.count else {
          throw SpeechFailure.mismatch("Caption mismatch for \(language) with packets \(widths)")
        }
        for (unit, ref) in zip(units, expected.units) {
          guard unit.text.utf8.elementsEqual(ref.text.utf8), unit.samples == ref.start..<ref.end else {
            throw SpeechFailure.mismatch("Alignment mismatch for \(language) at \(ref.start) with packets \(widths)")
          }
        }
      }
    }
  } catch {
    await model.close()
    throw error
  }
  await model.close()
}
if let path = ProcessInfo.processInfo.environment["NXRT_SPEECH_FIXTURES"] {
  try await checkSpeech(URL(fileURLWithPath: path))
  print("NXRT speech passed")
}
#endif
#endif
