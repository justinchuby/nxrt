import Foundation
import NXRT
import Testing

private let fixture = URL(fileURLWithPath: #filePath)
  .deletingLastPathComponent()
  .appendingPathComponent("../../../native/relu.onnx.textproto")
  .standardizedFileURL
private let input = Tensor([-1, 0, 2, 3], shape: [1, 4])

@Test func runAndRelease() async throws {
  let session = try await Session.load(fixture)
  let signature = try await session.signature()
  let outputs = try await session.run(["X": input], outputs: ["Y"])
  let second = try await session.run(["X": Tensor([4, -5, 6, -7], shape: [1, 4])], outputs: ["Y"])
  async let firstClose: Void = session.close()
  async let secondClose: Void = session.close()
  _ = await (firstClose, secondClose)
  #expect(signature.inputs.map(\.name) == ["X"])
  #expect(signature.outputs.map(\.name) == ["Y"])
  #expect(signature.inputs.first?.shape == [1, 4])
  #expect(signature.outputs.first?.dataType == 1)
  await #expect(throws: NXRTError.self) { try await session.signature() }
  let result = try #require(outputs["Y"])
  #expect(result.shape == [1, 4])
  #expect(try result.floats() == [0, 0, 2, 3])
  #expect(try second["Y"]?.floats() == [4, 0, 6, 0])
  await #expect(throws: NXRTError.self) {
    try await session.run(["X": input], outputs: ["Y"])
  }
}

@Test func nativeErrorsRemainActionable() async throws {
  let session = try await Session.load(fixture)
  do {
    _ = try await session.run(["X": input], outputs: ["missing"])
    Issue.record("Invalid output accepted")
  } catch let error as NXRTError {
    #expect(error.code == 2)
    #expect(error.message.contains("missing"))
  }
  await #expect(throws: NXRTError.self) {
    try await session.run(["X": Tensor([1], shape: [1, 4])], outputs: ["Y"])
  }
  await #expect(throws: NXRTError.self) {
    try await session.run(["X\0suffix": input], outputs: ["Y"])
  }
  await #expect(throws: NXRTError.self) {
    try await session.run(["X": input], outputs: ["Y", "Y"])
  }
  let outputs = try await session.run(["X": input], outputs: ["Y"])
  #expect(try outputs["Y"]?.floats() == [0, 0, 2, 3])
  await session.close()
}

@Test func loadFailure() async {
  await #expect(throws: NXRTError.self) {
    try await Session.load(fixture.appendingPathExtension("missing"))
  }
}

@Test func symbolicAndScalarSignatures() async throws {
  let text = try String(contentsOf: fixture, encoding: .utf8)
  let dims = "dim { dim_value: 1 } dim { dim_value: 4 }"
  for replacement in ["", "dim { dim_param: \"batch\" } dim { dim_value: 4 }"] {
    let url = FileManager.default.temporaryDirectory
      .appendingPathComponent("\(UUID().uuidString).onnx.textproto")
    defer { try? FileManager.default.removeItem(at: url) }
    try text.replacingOccurrences(of: dims, with: replacement)
      .write(to: url, atomically: true, encoding: .utf8)
    let source = try await Session.inspect(url)
    let declared = try #require(source.signature.inputs.first?.shape)
    #expect(source.signature.outputs.first?.shape == declared)
    #expect(declared == (replacement.isEmpty ? [] : [-1, 4]))
    let session = try await Session.load(url)
    let evidence = try await session.preparationReport()
    let signature = evidence.signature
    await session.close()
    #expect(evidence.unresolvedInputs.count == (replacement.isEmpty ? 0 : 1))
    let shape = try #require(signature.inputs.first?.shape)
    #expect(signature.outputs.first?.shape == shape)
    if replacement.isEmpty {
      #expect(shape.isEmpty)
    } else {
      #expect(shape.count == 2)
      #expect(try #require(shape.first) < 0)
      #expect(shape.last == 4)
    }
  }
}

@Test func boundedSessionDiagnostics() async throws {
  let plain = try await Session.load(fixture)
  await #expect(throws: NXRTError.self) { try await plain.diagnostics() }
  await plain.close()
  for limit in [0, -1, 1] {
    await #expect(throws: NXRTError.self) { try await Session.load(fixture, maxLoadBytes: limit) }
  }
  let session = try await Session.load(fixture, diagnostics: true, maxLoadBytes: 65536)
  await #expect(throws: NXRTError.self) { try await session.run(["X": input], outputs: ["bad"]) }
  let before = try await session.diagnostics()
  #expect(before.successfulRuns == 0)
  #expect(before.lastRunNanoseconds == nil)
  for _ in 0..<2 { _ = try await session.run(["X": input], outputs: ["Y"]) }
  let snapshot = try await session.diagnostics()
  await session.close()
  await #expect(throws: NXRTError.self) { try await session.diagnostics() }
  #expect(snapshot.device == "cpu")
  #expect(snapshot.successfulRuns == 2)
  #expect(snapshot.totalRunNanoseconds >= (try #require(snapshot.lastRunNanoseconds)))
  #expect(snapshot.loadNanoseconds >= 0)
  #expect(!snapshot.fallback && !snapshot.mixedPlacement)
  let encoded = try JSONEncoder().encode(snapshot)
  #expect(!String(decoding: encoded, as: UTF8.self).contains(fixture.lastPathComponent))
}

@Test func inspectWithoutWeights() async throws {
  await #expect(throws: NXRTError.self) { try await Session.inspect(fixture, maxLoadBytes: 1) }
  let url = FileManager.default.temporaryDirectory
    .appendingPathComponent("\(UUID().uuidString).onnx.textproto")
  defer { try? FileManager.default.removeItem(at: url) }
  try """
    ir_version: 8 opset_import { version: 17 }
    graph {
      name: "external"
      input { name: "w" type { tensor_type { elem_type: 1 } } }
      initializer { name: "w" data_type: 1 dims: 1 data_location: EXTERNAL
        external_data { key: "location" value: "absent.bin" } }
      output { name: "w" }
    }
    """.write(to: url, atomically: true, encoding: .utf8)
  let source = try await Session.inspect(url)
  #expect(source.irVersion == 8)
  #expect(source.defaultOpset == 17)
  #expect(source.externalInitializerTensors == 1)
  #expect(source.signature.inputs.first?.hasInitializer == true)
  #expect(source.signature.inputs.first?.shape == nil)
  #expect(source.signature.outputs.first?.dataType == 0)
  await #expect(throws: NXRTError.self) { try await Session.load(url) }
}

@Test func defaultFeedPreservesInitializer() async throws {
  let url = FileManager.default.temporaryDirectory
    .appendingPathComponent("\(UUID().uuidString).onnx.textproto")
  defer { try? FileManager.default.removeItem(at: url) }
  try """
    ir_version: 11 opset_import { version: 29 }
    graph {
      name: "default"
      input { name: "w" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } } } } }
      initializer { name: "w" data_type: 1 dims: 1 float_data: 7 }
      node { input: "w" output: "Y" op_type: "Neg" }
      output { name: "Y" type { tensor_type { elem_type: 1 shape { dim { dim_value: 1 } } } } }
    }
    """.write(to: url, atomically: true, encoding: .utf8)
  let source = try await Session.inspect(url)
  let session = try await Session.load(url)
  let feeds = try await source.usingDefaults(session.signature())
  #expect(feeds.inputs.isEmpty)
  let result = try await session.run([:], outputs: ["Y"])
  await session.close()
  #expect(try result["Y"]?.floats() == [-7])
}

@Test func activationPlanning() async throws {
  let plain = try await Session.load(fixture)
  await #expect(throws: NXRTError.self) { try await plain.enableActivationMemoryPlan() }
  await plain.close()
  let model = try await Session.load(fixture, diagnostics: true)
  #expect(try await model.enableActivationMemoryPlan())
  #expect(try await model.diagnostics().plannedActivationBytes == nil)
  _ = try await model.run(["X": input], outputs: ["Y"])
  let stats = try await model.diagnostics()
  await model.close()
  #expect(stats.plannedActivationBytes != nil)
  await #expect(throws: NXRTError.self) { try await model.enableActivationMemoryPlan() }
}

@Test func explicitPlacement() async throws {
  let missing = fixture.appendingPathExtension("missing")
  do {
    _ = try await Session.load(missing, placement: .require(.coreML))
    Issue.record("Unavailable provider was accepted")
  } catch let error as NXRTError {
    #expect(error.code == 11)
    #expect(error.message.contains("CoreMl"))
  }
  await #expect(throws: NXRTError.self) { try await Session.load(missing, placement: .prefer(.coreML)) }
  let cpu = try await Session.load(fixture, placement: .require(.cpu))
  let evidence = try await cpu.preparationReport()
  let plan = evidence.placement
  let region = try await cpu.executionRegion(at: 0)
  await #expect(throws: NXRTError.self) { try await cpu.executionRegion(at: -1) }
  await #expect(throws: NXRTError.self) { try await cpu.executionRegion(at: 1) }
  await cpu.close()
  #expect(evidence.regions.first?.provider == region.provider)
  #expect(evidence.omittedRegions == 0)
  #expect(evidence.loadNanoseconds == nil)
  #expect(!evidence.summary.contains("Native load"))
  #expect(evidence.summary.contains("Execution and peak memory unverified"))
  #expect(evidence.runtimeVersion == Session.runtimeVersion)
  #expect(!region.provider.isEmpty)
  #expect(region.device == "cpu" && region.deviceIndex == 0)
  #expect(region.sourceNodes == (plan.regions == nil ? nil : 1))
  await #expect(throws: NXRTError.self) { try await cpu.executionRegion(at: 0) }
  #expect(plan.device == "cpu")
  #expect(plan.fallbackReason == nil)
  #expect(!plan.mixed)
  await #expect(throws: NXRTError.self) { try await cpu.placement() }

  let model = try await Session.load(fixture, diagnostics: true, placement: .prefer(.coreML))
  let partial = try await model.preparationReport()
  #expect(partial.requestedPlacement == .prefer(.coreML))
  #expect(partial.summary.contains("Partial · CPU fallback"))
  let load = try #require(partial.loadNanoseconds)
  #expect(load == (try await model.diagnostics()).loadNanoseconds)
  #expect(partial.summary.contains("Native load · \(load) ns"))
  #expect(try await model.diagnostics().successfulRuns == 0)
  let fallback = partial.placement
  let output = try await model.run(["X": input], outputs: ["Y"])
  let stats = try await model.diagnostics()
  await model.close()
  #expect(fallback.device == "cpu")
  #expect(fallback.fallbackReason?.contains("CoreMl") == true)
  #expect(stats.fallback)
  #expect(try output["Y"]?.floats() == [0, 0, 2, 3])
}

@Test func sharedConcurrencyLimiter() async throws {
  let host = try ConcurrencyLimiter(limit: 0)
  await #expect(throws: NXRTError.self) { try await Session.load(fixture, admission: host) }
  try host.setLimit(1)
  let first = try await Session.load(fixture, diagnostics: true, admission: host)
  let second = try await Session.load(fixture, admission: host)
  try host.setLimit(0)
  for session in [first, second] {
    await #expect(throws: NXRTError.self) { try await session.run(["X": input], outputs: ["Y"]) }
  }
  #expect(try await first.diagnostics().successfulRuns == 0)
  #expect(try host.snapshot().active == 0)
  let independent = try await Session.load(fixture)
  _ = try await independent.run(["X": input], outputs: ["Y"])
  await independent.close()
  try host.setLimit(1)
  for session in [first, second] {
    let result = try await session.run(["X": input], outputs: ["Y"])
    #expect(try result["Y"]?.floats() == [0, 0, 2, 3])
    await session.close()
  }
  #expect(try host.snapshot().active == 0)
}

@Test func packagedExternalWeights() async throws {
  let package = fixture.deletingLastPathComponent().appendingPathComponent("external.nxrtpackage")
  let source = try await Session.inspect(package, maxLoadBytes: 4096)
  #expect(source.externalInitializerTensors == 1)
  let session = try await Session.load(package, maxLoadBytes: 4096)
  let result = try await session.run(["X": Tensor([3], shape: [1])], outputs: ["Y"])
  await session.close()
  #expect(try result["Y"]?.floats() == [5])
}

@Test(.timeLimit(.minutes(1)))
func cancelledConstructionReleasesBeforeThrowing() async throws {
  let worker = Worker()
  let (entered, signal) = AsyncStream<Void>.makeStream()
  let resume = DispatchSemaphore(value: 0)
  let (events, record) = AsyncStream<String>.makeStream()
  let task = Task {
    try await worker.start(release: { handle in
      UnsafeMutablePointer<UInt8>(handle).deallocate()
      record.yield("released")
    }) {
      signal.finish()
      resume.wait()
      return OpaquePointer(UnsafeMutablePointer<UInt8>.allocate(capacity: 1))
    }
  }
  for await _ in entered {}
  task.cancel()
  resume.signal()
  await #expect(throws: CancellationError.self) { try await task.value }
  record.yield("returned")
  await withCheckedContinuation { worker.stop($0) }
  record.finish()
  var order: [String] = []
  for await event in events { order.append(event) }
  #expect(order == ["released", "returned"])
}

@Test func packedPayloadDeclarations() async throws {
  let url = fixture.deletingLastPathComponent().appendingPathComponent("tests/payload.onnx.textproto")
  let signature = try await Session.inspect(url).signature
  let payload = try signature.tensorPayload()
  #expect(payload.inputBytes == nil)
  #expect(payload.outputBytes == 4)
  #expect(payload.inputs.map(\.bytes) == [2, 3, 4, 0, nil, nil])
  #expect(payload.inputs[4].unknown == .elementType)
  #expect(payload.inputs[5].unknown == .rank)
  #expect(try signature.tensorPayload(includeInitializers: true).inputs.first?.bytes == 4)
}

@Test func validationRequiresAnExactScope() async throws {
  let session = try await Session.load(fixture, diagnostics: true)
  let report = try await session.preparationReport()
  let fields = ["artifact", "none", "graph", "zeros/1x4", "float32", "build", "device", "os",
                "cpu", "default", "limit/2", "reference"]
  func scope(_ values: [String], _ prepared: PreparationReport) -> ValidationScope? {
    ValidationScope(prepared, artifact: values[0], adapter: values[1], workflow: values[2],
                    workload: values[3], precision: values[4], runtimeBuild: values[5],
                    hardware: values[6], osBuild: values[7], driver: values[8],
                    providerOptions: values[9], budget: values[10], check: values[11])
  }
  let original = try #require(scope(fields, report))
  let before = try await session.diagnostics()
  #expect(original.record(.agreed, diagnostics: before) == nil)
  let output = try await session.run(["X": input], outputs: ["Y"])
  let y = try #require(output["Y"])
  try #require(y.floats() == [0, 0, 2, 3])
  let stats = try await session.diagnostics()
  await session.close()
  let record = try #require(original.record(.agreed, diagnostics: stats))
  #expect(record.count == 32)
  let next = try await Session.load(fixture)
  let prepared = try await next.preparationReport()
  await next.close()
  #expect(scope(fields, prepared)?.previous(record) == .agreed)
  let mismatch = try #require(original.record(.differed, diagnostics: stats))
  #expect(original.previous(mismatch) == .differed)
  #expect(original.previous(Data(record.dropLast())) == nil)
  #expect(original.previous(Data(repeating: 0, count: 32)) == nil)
  for i in fields.indices {
    var changed = fields
    changed[i] += "2"
    #expect(scope(changed, prepared)?.previous(record) == nil)
    changed[i] = ""
    #expect(scope(changed, prepared) == nil)
  }
  let strict = try await Session.load(fixture, placement: .require(.cpu))
  let requested = try await strict.preparationReport()
  await strict.close()
  #expect(scope(fields, requested)?.previous(record) == nil)
  let fallback = try await Session.load(fixture, placement: .prefer(.qnn))
  let partial = try await fallback.preparationReport()
  await fallback.close()
  #expect(scope(fields, partial) == nil)
}
