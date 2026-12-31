import Foundation
import NXRT
import Testing

@Test(arguments: ["history.onnx.textproto", "history.nxrtpackage"])
func immutableHandoff(_ filename: String) async throws {
  let model = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
    .appendingPathComponent("../../../native/").appendingPathComponent(filename).standardizedFileURL
  let owner = try StateOwner(.kvCache(capacity: 2))
  let a = try await InvocationSession.load(model, owners: ["history": owner])
  let empty = try await a.empty("history")
  let x = Tensor([2, 4], shape: [1, 1, 1, 2])
  let zero = Tensor([0, 0], shape: [1, 1, 1, 2])
  let out = try await a.invoke(["x": x], states: ["history": empty], outputs: [], successors: ["next"])
  let prefix = try #require(out.states["next"])
  await a.close()
  await #expect(throws: NXRTError.self) { try await a.empty("history") }

  let foreign = try await InvocationSession.load(model, owners: ["history": StateOwner(.kvCache(capacity: 2))])
  await #expect(throws: NXRTError.self) {
    try await foreign.invoke(["x": zero], states: ["history": prefix], outputs: ["y"], successors: [])
  }
  await foreign.close()
  let host = try ConcurrencyLimiter(limit: 1)
  let b = try await InvocationSession.load(model, owners: ["history": owner], admission: host)
  try host.setLimit(0)
  await #expect(throws: NXRTError.self) { try await b.empty("history") }
  await #expect(throws: NXRTError.self) {
    try await b.invoke(["x": zero], states: ["history": prefix], outputs: ["y"], successors: ["next"])
  }
  try host.setLimit(1)
  let branch = try await b.invoke(["x": zero], states: ["history": prefix], outputs: ["y"], successors: ["next"])
  #expect(try branch.tensors["y"]?.floats() == [1, 2])
  let full = try #require(branch.states["next"])
  await #expect(throws: NXRTError.self) {
    try await b.invoke(["x": zero], states: ["history": full], outputs: ["y"], successors: [])
  }
  let cancelled = Task {
    withUnsafeCurrentTask { $0?.cancel() }
    return try await b.invoke(["x": zero], states: ["history": prefix], outputs: ["y"], successors: ["next"])
  }
  await #expect(throws: CancellationError.self) { try await cancelled.value }
  // A failure after execution, while taking the second pin, must not publish the first.
  await #expect(throws: NXRTError.self) {
    try await b.invoke(["x": zero], states: ["history": prefix], outputs: ["y"], successors: ["next", "absent"])
  }
  let retry = try await b.invoke(["x": x], states: ["history": prefix], outputs: ["y"], successors: [])
  #expect(try retry.tensors["y"]?.floats() == [2, 4])
  await b.close()
}

@Test func initialBundleAndReplacement() async throws {
  let model = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
    .appendingPathComponent("../../../native/accumulator.onnx.textproto").standardizedFileURL
  let session = try await InvocationSession.load(model, owners: ["prior": StateOwner(.tensorBundle)])
  let start = Tensor([3], shape: [1])
  await #expect(throws: NXRTError.self) { try await session.initial("prior", fields: ["wrong": start]) }
  let base = try await session.initial("prior", fields: ["total": start])
  let inputs = ["delta": Tensor([2], shape: [1])]
  let step = try await session.invoke(inputs, states: ["prior": base], outputs: ["sum"], successors: ["next"])
  let pin = try #require(step.states["next"])
  let next = try await session.invoke(inputs, states: ["prior": pin], outputs: ["sum"], successors: [])
  let retry = try await session.invoke(inputs, states: ["prior": base], outputs: ["sum"], successors: [])
  await session.close()
  #expect(try step.tensors["sum"]?.floats() == [5])
  #expect(try next.tensors["sum"]?.floats() == [7])
  #expect(try retry.tensors["sum"]?.floats() == [5])
}
