import Foundation
import NXRTModelSource
import Testing

@Test func localSourceStagesBoundedCopies() async throws {
  let root = URL.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  let fm = FileManager.default
  try fm.createDirectory(at: root, withIntermediateDirectories: true)
  defer { try? fm.removeItem(at: root) }
  let file = root.appendingPathComponent("chosen.onnx")
  let data = Data(repeating: 123, count: 70000)
  try data.write(to: file)
  let source: any ModelSource = LocalFileSource(file)
  #expect(source.filename == "chosen.onnx")
  for policy in [StagingPolicy(maxBytes: 69999), StagingPolicy(maxBytes: 70000, availableBytes: 0)] {
    await #expect(throws: (any Error).self) { try await source.stage(in: root, policy: policy) }
  }
  let policy = StagingPolicy(maxBytes: 70000)
  let job = Task {
    try await source.stage(in: root, policy: policy) { _, _ in withUnsafeCurrentTask { $0?.cancel() } }
  }
  await #expect(throws: CancellationError.self) { try await job.value }
  #expect(try fm.contentsOfDirectory(atPath: root.path) == ["chosen.onnx"])
  let copy = try await source.stage(in: root, policy: policy)
  #expect(copy != file)
  #expect(try Data(contentsOf: copy) == data)
  #expect(try Data(contentsOf: file) == data)
}

@Test func modelStorePublishesAfterQuotaAdmission() async throws {
  let store = ModelStore.shared
  let directory = URL.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
  let stage = directory.appendingPathComponent("staging", isDirectory: true)
  try FileManager.default.createDirectory(at: stage, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: directory) }
  try Data("abc".utf8).write(to: stage.appendingPathComponent("model.onnx"))
  try await store.setLimit(2, in: directory)
  await #expect(throws: ModelStoreError.self) { try await store.publish(stage) }
  #expect(try await store.roots(in: directory).isEmpty)
  try await store.setLimit(3, in: directory)
  let root = try await store.publish(stage)
  let listed = try await store.roots(in: directory)
  #expect(listed == [root])
  await #expect(throws: ModelStoreError.self) { try await store.publish(root) }
  let data = try await store.withLease(root) {
    try await store.remove(root)
    return try Data(contentsOf: root.appendingPathComponent("model.onnx"))
  }
  #expect(data == Data("abc".utf8))
  #expect(try await store.budget(directory).charged == 0)
}
