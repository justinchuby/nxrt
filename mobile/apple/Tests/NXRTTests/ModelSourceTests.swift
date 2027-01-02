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

@Test func modelStoreRespectsVolumeCaseWhenLeasingAndReserving() async throws {
  let store = ModelStore.shared
  let directory = URL.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
  let id = "ABCDEF12-1234-1234-1234-ABCDEF123456"
  let root = directory.appendingPathComponent("ModelLab-" + id, isDirectory: true)
  let alias = directory.appendingPathComponent("ModelLab-" + id.lowercased(), isDirectory: true)
  try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: directory) }
  let file = root.appendingPathComponent("model.onnx")
  try Data("abc".utf8).write(to: file)
  let same = FileManager.default.fileExists(atPath: alias.path)
  if !same {
    try FileManager.default.createDirectory(at: alias, withIntermediateDirectories: false)
  }
  try await store.withLease(root) {
    if same {
      let disguised = directory.appendingPathComponent(root.lastPathComponent.lowercased())
      await #expect(throws: ModelStoreError.self) { try await store.publish(disguised) }
    }
    try await store.withLease(alias) {
      try await store.remove(alias)
      #expect(FileManager.default.fileExists(atPath: alias.path))
    }
    #expect(FileManager.default.fileExists(atPath: alias.path) == same)
    #expect(try Data(contentsOf: file) == Data("abc".utf8))
    #expect(try await store.budget(directory).charged == 3)
  }
  #expect(!FileManager.default.fileExists(atPath: alias.path))
  if !same { try await store.remove(root) }
  #expect(try await store.budget(directory).charged == 0)

  // Check admission before there is any directory to resolve on disk.
  let next = "BCDEF123-1234-1234-1234-ABCDEF123456"
  let pending = directory.appendingPathComponent("ModelLab-" + next)
  let alternate = directory.appendingPathComponent("ModelLab-" + next.lowercased())
  try await store.reserving(pending, adding: 3) {
    if same {
      await #expect(throws: ModelStoreError.self) { try await store.reserving(alternate, adding: 4) {} }
    } else {
      try await store.reserving(alternate, adding: 4) {
        let usage = try await store.budget(directory)
        #expect(usage.charged == 7)
      }
    }
  }
}
