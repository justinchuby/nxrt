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
