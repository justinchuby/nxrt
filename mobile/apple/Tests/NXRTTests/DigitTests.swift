import Foundation
import NXRTHub
@testable import PlaygroundKit
import Testing

private func descriptor() throws -> DigitModel {
  let catalog = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
    .appendingPathComponent("../../../catalog/mnist.json")
  return try JSONDecoder().decode(DigitModel.self, from: Data(contentsOf: catalog))
}

@Test func corruptedFileCannotReplaceInstalledModel() throws {
  let model = try descriptor()
  let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: dir) }
  let original = Data([1, 2, 3])
  try original.write(to: model.file(in: dir))
  let bad = dir.appendingPathComponent("bad")
  try Data(repeating: 0, count: model.bytes).write(to: bad)
  #expect(throws: (any Error).self) {
    try model.artifact.install(transfer: bad, in: dir)
  }
  #expect(try Data(contentsOf: model.file(in: dir)) == original)
  #expect(throws: (any Error).self) { try model.checkLocal(in: dir) }
}

#if NXRT_WORKFLOW
@Test(.enabled(if: ProcessInfo.processInfo.environment["NXRT_MNIST_MODEL"] != nil))
func classifyStroke() async throws {
  let path = try #require(ProcessInfo.processInfo.environment["NXRT_MNIST_MODEL"])
  let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  defer { try? FileManager.default.removeItem(at: dir) }
  let model = try descriptor()
  if path == "download" {
    let resolved = try await HubArtifact.resolve(repository: model.repository, revision: model.revision,
                                                 filename: model.filename, maxBytes: UInt64(model.bytes))
    #expect(resolved.url == model.source)
    #expect(resolved.notice != nil)
    #expect(resolved.file(in: dir) == model.file(in: dir))
    let cache = dir.appendingPathComponent("resume")
    let preview = try await resolved.previewTail(maxBytes: 256)
    #expect(!FileManager.default.fileExists(atPath: resolved.file(in: dir).path))
    let installed = try await resolved.download(to: dir, cache: cache)
    let verified = try Data(contentsOf: installed)
    #expect(preview == verified.suffix(256))
    // Simulate a process exit 1024 bytes into the same pinned transfer.
    let partial = try #require(FileManager.default.contentsOfDirectory(at: cache, includingPropertiesForKeys: nil).first)
    try Data(contentsOf: installed).prefix(1024).write(to: partial)
    try FileManager.default.removeItem(at: installed)
    let paused = Task {
      try await resolved.download(to: dir, cache: cache) { count, _ in
        #expect(count == 1024)
        withUnsafeCurrentTask { $0?.cancel() }
      }
    }
    await #expect(throws: CancellationError.self) { try await paused.value }
    #expect(!FileManager.default.fileExists(atPath: installed.path))
    #expect(try Data(contentsOf: partial).count == 1024)
    try await resolved.download(to: dir, cache: cache)
    #expect(try Data(contentsOf: partial).isEmpty)
  } else {
    try model.artifact.install(transfer: URL(fileURLWithPath: path), in: dir)
  }
  var pixels = [Float](repeating: 0, count: 784)
  for y in 4...23 {
    for x in 13...15 { pixels[28 * y + x] = 1 }
  }
  let offline = try descriptor()
  let ranking = try await offline.classify(pixels, in: dir, metadataRoot: workflowDocuments)
  #expect(ranking.indices.first == 1)
  #expect(ranking.indices.sorted() == Array(Int64(0)...9))
  #expect(abs(ranking.probabilities.reduce(0, +) - 1) < 0.00001)
  #expect(ranking.probabilities == ranking.probabilities.sorted(by: >))
  try FileManager.default.removeItem(at: offline.file(in: dir))
  #expect(throws: (any Error).self) { try offline.checkLocal(in: dir) }
}
#endif

@Test func diskEstimateUsesCurrentGrant() throws {
  let pin = try descriptor().artifact
  #expect(try pin.inspectInstall().shortfallBytes == nil)
  let peak = 2 * pin.bytes
  #expect(try pin.inspectInstall(availableBytes: peak).shortfallBytes == 0)
  #expect(try pin.inspectInstall(availableBytes: 0).shortfallBytes == peak)
}

@Test func parsesFileLinkOffline() throws {
  let file = try HubFileLink.parse("https://huggingface.co/org/model/resolve/main/a%20b.onnx?download=true")
  #expect(file.repository == "org/model")
  #expect(file.revision == "main")
  #expect(file.filename == "a b.onnx")
  #expect(throws: HubError.self) { try HubFileLink.parse("https://example.org/file") }
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["NXRT_MNIST_MODEL"] == "download"))
func browsePinnedModel() async throws {
  let model = try descriptor()
  let hits = try await HubSnapshot.search(model.repository)
  let hit = try #require(hits.first { $0.repository == model.repository })
  #expect(!hit.restricted)
  let snapshot = try await HubSnapshot.browse(repository: hit.repository, revision: hit.revision)
  #expect(snapshot.revision == hit.revision)
  #expect(snapshot.notice.cardUrl.absoluteString == "https://huggingface.co/\(hit.repository)/blob/\(hit.revision)/README.md")
  let entry = try #require(snapshot.files.first { $0.name == model.filename })
  #expect(entry.sha256 != nil)
  let artifact = try snapshot.select(filename: entry.name, maxBytes: entry.bytes)
  #expect(artifact.url.absoluteString.contains(hit.revision))
  #expect(artifact.notice == snapshot.notice)
  let restored = try HubArtifact(descriptor: artifact.descriptor, maxBytes: entry.bytes)
  #expect(restored.notice == nil)
  #expect(restored.url == artifact.url)
  #expect(throws: HubError.self) { try snapshot.select(filename: entry.name, maxBytes: 1) }
}
