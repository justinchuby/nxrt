import Foundation
import HuggingFace
import NXRTModelSource
import NXRTHub
import NXRTHuggingFace
import Testing

private let repo = Repo.ID(namespace: "org", name: "example")
private let revision = String(repeating: "a", count: 40)
private let digest = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
private let path = "nested/test.onnx"

@Test func officialCache() async throws {
  let root = URL.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  let fm = FileManager.default
  try fm.createDirectory(at: root, withIntermediateDirectories: true)
  defer { try? fm.removeItem(at: root) }
  let cache = HubCache(location: .fixed(directory: root.appendingPathComponent("cache")))
  let json = """
  {"repository":"org/example","revision":"\(revision)","filename":"\(path)","bytes":3,"sha256":"\(digest)"}
  """
  let pin = try HubArtifact(descriptor: Data(json.utf8), maxBytes: 3)
  let source: any ModelSource = HuggingFaceSource(pin, cache: cache, access: .cacheOnly)
  let policy = StagingPolicy(maxBytes: 3, availableBytes: 3)
  let input = root.appendingPathComponent("original")
  try Data("abc".utf8).write(to: input)
  try await cache.storeFile(at: input, repo: repo, kind: .model, revision: String(repeating: "b", count: 40),
                            filename: path, etag: digest, ref: "main")
  await #expect(throws: (any Error).self) { try await source.stage(in: root, policy: policy) }
  try await cache.storeFile(at: input, repo: repo, kind: .model, revision: revision, filename: path, etag: digest)
  for invalid in [StagingPolicy(maxBytes: 2), StagingPolicy(maxBytes: 3, availableBytes: 2)] {
    await #expect(throws: (any Error).self) { try await source.stage(in: root, policy: invalid) }
  }
  let installed = try await source.stage(in: root, policy: policy)
  #expect(try installed == pin.open(in: root))
  let cached = try #require(cache.cachedFilePath(repo: repo, kind: .model, revision: revision, filename: path))
  try Data("bad".utf8).write(to: cached.resolvingSymlinksInPath())
  await #expect(throws: (any Error).self) { try await source.stage(in: root, policy: policy) }
  #expect(try Data(contentsOf: pin.open(in: root)) == Data("abc".utf8))
  try fm.removeItem(at: cached)
  try fm.createSymbolicLink(at: cached, withDestinationURL: input)
  await #expect(throws: (any Error).self) { try await source.stage(in: root, policy: policy) }
}

@Test func invalidSearch() async {
  await #expect(throws: HubError.self) { try await HuggingFaceCatalog.search("https://invalid.example") }
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["NXRT_LIVE_HUB"] == "1"))
func searchAndInstall() async throws {
  let name = "onnxmodelzoo/mnist-12"
  let results = try await HuggingFaceCatalog.search(name)
  let hit = try #require(results.first { $0.repository == name })
  #expect(!hit.restricted)
  let graph = try await HubSnapshot.browse(repository: name, revision: hit.revision)
  let pin = try graph.select(filename: "mnist-12.onnx", maxBytes: 100000)
  let root = URL.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: root) }
  let cache = HubCache(location: .fixed(directory: root.appendingPathComponent("cache")))
  let source: any ModelSource = HuggingFaceSource(pin, cache: cache)
  let file = try await source.stage(in: root, policy: StagingPolicy(maxBytes: pin.bytes))
  #expect(try file == pin.open(in: root))
  #expect(!FileManager.default.fileExists(atPath: cache.cacheDirectory.path))
}
