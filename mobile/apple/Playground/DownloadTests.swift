#if DEBUG
import NXRTHub
@testable import Playground
import XCTest

final class DownloadTests: XCTestCase {
  func testResumeOffline() async throws {
    let directory = URL.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: directory) }
    func pin(_ filename: String, _ size: Int, _ hash: String) throws -> HubArtifact {
      let descriptor = """
        {"repository":"test/model","revision":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","filename":"\(filename)","bytes":\(size),"sha256":"\(hash)"}
        """
      return try HubArtifact(descriptor: Data(descriptor.utf8), maxBytes: Downloads.limit)
    }
    let model = try pin("model.onnx", 3, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
    let tokenizer = try pin("tokenizer.json", 2, "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a")
    let paused = Task {
      withUnsafeCurrentTask { $0?.cancel() }
      return try await Downloads(directory: directory).install(model, companions: [tokenizer], progress: nil)
    }
    do {
      _ = try await paused.value
      XCTFail("Cancelled install was published")
    } catch is CancellationError {}
    let store = Downloads(directory: directory)
    let items = try await store.list()
    let item = try XCTUnwrap(items.first)
    XCTAssertEqual(item.files.map(\.url), [model.url, tokenizer.url])
    do {
      _ = try await store.install(model, companions: [], progress: nil)
      XCTFail("Replaced an unfinished plan")
    } catch is LabError {}
    try Data("abc".utf8).write(to: model.file(in: item.id))
    let cache = item.id.appendingPathComponent(".transfers")
    try FileManager.default.createDirectory(at: cache, withIntermediateDirectories: true)
    let part = tokenizer.file(in: cache).appendingPathExtension("2.part")
    try Data("{}".utf8).write(to: part)
    let result = try await store.install(item.files[0], companions: [item.files[1]], progress: nil)
    XCTAssertEqual(try Data(contentsOf: model.open(in: result)), Data("abc".utf8))
    XCTAssertEqual(try Data(contentsOf: tokenizer.open(in: result)), Data("{}".utf8))
    let remaining = try await store.list()
    XCTAssertTrue(remaining.isEmpty)
    try FileManager.default.createDirectory(at: item.id, withIntermediateDirectories: true)
    let broken = try await store.list()
    XCTAssertTrue(try XCTUnwrap(broken.first).files.isEmpty)
    try await store.discard(item)
    XCTAssertFalse(FileManager.default.fileExists(atPath: item.id.path))
    _ = try model.open(in: result)
  }
}
#endif
