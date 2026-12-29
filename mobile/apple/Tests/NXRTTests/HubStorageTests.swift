#if os(macOS)
import CryptoKit
import Foundation
@testable import NXRTHub
import Testing

private let mib = 1024 * 1024
private let model = Data(repeating: 42, count: 8 * mib)

/// Serve a byte range from memory. A complete transfer must never request the network.
private final class StorageFixture: URLProtocol, @unchecked Sendable {
  override class func canInit(with request: URLRequest) -> Bool { true }
  override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
  override func stopLoading() {}
  override func startLoading() {
    let range = request.value(forHTTPHeaderField: "Range")
    let start = range.flatMap { Int($0.dropFirst(6).dropLast()) } ?? 0
    var headers = ["Content-Length": String(model.count - start)]
    if start > 0 { headers["Content-Range"] = "bytes \(start)-\(model.count - 1)/\(model.count)" }
    let response = HTTPURLResponse(url: request.url!, statusCode: start > 0 ? 206 : 200,
                                   httpVersion: nil, headerFields: headers)!
    client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
    client?.urlProtocol(self, didLoad: model.dropFirst(start))
    client?.urlProtocolDidFinishLoading(self)
  }
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["NXRT_TEST_STORAGE_VOLUME"] != nil))
func hubStoragePressure() async throws {
  let path = try #require(ProcessInfo.processInfo.environment["NXRT_TEST_STORAGE_VOLUME"])
  let volume = URL(fileURLWithPath: path, isDirectory: true)
  let fm = FileManager.default
  // Refuse to fill the host filesystem even if the disk image failed to mount.
  let flags = try volume.resourceValues(forKeys: [.volumeTotalCapacityKey, .isVolumeKey])
  try #require(flags.isVolume == true && (flags.volumeTotalCapacity ?? Int.max) <= 32 * mib)
  try #require(fm.fileExists(atPath: volume.appendingPathComponent(".nxrt-mounted").path))
  let root = volume.appendingPathComponent(UUID().uuidString)
  try fm.createDirectory(at: root, withIntermediateDirectories: false)
  defer { try? fm.removeItem(at: root) }
  let reserve = root.appendingPathComponent("reserve")
  func leaveFree(_ bytes: Int) throws {
    let free = try #require(try fm.attributesOfFileSystem(forPath: root.path)[.systemFreeSize] as? NSNumber).intValue
    try #require(free > bytes && free <= 32 * mib)
    try Data(repeating: 1, count: free - bytes).write(to: reserve)
  }
  func pin(_ payload: Data, revision: Character) throws -> HubArtifact {
    let hash = SHA256.hash(data: payload).map { String(format: "%02x", $0) }.joined()
    let descriptor = """
    {"repository":"org/demo","filename":"model.onnx","revision":"\(String(repeating: revision, count: 40))",
     "bytes":\(payload.count),"sha256":"\(hash)"}
    """
    return try HubArtifact(descriptor: Data(descriptor.utf8), maxBytes: UInt64(model.count))
  }
  let old = try pin(Data("old".utf8), revision: "a")
  let seed = root.appendingPathComponent("seed")
  try Data("old".utf8).write(to: seed)
  try old.install(transfer: seed, in: root)
  let next = try pin(model, revision: "b")
  let config = URLSessionConfiguration.ephemeral
  config.protocolClasses = [StorageFixture.self]
  let cache = root.appendingPathComponent(".transfers")
  try fm.createDirectory(at: cache, withIntermediateDirectories: false)
  let before = try fm.contentsOfDirectory(atPath: root.path).sorted()
  func exhaust(leaving bytes: Int, startingAt offset: Int, stage: String) async throws -> Int {
    try leaveFree(bytes)
    do {
      // Simulate another writer consuming space after a successful preflight.
      try await next.download(to: root, configuration: config, availableBytes: UInt64(16 * mib)) { count, _ in
        #expect(count >= offset)
      }
      Issue.record("Expected a storage error at \(stage)")
    } catch let error as HubError {
      #expect(error.message.contains(stage), "\(error.message)")
      #expect(error.message.contains("os error \(ENOSPC)"), "\(error.message)")
    }
    try fm.removeItem(at: reserve)
    #expect(try fm.contentsOfDirectory(atPath: root.path).sorted() == before)
    #expect(try Data(contentsOf: old.open(in: root)) == Data("old".utf8))
    let parts = try fm.contentsOfDirectory(at: cache, includingPropertiesForKeys: nil)
    let partial = try #require(parts.first)
    let prefix = try Data(contentsOf: partial)
    #expect(prefix == model.prefix(prefix.count))
    return prefix.count
  }
  let prefix = try await exhaust(leaving: 3 * mib, startingAt: 0, stage: "write Hub transfer")
  try #require(prefix > 0 && prefix < model.count)
  let complete = try await exhaust(leaving: model.count - prefix + 4 * mib, startingAt: prefix, stage: "write staged Hub data")
  try #require(complete == model.count)
  try leaveFree(model.count + mib)
  let installed = try await next.download(to: root, configuration: config, availableBytes: next.bytes) { count, _ in
    #expect(count == next.bytes)
  }
  #expect(try Data(contentsOf: installed) == model)
  #expect(try Data(contentsOf: old.open(in: root)) == Data("old".utf8))
}
#endif
