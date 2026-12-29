import Foundation
@testable import NXRTHub
import Testing

// Per-session fixture. No global hooks, DNS, credentials or public network.
private final class Fixture: URLProtocol, @unchecked Sendable {
  static let stalledAccess = try! HubAccess(token: "fixture_token")

  override class func canInit(with request: URLRequest) -> Bool { true }
  override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
  override func stopLoading() {}

  override func startLoading() {
    let url = request.url!
    var status = 200
    var headers = [String: String]()
    var body = "abc"
    let range = request.value(forHTTPHeaderField: "Range")
    let name = url.deletingPathExtension().lastPathComponent
    let auth = request.value(forHTTPHeaderField: "Authorization")
    if ["login", "same", "revoke", "stall"].contains(name) {
      #expect(auth == "Bearer fixture_token")
    } else { #expect(auth == nil) }
    switch name {
    case "login", "same", "foreign":
      status = 302
      headers["Location"] = name == "login" ? "same.onnx"
        : (name == "same" ? "https://cdn.invalid/foreign" : "https://huggingface.co/back")
    case "back", "revoke": break
    case "stall":
      Self.stalledAccess.revoke()
      return // No headers or body. Only active transport cancellation can wake this up.
    case "preview", "short", "extra", "encoded", "wrong":
      #expect(range == "bytes=1-2")
      status = 206
      headers["Content-Range"] = url.lastPathComponent == "wrong.onnx" ? "bytes 1-2/4" : "bytes 1-2/3"
      if url.lastPathComponent == "encoded.onnx" { headers["Content-Encoding"] = "gzip" }
      body = url.lastPathComponent == "short.onnx" ? "b" : (url.lastPathComponent == "extra.onnx" ? "bcd" : "bc")
    case "full":
      #expect(range == "bytes=1-2")
    case "previewRedirect":
      status = 302
      headers["Location"] = "https://cdn.invalid/preview.onnx"
    case "partial": body = "a"
    case "corrupt": body = "bad"
    case "stale":
      status = 206
      headers["Content-Range"] = "bytes 0-1/3"
      body = "bc"
    case "401", "403", "429":
      status = Int(url.deletingPathExtension().lastPathComponent)!
      body = "large private error body"
    case "loop", "downgrade", "redirect":
      status = 302
      headers["Location"] = url.lastPathComponent == "loop.onnx" ? "loop.onnx"
        : (url.lastPathComponent == "downgrade.onnx" ? "http://cdn.invalid/tail" : "https://cdn.invalid/tail")
    case "tail":
      #expect(url.scheme == "https")
      #expect(range == "bytes=1-")
      #expect(request.value(forHTTPHeaderField: "Accept-Encoding") == "identity")
      status = 206
      headers["Content-Range"] = "bytes 1-2/3"
      body = "bc"
    case "ignored": #expect(range == "bytes=1-")
    default: Issue.record("Unexpected Hub fixture URL")
    }
    headers["Content-Length"] = String(body.utf8.count)
    let response = HTTPURLResponse(url: url, statusCode: status, httpVersion: "HTTP/1.1", headerFields: headers)!
    client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
    client?.urlProtocol(self, didLoad: Data(body.utf8))
    client?.urlProtocolDidFinishLoading(self)
  }
}

@Test func hubHTTPResumesOnlyMatchingResponses() async throws {
  let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: root) }
  let configuration = URLSessionConfiguration.ephemeral
  configuration.protocolClasses = [Fixture.self]
  func pin(_ name: String) throws -> HubArtifact {
    let digest = name == "old" ? "cba06b5736faf67e54b07b561eae94395e774c517a7d910a54369e1263ccfbd4"
      : "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    let json = """
    {"repository":"org/demo","filename":"\(name).onnx","revision":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
     "bytes":3,"sha256":"\(digest)"}
    """
    return try HubArtifact(descriptor: Data(json.utf8), maxBytes: 3)
  }
  for bad in ["", "bad token", "secret\r\nheader", String(repeating: "a", count: 4097)] {
    #expect(throws: HubError.self) { try HubAccess(token: bad) }
  }
  configuration.timeoutIntervalForRequest = 5
  do {
    _ = try await pin("stall").withAccess(Fixture.stalledAccess).previewTail(maxBytes: 2, configuration: configuration)
    Issue.record("A stalled request survived sign-out")
  } catch let error as URLError {
    #expect(error.code == .cancelled)
  }
  let access = try HubAccess(token: "fixture_token")
  #expect(!String(reflecting: access).contains("fixture_token"))
  let account = root.appendingPathComponent("account")
  try FileManager.default.createDirectory(at: account, withIntermediateDirectories: true)
  let publicPin = try pin("login")
  let bound = publicPin.withAccess(access)
  #expect(bound.descriptor == publicPin.descriptor)
  let installed = try await bound.download(to: account, configuration: configuration)
  #expect(try Data(contentsOf: installed) == Data("abc".utf8))
  let incoming = root.appendingPathComponent("incoming")
  try FileManager.default.createDirectory(at: incoming, withIntermediateDirectories: true)
  let pending = try pin("revoke").withAccess(access)
  await #expect(throws: CancellationError.self) {
    try await pending.download(to: incoming, configuration: configuration) { received, _ in
      if received > 0 { access.revoke() }
    }
  }
  access.revoke()
  #expect(!FileManager.default.fileExists(atPath: pending.file(in: incoming).path))
  await #expect(throws: CancellationError.self) {
    try await pending.download(to: incoming, configuration: configuration)
  }
  #expect(try bound.open(in: account) == installed)
  let tail = try await pin("previewRedirect").previewTail(maxBytes: 2, configuration: configuration)
  #expect(tail == Data("bc".utf8))
  for name in ["full", "short", "extra", "wrong", "encoded", "loop", "downgrade"] {
    await #expect(throws: HubError.self) {
      try await pin(name).previewTail(maxBytes: 2, configuration: configuration)
    }
  }
  let old = try pin("old")
  let seed = root.appendingPathComponent("seed")
  try Data("old".utf8).write(to: seed)
  try old.install(transfer: seed, in: root)
  for name in ["corrupt", "partial", "401", "403", "429", "stale", "downgrade", "loop"] {
    let candidate = try pin(name)
    do {
      try await candidate.download(to: root, configuration: configuration)
      Issue.record("Unexpected success for \(name)")
    } catch let error as HubError {
      if Int(name) != nil { #expect(error.message.contains("HTTP \(name)")) }
      #expect(!error.message.contains("private"))
    }
    #expect(!FileManager.default.fileExists(atPath: candidate.file(in: root).path))
    #expect(try Data(contentsOf: old.open(in: root)) == Data("old".utf8))
  }
  let retry = try pin("redirect")
  do {
    try await retry.download(to: root, configuration: configuration, availableBytes: 4)
    Issue.record("Admitted a transfer one byte over budget")
  } catch let error as HubError {
    #expect(error.message.contains("another 1 B"))
  }
  let resumed = try await retry.download(to: root, configuration: configuration, availableBytes: 5)
  #expect(try Data(contentsOf: resumed) == Data("abc".utf8))
  await #expect(throws: HubError.self) {
    try await pin("partial").download(to: root, configuration: configuration)
  }
  let full = try await pin("ignored").download(to: root, configuration: configuration)
  #expect(try Data(contentsOf: full) == Data("abc".utf8))
}
