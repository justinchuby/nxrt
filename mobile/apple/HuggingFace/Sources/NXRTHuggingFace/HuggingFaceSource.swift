import Foundation
import HuggingFace
import NXRTHub
import NXRTModelSource

private let endpoint = URL(string: "https://huggingface.co")!

/// Search only. The SDK's typed siblings omit LFS SHA-256, so keep the
/// original repository listing for HubSnapshot.browse and HubArtifact.resolve.
public enum HuggingFaceCatalog {
  public static func search(_ query: String) async throws -> [HubModel] {
    #if TEST_HUB_RECOVERY
    precondition(ProcessInfo.processInfo.environment["NXRT_RECOVERY_OFFLINE"] == nil,
                 "Unexpected Hub search during cold recovery")
    #endif
    _ = try HubSnapshot.searchURL(query)
    let config = URLSessionConfiguration.ephemeral
    config.protocolClasses = [SearchTransport.self]
    let session = URLSession(configuration: config)
    defer { session.invalidateAndCancel() }
    let client = HubClient(session: session, host: endpoint, bearerToken: nil, cache: nil)
    do {
      // 1.0.3 joins multiple expand fields with commas, which Hub rejects.
      let page = try await client.listModels(search: query.trimmingCharacters(in: .whitespacesAndNewlines),
                                             limit: 12, full: true)
      try Task.checkCancellation()
      let hits = page.items.map {
        Hit(id: $0.id.rawValue, sha: $0.sha, gated: $0.gated != .notGated, private: $0.visibility != .public)
      }
      return try HubSnapshot.searchResults(JSONEncoder().encode(hits))
    } catch {
      try Task.checkCancellation()
      throw SourceFailure("Hub search failed. Narrow the query or use a public file link.")
    }
  }

  private struct Hit: Encodable {
    let id: String
    let sha: String?
    let gated: Bool
    let `private`: Bool
  }
}

/// HubClient collects search results in memory. Limit the actual response,
/// including chunked bodies, before handing data to the SDK decoder.
private final class SearchTransport: URLProtocol, @unchecked Sendable {
  private var worker: Task<Void, Never>?
  override class func canInit(with request: URLRequest) -> Bool { true }
  override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

  override func startLoading() {
    worker = Task {
      do {
        guard let url = request.url, url.scheme == "https", url.host == endpoint.host,
              url.path == "/api/models", request.httpMethod == "GET" else { throw URLError(.badURL) }
        let session = URLSession(configuration: .ephemeral, delegate: NoRedirect(), delegateQueue: nil)
        defer { session.invalidateAndCancel() }
        let (stream, response) = try await session.bytes(for: request)
        guard let http = response as? HTTPURLResponse, http.statusCode == 200,
              http.expectedContentLength <= 262144 else { throw URLError(.badServerResponse) }
        var body = Data()
        for try await byte in stream {
          guard body.count < 262144 else { throw URLError(.dataLengthExceedsMaximum) }
          body.append(byte)
        }
        try Task.checkCancellation()
        client?.urlProtocol(self, didReceive: http, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: body)
        client?.urlProtocolDidFinishLoading(self)
      } catch {
        if !Task.isCancelled { client?.urlProtocol(self, didFailWithError: error) }
      }
    }
  }

  override func stopLoading() { worker?.cancel() }

  private final class NoRedirect: NSObject, URLSessionTaskDelegate {
    func urlSession(_ session: URLSession, task: URLSessionTask,
                    willPerformHTTPRedirection response: HTTPURLResponse, newRequest request: URLRequest,
                    completionHandler: @escaping @Sendable (URLRequest?) -> Void) {
      completionHandler(nil)
    }
  }
}

/// Use the official Hub cache read-only. A miss may use NXRT's bounded,
/// resumable transport. An invalid cache hit never triggers a second download.
public struct HuggingFaceSource: ModelSource {
  public enum Policy: Sendable { case cacheOnly, cacheThenNetwork }

  public let artifact: HubArtifact
  public var filename: String { artifact.filename }
  private let cache: HubCache
  private let access: Policy

  public init(_ artifact: HubArtifact, cache: HubCache = .default, access: Policy = .cacheThenNetwork) {
    self.artifact = artifact
    self.cache = cache
    self.access = access
  }

  public func stage(in directory: URL, policy: StagingPolicy,
                    progress: @escaping TransferProgress) async throws -> URL {
    try Task.checkCancellation()
    guard artifact.bytes <= policy.maxBytes else { throw SourceFailure("File exceeds the approved model limit.") }
    struct Pin: Decodable { let repository, revision, filename: String }
    let pin = try JSONDecoder().decode(Pin.self, from: artifact.descriptor)
    if let repo = Repo.ID(rawValue: pin.repository),
       let hit = cache.cachedFilePath(repo: repo, kind: .model, revision: pin.revision, filename: pin.filename) {
      let file = hit.resolvingSymlinksInPath().standardizedFileURL
      let root = cache.cacheDirectory.resolvingSymlinksInPath().standardizedFileURL
      guard file.pathComponents.starts(with: root.pathComponents) else {
        throw SourceFailure("Pinned file is outside the Hub cache.")
      }
      let metadata = try file.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
      guard metadata.isRegularFile == true,
            metadata.fileSize.flatMap({ UInt64(exactly: $0) }) == artifact.bytes else {
        throw SourceFailure("Invalid Hub cache entry. Repair the pinned file before retrying.")
      }
      if let free = policy.availableBytes, free < artifact.bytes {
        throw SourceFailure("Insufficient space for the verified copy. Free storage and retry.")
      }
      progress(0, artifact.bytes)
      try Task.checkCancellation()
      let path = try artifact.install(transfer: file, in: directory)
      try Task.checkCancellation()
      progress(artifact.bytes, artifact.bytes)
      return path
    }
    guard access == .cacheThenNetwork else {
      throw SourceFailure("Pinned file missing from the local Hub cache. Install it before going offline.")
    }
    return try await artifact.stage(in: directory, policy: policy, progress: progress)
  }
}

private struct SourceFailure: LocalizedError {
  let errorDescription: String?
  init(_ message: String) { errorDescription = message }
}
