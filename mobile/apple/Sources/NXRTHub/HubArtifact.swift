import CNXRT
import Foundation

public struct HubError: LocalizedError, Sendable {
  public let code: UInt32?
  public let message: String
  public var errorDescription: String? { message }

  init(_ message: String, code: UInt32? = nil) {
    self.message = message
    self.code = code
  }
}

/// Storage only. A nil shortfall means the disk budget was unknown.
public struct InstallReport: Decodable, Sendable {
  public let downloadBytes: UInt64
  public let installedBytes: UInt64
  public let peakPayloadBytes: UInt64
  public let availableBytes: UInt64?
  public let shortfallBytes: UInt64?
  public let explanation: String
}

/// Offline file selection. Resolve a moving revision before asking to install.
public struct HubFileLink: Decodable, Sendable {
  public let repository: String
  public let revision: String
  public let filename: String

  public init(repository: String, revision: String, filename: String) {
    self.repository = repository
    self.revision = revision
    self.filename = filename
  }

  public static func parse(_ link: String) throws -> Self {
    guard !link.utf8.contains(0) else { throw HubError("Remove NUL bytes from the link.") }
    let text = try result { nxrt_hub_parse_link(link, $0) }
    return try JSONDecoder().decode(Self.self, from: Data(text.utf8))
  }
}

public struct HubModel: Sendable, Decodable {
  public let repository: String
  public let revision: String
  public let restricted: Bool
}

public struct HubFile: Sendable, Decodable {
  public let name: String
  public let bytes: UInt64
  public let sha256: String?
}

/// Repository declarations from a fresh listing. Separate from download identity.
public struct HubNotice: Sendable, Decodable, Equatable {
  public let cardUrl: URL
  public let licenses: [String]
  public let restricted: Bool?
}

/// A bounded, immutable listing. Search and browse transfer metadata only.
public struct HubSnapshot: Sendable {
  public let repository: String
  public let revision: String
  public let files: [HubFile]
  public let notice: HubNotice
  private let listing: Data
  private let maxFiles: Int
  private let access: HubAccess?

  /// Validate user input before sending it to a catalog adapter.
  public static func searchURL(_ query: String) throws -> URL {
    guard !query.utf8.contains(0) else { throw HubError("Remove NUL bytes from the search query.") }
    let address = try result { nxrt_hub_search_url(query, $0) }
    guard let url = URL(string: address) else { throw HubError("Invalid Hub search URL.") }
    return url
  }

  public static func search(_ query: String, access: HubAccess? = nil) async throws -> [HubModel] {
    let url = try searchURL(query)
    var data = Data()
    try await read(url, maxBytes: 256 * 1024, access: access) { data.append($0) }
    return try searchResults(data)
  }

  /// Admit at most twelve Hub hits through the same checks as native search.
  public static func searchResults(_ data: Data) throws -> [HubModel] {
    let text = try data.withUnsafeBytes { raw in
      try result { nxrt_hub_search_results(raw.bindMemory(to: UInt8.self).baseAddress, raw.count, $0) }
    }
    return try JSONDecoder().decode([HubModel].self, from: Data(text.utf8))
  }

  public static func browse(repository: String, revision: String = "main",
                            maxFiles: Int = 10000, access: HubAccess? = nil) async throws -> Self {
    guard maxFiles > 0, !repository.utf8.contains(0), !revision.utf8.contains(0)
    else { throw HubError("Use a positive file limit and Hub identifiers without NUL bytes.") }
    let listing = try await metadata(repository, revision, access)
    let text = try listing.withUnsafeBytes { raw in
      try result {
        nxrt_hub_browse(repository, revision, raw.bindMemory(to: UInt8.self).baseAddress,
                        raw.count, maxFiles, $0)
      }
    }
    struct View: Decodable { let revision: String; let files: [HubFile]; let notice: HubNotice }
    let view = try JSONDecoder().decode(View.self, from: Data(text.utf8))
    return Self(repository: repository, revision: view.revision, files: view.files,
                notice: view.notice, listing: listing, maxFiles: maxFiles, access: access)
  }

  /// Offline. Revalidate the exact path against the original listing and commit.
  public func select(filename: String, maxBytes: UInt64) throws -> HubArtifact {
    guard !filename.utf8.contains(0) else { throw HubError("Remove NUL bytes from the filename.") }
    var artifact = try HubArtifact.resolve(repository, revision, filename, maxBytes, maxFiles, listing)
    artifact.access = access
    return artifact
  }
}

private func metadata(_ repository: String, _ revision: String, _ access: HubAccess?) async throws -> Data {
  let address = try result { nxrt_hub_metadata_url(repository, revision, $0) }
  guard let url = URL(string: address) else { throw HubError("Invalid Hub metadata URL.") }
  var listing = Data()
  try await read(url, maxBytes: 8 * 1024 * 1024, access: access) { listing.append($0) }
  return listing
}

/// An explicit file selection. Resolution does not download the payload or establish
/// whether the installed model has all dependencies needed for execution.
public struct HubArtifact: Sendable {
  public let descriptor: Data
  public let bytes: UInt64
  public let url: URL
  public let notice: HubNotice?
  private let basename: String
  private let json: String
  private let limit: UInt64
  fileprivate var access: HubAccess?

  /// Bind network operations on this copy only. The descriptor remains credential-free.
  public func withAccess(_ access: HubAccess) -> Self {
    var copy = self
    copy.access = access
    return copy
  }

  /// Restore an identity supplied by the application or saved from resolve().
  public init(descriptor: Data, maxBytes: UInt64) throws {
    try self.init(descriptor: descriptor, maxBytes: maxBytes, notice: nil)
  }

  private init(descriptor: Data, maxBytes: UInt64, notice: HubNotice?) throws {
    self.notice = notice
    guard descriptor.count <= 32 * 1024,
          let text = String(data: descriptor, encoding: .utf8), !text.utf8.contains(0)
    else { throw HubError("Expected a UTF-8 Hub descriptor up to 32 KiB without NUL bytes.") }
    let address = try result { nxrt_hub_file_url(text, maxBytes, $0) }
    guard let url = URL(string: address) else { throw HubError("Invalid Hub artifact URL.") }
    struct Size: Decodable { let bytes: UInt64 }
    bytes = try JSONDecoder().decode(Size.self, from: descriptor).bytes
    basename = try result { nxrt_hub_basename(text, maxBytes, $0) }
    self.descriptor = descriptor
    self.url = url
    json = text
    limit = maxBytes
  }

  /// Fetch metadata only. Confirm the returned file size with the user before installing.
  public static func resolve(repository: String, revision: String = "main", filename: String,
                             maxBytes: UInt64, maxFiles: Int = 10000, access: HubAccess? = nil) async throws -> HubArtifact {
    guard maxFiles > 0, ![repository, revision, filename].contains(where: { $0.utf8.contains(0) })
    else { throw HubError("Use a positive file limit and Hub identifiers without NUL bytes.") }
    let listing = try await metadata(repository, revision, access)
    var artifact = try resolve(repository, revision, filename, maxBytes, maxFiles, listing)
    artifact.access = access
    return artifact
  }

  fileprivate static func resolve(_ repository: String, _ revision: String, _ filename: String,
                                  _ maxBytes: UInt64, _ maxFiles: Int, _ listing: Data) throws -> HubArtifact {
    let text = try listing.withUnsafeBytes { raw in
      try result {
        nxrt_hub_review(repository, revision, filename, raw.bindMemory(to: UInt8.self).baseAddress,
                         raw.count, maxBytes, maxFiles, $0)
      }
    }
    struct Review: Decodable { let descriptor: String; let notice: HubNotice }
    let review = try JSONDecoder().decode(Review.self, from: Data(text.utf8))
    return try HubArtifact(descriptor: Data(review.descriptor.utf8), maxBytes: maxBytes, notice: review.notice)
  }

  /// No I/O. Assumes a fresh download and verified copy on the same volume.
  public func inspectInstall(availableBytes: UInt64? = nil) throws -> InstallReport {
    let text = try result { out in
      if var budget = availableBytes {
        return nxrt_hub_inspect_install(json, limit, &budget, out)
      }
      return nxrt_hub_inspect_install(json, limit, nil, out)
    }
    return try JSONDecoder().decode(InstallReport.self, from: Data(text.utf8))
  }

  /// Read an unverified suffix for inspection only. Never publishes or resumes a transfer.
  public func previewTail(maxBytes: UInt64 = 262144) async throws -> Data {
    try await previewTail(maxBytes: maxBytes, configuration: .ephemeral)
  }

  func previewTail(maxBytes: UInt64, configuration: URLSessionConfiguration) async throws -> Data {
    guard maxBytes > 0, maxBytes <= 262144, bytes > 0 else { throw HubError("Choose 1 to 262144 preview bytes.") }
    let size = min(bytes, maxBytes)
    let start = bytes - size
    var data = Data()
    try await read(url, maxBytes: bytes, access: access, offset: start, configuration: configuration, preview: true,
                   accept: { status, range in
      guard status == 206, range == "bytes \(start)-\(bytes - 1)/\(bytes)" else {
        throw HubError("Expected the exact preview range. No full download requested.")
      }
    }) { data.append($0) }
    guard data.count == size else { throw HubError("Incomplete preview. Retry the pinned revision.") }
    return data
  }

  /// Pause by cancelling the task. Retry with the same private cache to resume.
  /// Progress runs on the transfer executor and can reset when Range is ignored.
  /// Only a successful return denotes a verified installation.
  @discardableResult
  public func download(to directory: URL, cache: URL? = nil,
                       progress: @escaping @Sendable (UInt64, UInt64) -> Void = { _, _ in }) async throws -> URL {
    try await download(to: directory, cache: cache, configuration: .ephemeral, progress: progress)
  }

  /// Check a fresh free-space estimate against remaining payload on the installation volume.
  /// The default transfer cache must be on that volume. A nil estimate skips the check.
  @discardableResult
  public func download(to directory: URL, availableBytes: UInt64?,
                       progress: @escaping @Sendable (UInt64, UInt64) -> Void = { _, _ in }) async throws -> URL {
    try await download(to: directory, configuration: .ephemeral, availableBytes: availableBytes, progress: progress)
  }

  @discardableResult
  func download(to directory: URL, cache: URL? = nil, configuration: URLSessionConfiguration,
                availableBytes: UInt64? = nil,
                progress: @escaping @Sendable (UInt64, UInt64) -> Void = { _, _ in }) async throws -> URL {
    try access?.check()
    let root = try localPath(directory)
    let partials = try localPath(cache ?? directory.appendingPathComponent(".transfers"))
    try Task.checkCancellation()
    var transfer: OpaquePointer?
    var offset: UInt64 = 0
    try checkTransfer(nxrt_hub_transfer_begin(json, limit, partials, &transfer, &offset))
    defer { nxrt_hub_transfer_release(transfer) }
    if let availableBytes {
      let needed = try inspectInstall().peakPayloadBytes - offset
      guard availableBytes >= needed else {
        throw HubError("Insufficient disk space. Free another \(needed - availableBytes) B and retry.")
      }
    }
    progress(offset, bytes)
    try Task.checkCancellation()
    if offset < bytes {
      let start = offset
      try await read(url, maxBytes: bytes, access: access, offset: start, configuration: configuration, accept: { status, range in
        try checkTransfer(nxrt_hub_transfer_accept(transfer, status, range))
        #if TEST_HUB_RECOVERY
        if start > 0 {
          // Report only the accepted range and status, never a signed URL.
          let file = URL.applicationSupportDirectory.appendingPathComponent("recovery-response")
          try Data("\(start) \(status)".utf8).write(to: file, options: .atomic)
        }
        #endif
        if status == 200 && start != 0 {
          offset = 0
          progress(offset, bytes)
        }
      }) { chunk in
        try chunk.withUnsafeBytes { raw in
          try checkTransfer(nxrt_hub_transfer_write(transfer, raw.bindMemory(to: UInt8.self).baseAddress, raw.count))
        }
        offset += UInt64(chunk.count)
        progress(offset, bytes)
      }
    }
    try Task.checkCancellation()
    try access?.check()
    return URL(fileURLWithPath: try result { nxrt_hub_transfer_finish(transfer, root, $0) })
  }

  /// Use a caller-owned file, for example a background URLSession download.
  /// Performs synchronous disk I/O. The caller retains ownership of the transfer.
  @discardableResult
  public func install(transfer: URL, in directory: URL) throws -> URL {
    let root = try localPath(directory)
    let path = try localPath(transfer)
    return URL(fileURLWithPath: try result { nxrt_hub_install(json, limit, root, path, $0) })
  }

  /// Credential-free identity for matching ordered selections without retaining raw descriptors.
  public struct Identity: Hashable, Sendable {
    public let url: URL
    public let bytes: UInt64
    fileprivate let basename: String
  }

  // Rust derives the content-addressed basename from the pin's digest.
  public var identity: Identity { Identity(url: url, bytes: bytes, basename: basename) }

  /// For existence checks and deletion only. Call open before use.
  public func file(in directory: URL) -> URL { directory.appendingPathComponent(basename) }

  /// Synchronously revalidate a local file. Never contacts the Hub.
  public func open(in directory: URL) throws -> URL {
    let root = try localPath(directory)
    return URL(fileURLWithPath: try result { nxrt_hub_open(json, limit, root, $0) })
  }
}

private func localPath(_ url: URL) throws -> String {
  let path = url.path(percentEncoded: false)
  guard url.isFileURL, !path.isEmpty, !path.utf8.contains(0) else {
    throw HubError("Provide a local file URL without embedded NUL bytes.")
  }
  return path
}

private func result(_ operation: (UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>) -> OpaquePointer?)
  throws -> String
{
  var out: UnsafeMutablePointer<CChar>?
  try checkTransfer(operation(&out))
  guard let out else { throw HubError("NXRT returned an empty Hub result.") }
  defer { nxrt_hub_release_string(out) }
  return String(cString: out)
}

private func checkTransfer(_ error: OpaquePointer?) throws {
  if let error {
    defer { nxrt_release_status(error) }
    throw HubError(String(cString: nxrt_get_error_message(error)),
                   code: nxrt_get_error_code(error).rawValue)
  }
}

// Rebuild each GET so a CDN redirect cannot strip the byte range or change
// the encoding. Reject a downgrade before sending anything to the next hop.
private final class ManualRedirect: NSObject, URLSessionTaskDelegate {
  let access: HubAccess?

  init(access: HubAccess?) { self.access = access }

  // Synchronous task creation closes the gap between authorizing the request
  // and revoke() enumerating outstanding tasks.
  func urlSession(_ session: URLSession, didCreateTask task: URLSessionTask) {
    do { try access?.check() } catch { task.cancel() }
  }

  func urlSession(_ session: URLSession, task: URLSessionTask,
                  willPerformHTTPRedirection response: HTTPURLResponse,
                  newRequest request: URLRequest,
                  completionHandler: @escaping @Sendable (URLRequest?) -> Void) {
    completionHandler(nil)
  }
}

private func openResponse(_ url: URL, session: URLSession, access: HubAccess?, offset: UInt64, lastByte: UInt64?)
  async throws -> (URLSession.AsyncBytes, HTTPURLResponse)
{
  var target = url
  var onHub = true
  for hop in 0...8 {
    try Task.checkCancellation()
    guard target.scheme?.lowercased() == "https", target.host?.isEmpty == false,
          target.user == nil, target.password == nil else {
      throw HubError("Expected an HTTPS Hub destination without embedded credentials. Check the link.")
    }
    var request = URLRequest(url: target)
    // A CDN cannot re-enable authentication by redirecting back to the Hub.
    onHub = onHub && target.absoluteString.hasPrefix("https://huggingface.co/")
    try access?.check()
    if onHub { try access?.authorize(&request) }
    request.setValue("identity", forHTTPHeaderField: "Accept-Encoding")
    if let lastByte {
      request.setValue("bytes=\(offset)-\(lastByte)", forHTTPHeaderField: "Range")
    } else if offset > 0 { request.setValue("bytes=\(offset)-", forHTTPHeaderField: "Range") }
    let (stream, response) = try await session.bytes(for: request)
    guard let http = response as? HTTPURLResponse, http.url?.scheme?.lowercased() == "https" else {
      throw HubError("Expected an HTTPS response from Hugging Face.")
    }
    switch http.statusCode {
    case 301, 302, 303, 307, 308:
      stream.task.cancel()
      guard hop < 8, let location = http.value(forHTTPHeaderField: "Location"), !location.isEmpty,
            let next = URL(string: location, relativeTo: target)?.absoluteURL else { break }
      target = next
      continue
    case 401, 403:
      throw HubError("Hugging Face returned HTTP \(http.statusCode). Check access or choose a public model.")
    case 429:
      throw HubError("Hugging Face rate limit (HTTP 429). Wait before retrying the download.")
    case 200, 206: return (stream, http)
    default:
      throw HubError("Hugging Face returned HTTP \(http.statusCode). Check public access and revision.")
    }
    break
  }
  throw HubError("Invalid or excessive Hub redirects. Check the link and retry.")
}

private func read(_ url: URL, maxBytes: UInt64, access: HubAccess?, offset: UInt64 = 0,
                  configuration: URLSessionConfiguration = .ephemeral,
                  preview: Bool = false, accept: ((UInt32, String?) throws -> Void)? = nil,
                  consume: (Data) throws -> Void) async throws {
  #if TEST_HUB_RECOVERY
  precondition(ProcessInfo.processInfo.environment["NXRT_RECOVERY_OFFLINE"] == nil,
               "Unexpected Hub request during cold recovery")
  #endif
  let session = URLSession(configuration: configuration, delegate: ManualRedirect(access: access), delegateQueue: nil)
  defer {
    access?.remove(session)
    session.invalidateAndCancel()
  }
  try access?.register(session)
  let (stream, http) = try await openResponse(url, session: session, access: access,
                                              offset: offset, lastByte: preview ? maxBytes - 1 : nil)
  try access?.check()
  var remaining = http.statusCode == 206 ? maxBytes - offset : maxBytes
  if http.expectedContentLength >= 0 && UInt64(http.expectedContentLength) > remaining {
    throw HubError("Hugging Face response exceeds \(remaining) bytes. Check the selected revision.")
  }
  if let accept {
    let encoding = http.value(forHTTPHeaderField: "Content-Encoding") ?? "identity"
    guard encoding.lowercased() == "identity" else { throw HubError("Retry with an uncompressed Hub response.") }
    try accept(UInt32(http.statusCode), http.value(forHTTPHeaderField: "Content-Range"))
  } else if http.statusCode != 200 {
    throw HubError("Hugging Face returned HTTP \(http.statusCode). Check public access and revision.")
  }
  var chunk = Data()
  for try await byte in stream {
    guard remaining > 0 else { throw HubError("Hugging Face exceeded \(maxBytes) bytes. Retry the pinned revision.") }
    remaining -= 1
    chunk.append(byte)
    if chunk.count == 65536 {
      try Task.checkCancellation()
      try access?.check()
      try consume(chunk)
      chunk.removeAll(keepingCapacity: true)
    }
  }
  try Task.checkCancellation()
  try access?.check()
  if !chunk.isEmpty { try consume(chunk) }
}

/// A pinned graph and the files required by its external tensor declarations.
/// Persist the descriptor in private storage. Obtain consent before downloading files.
public struct HubGroup: Sendable {
  public let descriptor: Data
  public let files: [HubArtifact]
  public let downloadBytes: UInt64
  public let additionalPeakBytes: UInt64
  private let maxBytes: UInt64
  private let maxFiles: Int

  /// Fetch metadata for the graph's pinned revision. No weight transfer.
  public static func plan(graph: HubArtifact, in directory: URL, maxBytes: UInt64,
                          maxFiles: Int = 10000) async throws -> Self {
    struct Pin: Decodable {
      let repository: String
      let revision: String
    }
    let pin = try JSONDecoder().decode(Pin.self, from: graph.descriptor)
    let listing = try await metadata(pin.repository, pin.revision, graph.access)
    try Task.checkCancellation()
    return try plan(graph: graph, in: directory, listing: listing, maxBytes: maxBytes, maxFiles: maxFiles)
  }

  /// Synchronous disk inspection using a previously fetched sized listing.
  public static func plan(graph: HubArtifact, in directory: URL, listing: Data, maxBytes: UInt64,
                          maxFiles: Int = 10000) throws -> Self {
    guard maxFiles > 0 else { throw HubError("Provide a positive file limit.") }
    let root = try localPath(directory)
    let json = String(decoding: graph.descriptor, as: UTF8.self)
    let text = try listing.withUnsafeBytes { raw in
      try result {
        nxrt_hub_plan_external(json, root, raw.bindMemory(to: UInt8.self).baseAddress, raw.count,
                               maxBytes, maxFiles, $0)
      }
    }
    let data = Data(text.utf8)
    guard let object = try JSONSerialization.jsonObject(with: data) as? [String: Any],
          let dependencies = object["files"] as? [[String: Any]]
    else { throw HubError("Invalid Hub plan. Check the linked NXRT library version.") }
    let files = try dependencies.map {
      var file = try HubArtifact(descriptor: JSONSerialization.data(withJSONObject: $0), maxBytes: maxBytes)
      file.access = graph.access
      return file
    }
    struct Report: Decodable {
      let downloadBytes: UInt64
      let additionalPeakBytes: UInt64
    }
    let report = try JSONDecoder().decode(Report.self, from: data)
    return Self(descriptor: data, files: files, downloadBytes: report.downloadBytes,
                additionalPeakBytes: report.additionalPeakBytes, maxBytes: maxBytes, maxFiles: maxFiles)
  }

  /// Assemble the graph and all downloaded files in an exclusive private directory.
  public func publish(in directory: URL) throws -> URL {
    try Self.path(descriptor, directory, maxBytes, maxFiles, true)
  }

  /// Reverify a trusted saved plan against its installed tree without network access.
  public static func open(descriptor: Data, in directory: URL, maxBytes: UInt64,
                          maxFiles: Int = 10000) throws -> URL {
    try path(descriptor, directory, maxBytes, maxFiles, false)
  }

  private static func path(_ descriptor: Data, _ directory: URL, _ maxBytes: UInt64,
                           _ maxFiles: Int, _ publish: Bool) throws -> URL {
    guard maxFiles > 0, descriptor.count <= 8 * 1024 * 1024,
          let plan = String(data: descriptor, encoding: .utf8), !plan.utf8.contains(0)
    else { throw HubError("Use a positive file count and a saved UTF-8 Hub plan up to 8 MiB.") }
    let root = try localPath(directory)
    return URL(fileURLWithPath: try result {
      nxrt_hub_group_path(plan, root, maxBytes, maxFiles, publish ? 1 : 0, $0)
    })
  }
}
