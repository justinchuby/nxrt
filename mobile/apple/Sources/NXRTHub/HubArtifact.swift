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

/// An explicit file selection. Resolution does not download the payload or establish
/// whether the installed model has all dependencies needed for execution.
public struct HubArtifact: Sendable {
  public let descriptor: Data
  public let bytes: UInt64
  public let url: URL
  private let basename: String
  private let json: String
  private let limit: UInt64

  /// Restore an identity supplied by the application or saved from resolve().
  public init(descriptor: Data, maxBytes: UInt64) throws {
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
                             maxBytes: UInt64, maxFiles: Int = 10000) async throws -> HubArtifact {
    guard maxFiles > 0, ![repository, revision, filename].contains(where: { $0.utf8.contains(0) })
    else { throw HubError("Use a positive file limit and Hub identifiers without NUL bytes.") }
    let address = try result { nxrt_hub_metadata_url(repository, revision, $0) }
    guard let url = URL(string: address) else { throw HubError("Invalid Hub metadata URL.") }
    var listing = Data()
    try await read(url, maxBytes: 8 * 1024 * 1024) { listing.append($0) }
    let text = try listing.withUnsafeBytes { raw in
      try result {
        nxrt_hub_resolve(repository, revision, filename, raw.bindMemory(to: UInt8.self).baseAddress,
                         raw.count, maxBytes, maxFiles, $0)
      }
    }
    return try HubArtifact(descriptor: Data(text.utf8), maxBytes: maxBytes)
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

  /// Transfer to a temporary file and publish only after native integrity checks.
  /// Budget space for both the download and the verified copy during installation.
  @discardableResult
  public func download(to directory: URL) async throws -> URL {
    _ = try localPath(directory)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    let temp = directory.appendingPathComponent(UUID().uuidString + ".part")
    try Data().write(to: temp, options: .withoutOverwriting)
    defer { try? FileManager.default.removeItem(at: temp) }
    let file = try FileHandle(forWritingTo: temp)
    do {
      try await read(url, maxBytes: bytes) { try file.write(contentsOf: $0) }
      try file.close()
    } catch {
      try? file.close()
      throw error
    }
    try Task.checkCancellation()
    return try install(transfer: temp, in: directory)
  }

  /// Use a caller-owned file, for example a background URLSession download.
  /// Performs synchronous disk I/O. The caller retains ownership of the transfer.
  @discardableResult
  public func install(transfer: URL, in directory: URL) throws -> URL {
    let root = try localPath(directory)
    let path = try localPath(transfer)
    return URL(fileURLWithPath: try result { nxrt_hub_install(json, limit, root, path, $0) })
  }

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
  if let error = operation(&out) {
    defer { nxrt_release_status(error) }
    throw HubError(String(cString: nxrt_get_error_message(error)),
                   code: nxrt_get_error_code(error).rawValue)
  }
  guard let out else { throw HubError("NXRT returned an empty Hub result.") }
  defer { nxrt_hub_release_string(out) }
  return String(cString: out)
}

private func read(_ url: URL, maxBytes: UInt64, consume: (Data) throws -> Void) async throws {
  let session = URLSession(configuration: .ephemeral)
  defer { session.invalidateAndCancel() }
  let (stream, response) = try await session.bytes(from: url)
  guard let http = response as? HTTPURLResponse, http.url?.scheme == "https" else {
    throw HubError("Expected an HTTPS response from Hugging Face.")
  }
  guard http.statusCode == 200 else {
    throw HubError("Hugging Face returned HTTP \(http.statusCode). Check public access and revision.")
  }
  if http.expectedContentLength >= 0 && UInt64(http.expectedContentLength) > maxBytes {
    throw HubError("Hugging Face response exceeds \(maxBytes) bytes. Check the selected revision.")
  }
  var chunk = Data()
  var remaining = maxBytes
  for try await byte in stream {
    guard remaining > 0 else { throw HubError("Hugging Face exceeded \(maxBytes) bytes. Retry the pinned revision.") }
    remaining -= 1
    chunk.append(byte)
    if chunk.count == 65536 {
      try Task.checkCancellation()
      try consume(chunk)
      chunk.removeAll(keepingCapacity: true)
    }
  }
  try Task.checkCancellation()
  if !chunk.isEmpty { try consume(chunk) }
}
