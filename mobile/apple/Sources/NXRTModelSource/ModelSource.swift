import Foundation

/// A filename hint for selecting a runnable entrypoint. It does not verify
/// content or device compatibility. Other files may still be companions.
public enum ModelFileFormat: String, Sendable {
  case onnx
  case package = "nxrtpackage"

  public init?(filename: String) {
    let leaf = filename.split(separator: "/", omittingEmptySubsequences: false).last ?? ""
    guard let dot = leaf.lastIndex(of: "."), dot != leaf.startIndex else { return nil }
    self.init(rawValue: leaf[leaf.index(after: dot)...].lowercased())
  }
}

/// One explicitly selected input. The store owns the private staging directory,
/// atomic publication, leases and eviction. Implementations never publish a model.
public protocol ModelSource: Sendable {
  /// Only a display name. Never use it as a storage key or a relative path.
  var filename: String { get }
  /// Return a complete file inside the caller's private directory. Transfers
  /// must enforce the budget even when metadata or content length is missing.
  func stage(in directory: URL, policy: StagingPolicy,
             progress: @escaping TransferProgress) async throws -> URL
}

/// Received bytes, then expected bytes when known. A restarted transfer may reset.
public typealias TransferProgress = @Sendable (UInt64, UInt64?) -> Void

public struct StagingPolicy: Sendable {
  public let maxBytes: UInt64
  public let availableBytes: UInt64?
  /// Optional private partial transfer journal on the installation volume.
  public let partials: URL?

  public init(maxBytes: UInt64, availableBytes: UInt64? = nil, partials: URL? = nil) {
    self.maxBytes = maxBytes
    self.availableBytes = availableBytes
    self.partials = partials
  }
}

public extension ModelSource {
  func stage(in directory: URL, policy: StagingPolicy) async throws -> URL {
    try await stage(in: directory, policy: policy) { _, _ in }
  }
}

public struct LocalFileSource: ModelSource {
  private let url: URL
  public var filename: String { url.lastPathComponent }
  public init(_ url: URL) { self.url = url }

  public func stage(in directory: URL, policy: StagingPolicy,
                    progress: @escaping TransferProgress) async throws -> URL {
    try Task.checkCancellation()
    guard url.isFileURL, directory.isFileURL else { throw SourceError("Choose a local file and a private staging folder.") }
    let scoped = url.startAccessingSecurityScopedResource()
    defer { if scoped { url.stopAccessingSecurityScopedResource() } }
    let meta = try url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
    guard meta.isRegularFile == true else { throw SourceError("Choose a regular file to import.") }
    let expected = meta.fileSize.flatMap { UInt64(exactly: $0) }
    let limit = min(policy.maxBytes, policy.availableBytes ?? .max)
    let tooLarge = SourceError("Import exceeds \(limit) bytes. Check free space and the model limit.")
    if let expected, expected > limit { throw tooLarge }
    let input = try FileHandle(forReadingFrom: url)
    defer { try? input.close() }
    let target = directory.appendingPathComponent(UUID().uuidString)
    try Data().write(to: target, options: .withoutOverwriting)
    var complete = false
    defer { if !complete { try? FileManager.default.removeItem(at: target) } }
    let output = try FileHandle(forWritingTo: target)
    defer { if !complete { try? output.close() } }
    var total: UInt64 = 0
    while let chunk = try input.read(upToCount: 65536), !chunk.isEmpty {
      try Task.checkCancellation()
      guard UInt64(chunk.count) <= limit - total else { throw tooLarge }
      try output.write(contentsOf: chunk)
      total += UInt64(chunk.count)
      progress(total, expected)
    }
    try Task.checkCancellation()
    guard total > 0, expected == nil || total == expected else {
      throw SourceError("The file was empty or changed during import. Select a complete file and retry.")
    }
    try output.close()
    complete = true
    return target
  }
}

private struct SourceError: LocalizedError {
  let errorDescription: String?
  init(_ message: String) { errorDescription = message }
}
