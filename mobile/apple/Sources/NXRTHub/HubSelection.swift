import Foundation

/// Ordered pins for one repository snapshot. The first file is the entrypoint.
/// Persist descriptor in the private installation before atomic publication.
public struct HubSelection: Sendable {
  public static let descriptorLimit = 4 * 1024 * 1024
  public let files: [HubArtifact]
  public let bytes: UInt64
  public let descriptor: Data

  public init(_ entrypoint: HubArtifact, companions: [HubArtifact] = [], maxBytes: UInt64) throws {
    guard companions.count < 64 else { throw HubError("Select at most 64 files from one revision.") }
    let files = [entrypoint] + companions
    let decoder = JSONDecoder()
    let first = try decoder.decode(HubFileLink.self, from: entrypoint.descriptor)
    var names = Set<String>()
    var total: UInt64 = 0
    for file in files {
      let pin = try decoder.decode(HubFileLink.self, from: file.descriptor)
      guard pin.repository == first.repository, pin.revision == first.revision else {
        throw HubError("Mixed Hub snapshots. Select all files from the same repository and commit.")
      }
      guard names.insert(pin.filename).inserted else { throw HubError("Duplicate Hub path. Select each file once.") }
      guard file.bytes <= maxBytes - total else { throw HubError("Selection exceeds the model limit. Choose fewer files.") }
      total += file.bytes
    }
    self.files = files
    bytes = total
    descriptor = companions.isEmpty ? entrypoint.descriptor :
      try JSONEncoder().encode(files.map { String(decoding: $0.descriptor, as: UTF8.self) })
    guard descriptor.count <= Self.descriptorLimit else { throw HubError("Hub selection exceeds 4 MiB. Choose fewer files.") }
  }

  public init(descriptor: Data, maxBytes: UInt64) throws {
    guard descriptor.count <= Self.descriptorLimit else { throw HubError("Oversized Hub selection. Reinstall this model.") }
    if descriptor.first(where: { ![9, 10, 13, 32].contains($0) }) == 91 {
      let pins = try JSONDecoder().decode([String].self, from: descriptor)
      guard (2...64).contains(pins.count) else { throw HubError("Expected 2–64 Hub pins. Reinstall this model.") }
      let files = try pins.map { try HubArtifact(descriptor: Data($0.utf8), maxBytes: maxBytes) }
      try self.init(files[0], companions: Array(files.dropFirst()), maxBytes: maxBytes)
    } else {
      try self.init(HubArtifact(descriptor: descriptor, maxBytes: maxBytes), maxBytes: maxBytes)
    }
  }

  /// Recheck every digest offline before exposing any of the selected paths.
  public func open(in directory: URL) throws -> [URL] {
    try files.map { try $0.open(in: directory) }
  }
}
