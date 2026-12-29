import CryptoKit
import Foundation
import NXRTHub

/// One durable staging directory per immutable Hub URL. Only the final rename
/// exposes it to the offline library. All windows share the writer guard.
actor Downloads {
  static let limit: UInt64 = 64 * 1024 * 1024
  static let shared = Downloads(directory: .applicationSupportDirectory)
  private let directory: URL
  private var busy = Set<String>()
  private let prefix = "HubDownload-"
  private let record = "download.json"

  init(directory: URL) { self.directory = directory }

  struct Item: Identifiable, Sendable {
    let id: URL
    let files: [HubArtifact]
  }

  private func stage(_ pin: HubArtifact) -> URL {
    let digest = SHA256.hash(data: Data(pin.url.absoluteString.utf8))
    return directory.appendingPathComponent(prefix + digest.map { String(format: "%02x", $0) }.joined(), isDirectory: true)
  }

  private func read(_ root: URL) throws -> [HubArtifact] {
    let url = root.appendingPathComponent(record)
    let size = try url.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey, .isSymbolicLinkKey])
    guard size.isRegularFile == true, size.isSymbolicLink != true, (size.fileSize ?? Int.max) <= 96 * 1024
    else { throw CocoaError(.fileReadCorruptFile) }
    let data = try JSONDecoder().decode([Data].self, from: Data(contentsOf: url))
    guard (1...2).contains(data.count) else { throw CocoaError(.fileReadCorruptFile) }
    let files = try data.map { try HubArtifact(descriptor: $0, maxBytes: Self.limit) }
    guard stage(files[0]).lastPathComponent == root.lastPathComponent else { throw CocoaError(.fileReadCorruptFile) }
    return files
  }

  func list() throws -> [Item] {
    let roots = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
    return roots.compactMap { url -> Item? in
      let name = url.lastPathComponent
      guard name.hasPrefix(prefix), name.count == prefix.count + 64,
            name.dropFirst(prefix.count).allSatisfy(\.isHexDigit),
            let flags = try? url.resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey]),
            flags.isDirectory == true, flags.isSymbolicLink != true else { return nil }
      return Item(id: url, files: (try? read(url)) ?? [])
    }.sorted { $0.id.path < $1.id.path }
  }

  func discard(_ item: Item) throws {
    guard !busy.contains(item.id.lastPathComponent), try list().contains(where: { $0.id == item.id }) else {
      throw LabError("This download is busy or already removed.")
    }
    try FileManager.default.removeItem(at: item.id)
  }

  func install(_ pin: HubArtifact, companions: [HubArtifact], progress: Progress?) async throws -> URL {
    var root = stage(pin)
    guard busy.insert(root.lastPathComponent).inserted else { throw LabError("This download is already active.") }
    defer { busy.remove(root.lastPathComponent) }
    let fm = FileManager.default
    let files = [pin] + companions
    guard files.count <= 2 else { throw LabError("Choose a model and at most one companion.") }
    let destination = directory.appendingPathComponent("ModelLab-" + UUID().uuidString, isDirectory: true)
    if fm.fileExists(atPath: root.path) {
      let flags = try root.resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey])
      guard flags.isDirectory == true, flags.isSymbolicLink != true,
            let saved = try? read(root), saved.map(\.descriptor) == files.map(\.descriptor) else {
        throw LabError("Different or unreadable download plan. Resume or discard the saved download first.")
      }
    } else {
      try fm.createDirectory(at: root, withIntermediateDirectories: true)
      var flags = URLResourceValues()
      flags.isExcludedFromBackup = true
      try root.setResourceValues(flags)
      try JSONEncoder().encode(files.map(\.descriptor)).write(to: root.appendingPathComponent(record), options: .atomic)
    }
    var completed: Int64 = 0
    for file in files {
      try Task.checkCancellation()
      if (try? file.open(in: root)) == nil {
        // A companion may have consumed space since the previous query.
        root.removeCachedResourceValue(forKey: .volumeAvailableCapacityKey)
        let free = try? root.resourceValues(forKeys: [.volumeAvailableCapacityKey]).volumeAvailableCapacity
        let base = completed
        try await file.download(to: root, availableBytes: free.flatMap { UInt64(exactly: $0) }) { received, _ in
          progress?.completedUnitCount = base + Int64(received)
        }
      }
      completed += Int64(file.bytes)
      progress?.completedUnitCount = completed
    }
    try Task.checkCancellation()
    try pin.descriptor.write(to: root.appendingPathComponent("hub.json"), options: .atomic)
    try fm.moveItem(at: root, to: destination)
    try? fm.removeItem(at: destination.appendingPathComponent(record))
    return destination
  }
}
