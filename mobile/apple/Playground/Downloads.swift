import CryptoKit
import Foundation
import NXRTHub
import NXRTModelSource
import NXRTHuggingFace

/// One durable staging directory per immutable Hub URL. Only the final rename
/// exposes it to the offline library. All windows share the writer guard.
actor Downloads {
  static let limit: UInt64 = 64 * 1024 * 1024
  static let ceiling: UInt64 = 4096 * 1024 * 1024
  static let graphCeiling: UInt64 = 2048 * 1024 * 1024

  static func check(_ files: [HubArtifact], budget: UInt64) throws {
    var remaining = min(budget, ceiling)
    for file in files {
      guard file.bytes <= remaining else {
        throw LabError("Download exceeds the model limit. Raise it or choose a smaller model.")
      }
      remaining -= file.bytes
    }
    if let graph = files.first, graph.url.pathExtension.lowercased() == "onnx", graph.bytes > graphCeiling {
      throw LabError("Binary ONNX graphs must fit in 2 GiB. Use external weights or a package.")
    }
  }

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
    let files = try data.map { try HubArtifact(descriptor: $0, maxBytes: Self.ceiling) }
    try Self.check(files, budget: Self.ceiling)
    _ = try HubSelection(files[0], companions: Array(files.dropFirst()), maxBytes: Self.ceiling)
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

  func install(_ pin: HubArtifact, companions: [HubArtifact], progress: Progress?, budget: UInt64 = Downloads.limit) async throws -> URL {
    let root = stage(pin)
    guard busy.insert(root.lastPathComponent).inserted else { throw LabError("This download is already active.") }
    defer { busy.remove(root.lastPathComponent) }
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    let files = [pin] + companions
    guard files.count <= 2 else { throw LabError("Choose a model and at most one companion.") }
    try Self.check(files, budget: budget)
    let selection = try HubSelection(pin, companions: companions, maxBytes: budget)
    let destination = directory.appendingPathComponent("ModelLab-" + UUID().uuidString, isDirectory: true)
    try await ModelFiles.shared.reserving(destination, adding: selection.bytes) {
      try await self.transfer(selection, into: root, destination: destination, progress: progress)
    }
    return destination
  }

  private func transfer(_ selection: HubSelection, into stage: URL, destination: URL, progress: Progress?) async throws {
    let fm = FileManager.default
    let files = selection.files
    var root = stage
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
        let source: any ModelSource = HuggingFaceSource(file)
        let policy = StagingPolicy(maxBytes: file.bytes, availableBytes: free.flatMap { UInt64(exactly: $0) })
        _ = try await source.stage(in: root, policy: policy) { received, _ in
          progress?.completedUnitCount = base + Int64(received)
        }
      }
      completed += Int64(file.bytes)
      progress?.completedUnitCount = completed
    }
    try Task.checkCancellation()
    // An official cache hit can satisfy a previously interrupted transfer.
    // Never publish leftover partials with the verified installation.
    let partials = root.appendingPathComponent(".transfers")
    if fm.fileExists(atPath: partials.path) { try fm.removeItem(at: partials) }
    try selection.descriptor.write(to: root.appendingPathComponent("hub.json"), options: .atomic)
    try fm.moveItem(at: root, to: destination)
    try? fm.removeItem(at: destination.appendingPathComponent(record))
  }
}

/// One process owns the app-private library. Installation paths are unique and
/// never reused. Keep the marker outside the tree until recursive removal ends.
actor ModelFiles {
  static let shared = ModelFiles()
  private var users: [String: Int] = [:]
  private var reservations: [URL: UInt64] = [:]
  private let fm = FileManager.default
  private let retired = ".delete-"

  private func valid(_ name: String) -> Bool {
    name == "ModelLab" || (name.hasPrefix("ModelLab-") && UUID(uuidString: String(name.dropFirst(9))) != nil)
  }

  private func marker(_ root: URL) -> URL {
    root.deletingLastPathComponent().appendingPathComponent(retired + root.lastPathComponent)
  }

  private func installed(_ root: URL) -> Bool {
    guard valid(root.lastPathComponent),
          let flags = try? URL(fileURLWithPath: root.path).resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey])
    else { return false }
    return flags.isDirectory == true && flags.isSymbolicLink != true
  }

  private func reclaim(_ root: URL) throws {
    guard users[root.path] == nil, fm.fileExists(atPath: marker(root).path) else { return }
    if fm.fileExists(atPath: root.path) {
      guard installed(root) else { throw LabError("Cannot remove an invalid model directory. Check local storage.") }
      try fm.removeItem(at: root)
    }
    try fm.removeItem(at: marker(root))
  }

  func remove(_ root: URL) throws {
    guard installed(root) else { throw LabError("Model already removed. Reopen the library.") }
    if !fm.fileExists(atPath: marker(root).path) {
      try Data().write(to: marker(root), options: .atomic)
    }
    try reclaim(root)
  }

  func roots(in directory: URL) throws -> [URL] {
    let files = try fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
    for file in files where file.lastPathComponent.hasPrefix(retired) {
      let name = String(file.lastPathComponent.dropFirst(retired.count))
      if valid(name) { try reclaim(directory.appendingPathComponent(name, isDirectory: true)) }
    }
    return files.filter { installed($0) && !fm.fileExists(atPath: marker($0).path) }
  }

  func withLease(_ root: URL, _ operation: @MainActor @Sendable () async throws -> Void) async throws {
    guard installed(root), !fm.fileExists(atPath: marker(root).path) else {
      throw LabError("Model removed. Reopen the library or install it again.")
    }
    users[root.path, default: 0] += 1
    defer {
      users[root.path, default: 0] -= 1
      if users[root.path] == 0 {
        users.removeValue(forKey: root.path)
        // A failed cleanup leaves the marker for the next scan. Preserve the operation's result.
        try? reclaim(root)
      }
    }
    try Task.checkCancellation()
    try await operation()
  }
}

extension ModelFiles {
  struct Budget: Sendable {
    let charged: UInt64
    let limit: UInt64?
  }

  // One logical copy of each top-level payload. The assembly can be hard
  // links or verified copies. Filesystem headroom is checked independently.
  func payload(_ root: URL) throws -> UInt64 {
    let keys: Set<URLResourceKey> = [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey]
    let files = try fm.contentsOfDirectory(at: root, includingPropertiesForKeys: Array(keys), options: .skipsHiddenFiles)
    var total: UInt64 = 0
    for file in files where !["title", "hub.json", "group.json", "pending.json", "download.json"].contains(file.lastPathComponent) {
      let info = try file.resourceValues(forKeys: keys)
      guard info.isRegularFile == true, info.isSymbolicLink != true else { continue }
      guard let size = info.fileSize, size >= 0, UInt64(size) <= UInt64.max - total else {
        throw LabError("Cannot measure model size. Check local files.")
      }
      total += UInt64(size)
    }
    return total
  }

  private func charged(_ directory: URL) throws -> UInt64 {
    var totals: [String: UInt64] = [:]
    for (root, bytes) in reservations where root.deletingLastPathComponent().path == directory.path {
      totals[root.path] = bytes
    }
    for root in try fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil) where installed(root) {
      if totals[root.path] == nil { totals[root.path] = try payload(root) }
    }
    return try totals.values.reduce(0) { total, size in
      guard size <= UInt64.max - total else { throw LabError("Library is too large. Remove unused models.") }
      return total + size
    }
  }

  func budget(_ directory: URL) throws -> Budget {
    let file = directory.appendingPathComponent(".model-quota")
    var limit: UInt64?
    if fm.fileExists(atPath: file.path) {
      limit = try JSONDecoder().decode(UInt64.self, from: Data(contentsOf: file))
    }
    return Budget(charged: try charged(directory), limit: limit)
  }

  func setLimit(_ limit: UInt64?, in directory: URL) throws {
    let file = directory.appendingPathComponent(".model-quota")
    if let limit {
      guard try charged(directory) <= limit else {
        throw LabError("Library usage exceeds that quota. Remove models or choose a higher limit.")
      }
      try JSONEncoder().encode(limit).write(to: file, options: .atomic)
    } else if fm.fileExists(atPath: file.path) {
      try fm.removeItem(at: file)
    }
  }

  func reserving(_ root: URL, adding bytes: UInt64, _ operation: @Sendable () async throws -> Void) async throws {
    guard reservations[root] == nil else { throw LabError("Model installation already active. Wait and retry.") }
    let current = try budget(root.deletingLastPathComponent())
    if let limit = current.limit, current.charged > limit || bytes > limit - current.charged {
      throw LabError("Library quota exceeded. Remove unused models or raise the quota and retry.")
    }
    let base = installed(root) ? try payload(root) : 0
    guard bytes <= UInt64.max - base else { throw LabError("Choose a smaller model.") }
    reservations[root] = base + bytes
    defer { reservations.removeValue(forKey: root) }
    try await operation()
  }
}
