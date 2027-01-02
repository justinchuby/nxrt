import Foundation

public struct ModelStoreError: LocalizedError, Sendable {
  public let message: String
  public var errorDescription: String? { message }
  init(_ message: String) { self.message = message }
}

/// One process owns the app-private library. Installation paths are unique and
/// never reused. Keep the marker outside the tree until recursive removal ends.
public actor ModelStore {
  public static let shared = ModelStore()
  private init() {}

  /// Fresh publication path in a trusted app-private directory. Never reuse an installation path.
  public static func destination(in directory: URL) -> URL {
    directory.resolvingSymlinksInPath().appendingPathComponent("ModelLab-" + UUID().uuidString, isDirectory: true)
  }

  private func key(_ root: URL) -> String {
    let directory = root.deletingLastPathComponent().resolvingSymlinksInPath()
    // Reservations exist before the installation does. Resolve aliases using
    // the parent volume without following a link at the installation itself.
    let volume = try? directory.resourceValues(forKeys: [.volumeSupportsCaseSensitiveNamesKey])
    let name = root.lastPathComponent
    return directory.appendingPathComponent(
      volume?.volumeSupportsCaseSensitiveNames == true ? name : name.uppercased()
    ).path
  }

  private var users: [String: Int] = [:]
  private var reservations: [String: UInt64] = [:]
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
    guard users[key(root)] == nil, reservations[key(root)] == nil, fm.fileExists(atPath: marker(root).path) else { return }
    if fm.fileExists(atPath: root.path) {
      guard installed(root) else { throw ModelStoreError("Cannot remove an invalid model directory. Check local storage.") }
      try fm.removeItem(at: root)
    }
    try fm.removeItem(at: marker(root))
  }

  public func remove(_ root: URL) throws {
    guard installed(root) else { throw ModelStoreError("Model already removed. Reopen the library.") }
    if !fm.fileExists(atPath: marker(root).path) {
      try Data().write(to: marker(root), options: .atomic)
    }
    try reclaim(root)
  }

  public func roots(in directory: URL) throws -> [URL] {
    let directory = directory.resolvingSymlinksInPath()
    let files = try fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
    for file in files where file.lastPathComponent.hasPrefix(retired) {
      let name = String(file.lastPathComponent.dropFirst(retired.count))
      if valid(name) { try reclaim(directory.appendingPathComponent(name, isDirectory: true)) }
    }
    // Directory enumeration can return /private/var for a /var destination.
    return files.filter { installed($0) && !fm.fileExists(atPath: marker($0).path) }
      .map { directory.appendingPathComponent($0.lastPathComponent, isDirectory: true) }
  }

  public func withLease<T: Sendable>(_ root: URL, _ operation: @isolated(any) @Sendable () async throws -> T) async throws -> T {
    guard installed(root), !fm.fileExists(atPath: marker(root).path) else {
      throw ModelStoreError("Model removed. Reopen the library or install it again.")
    }
    let id = key(root)
    users[id, default: 0] += 1
    defer {
      users[id, default: 0] -= 1
      if users[id] == 0 {
        users.removeValue(forKey: id)
        // A failed cleanup leaves the marker for the next scan. Preserve the operation's result.
        try? reclaim(root)
      }
    }
    try Task.checkCancellation()
    return try await operation()
  }
}

extension ModelStore {
  public struct Budget: Sendable {
    public let charged: UInt64
    public let limit: UInt64?
  }

  // One logical copy of each top-level payload. The assembly can be hard
  // links or verified copies. Filesystem headroom is checked independently.
  public func payload(_ root: URL) throws -> UInt64 {
    let keys: Set<URLResourceKey> = [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey]
    let files = try fm.contentsOfDirectory(at: root, includingPropertiesForKeys: Array(keys), options: .skipsHiddenFiles)
    var total: UInt64 = 0
    for file in files where !["title", "hub.json", "group.json", "pending.json", "download.json"].contains(file.lastPathComponent) {
      let info = try file.resourceValues(forKeys: keys)
      guard info.isRegularFile == true, info.isSymbolicLink != true else { continue }
      guard let size = info.fileSize, size >= 0, UInt64(size) <= UInt64.max - total else {
        throw ModelStoreError("Cannot measure model size. Check local files.")
      }
      total += UInt64(size)
    }
    return total
  }

  private func charged(_ directory: URL) throws -> UInt64 {
    var totals: [String: UInt64] = [:]
    let parent = directory.resolvingSymlinksInPath().path
    for (path, bytes) in reservations where (path as NSString).deletingLastPathComponent == parent {
      totals[path] = bytes
    }
    for root in try fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil) where installed(root) {
      if totals[key(root)] == nil { totals[key(root)] = try payload(root) }
    }
    return try totals.values.reduce(0) { total, size in
      guard size <= UInt64.max - total else { throw ModelStoreError("Library is too large. Remove unused models.") }
      return total + size
    }
  }

  public func budget(_ directory: URL) throws -> Budget {
    let directory = directory.resolvingSymlinksInPath()
    let file = directory.appendingPathComponent(".model-quota")
    var limit: UInt64?
    if fm.fileExists(atPath: file.path) {
      limit = try JSONDecoder().decode(UInt64.self, from: Data(contentsOf: file))
    }
    return Budget(charged: try charged(directory), limit: limit)
  }

  public func setLimit(_ limit: UInt64?, in directory: URL) throws {
    let directory = directory.resolvingSymlinksInPath()
    let file = directory.appendingPathComponent(".model-quota")
    if let limit {
      guard try charged(directory) <= limit else {
        throw ModelStoreError("Library usage exceeds that quota. Remove models or choose a higher limit.")
      }
      try JSONEncoder().encode(limit).write(to: file, options: .atomic)
    } else if fm.fileExists(atPath: file.path) {
      try fm.removeItem(at: file)
    }
  }

  private static func acceptsLocalName(_ name: String) -> Bool {
    !name.contains("/") && !name.contains("\\") && !name.utf8.contains(0) &&
      (ModelFileFormat(filename: name) != nil || name.lowercased().hasSuffix(".onnx.textproto"))
  }

  /// Resolve a single local payload under a store lease. Hub selections have their own manifest.
  public static func localFile(in root: URL) throws -> URL {
    let directory = try URL(fileURLWithPath: root.path).resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey])
    guard root.isFileURL, directory.isDirectory == true, directory.isSymbolicLink == false else {
      throw ModelStoreError("Expected a private model directory. Reopen the library.")
    }
    let keys: Set<URLResourceKey> = [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey]
    let files = try FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: Array(keys))
      .filter { $0.lastPathComponent != "title" }
    guard files.count == 1, let file = files.first, acceptsLocalName(file.lastPathComponent),
          case let flags = try file.resourceValues(forKeys: keys),
          flags.isRegularFile == true, flags.isSymbolicLink == false, (flags.fileSize ?? 0) > 0 else {
      throw ModelStoreError("Expected one complete local model. Reinstall the model or open its Hub selection.")
    }
    return file
  }

  /// Install one self-contained source. Supply a trusted leaf name, never a source display path.
  public func installLocal(_ source: any ModelSource, in directory: URL, as name: String,
                           policy: StagingPolicy, progress: @escaping TransferProgress = { _, _ in }) async throws -> URL {
    guard Self.acceptsLocalName(name) else {
      throw ModelStoreError("Choose a local model filename without directory components.")
    }
    try Task.checkCancellation()
    let fm = FileManager.default
    let stage = directory.appendingPathComponent(UUID().uuidString)
    try fm.createDirectory(at: stage, withIntermediateDirectories: true)
    defer { try? fm.removeItem(at: stage) }
    var staging = stage
    var flags = URLResourceValues()
    flags.isExcludedFromBackup = true
    try staging.setResourceValues(flags)
    let cap = min(policy.maxBytes, policy.availableBytes ?? .max)
    let file = try await source.stage(in: stage, policy: policy, progress: progress)
    let staged = try file.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey])
    guard file.isFileURL, staged.isRegularFile == true, staged.isSymbolicLink == false,
          let size = staged.fileSize, size > 0, UInt64(size) <= cap,
          file.deletingLastPathComponent().standardizedFileURL.path == stage.standardizedFileURL.path,
          try fm.contentsOfDirectory(atPath: stage.path) == [file.lastPathComponent] else {
      throw ModelStoreError("Expected one complete file in staging. Check the model source and size limit.")
    }
    let target = stage.appendingPathComponent(name)
    if file.lastPathComponent != name { try fm.moveItem(at: file, to: target) }
    try Data(source.filename.prefix(128).utf8).write(to: stage.appendingPathComponent("title"))
    try Task.checkCancellation()
    return try await publish(stage)
  }

  /// Publish a completed, private sibling staging directory. A rejected stage remains caller-owned.
  public func publish(_ stage: URL) async throws -> URL {
    let flags = try stage.resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey])
    let name = stage.resolvingSymlinksInPath().lastPathComponent
    guard stage.isFileURL, flags.isDirectory == true, flags.isSymbolicLink == false,
          !valid(name), !name.hasPrefix(retired) else {
      throw ModelStoreError("Choose a private staging directory outside the installed models.")
    }
    let root = Self.destination(in: stage.deletingLastPathComponent())
    let bytes = try payload(stage)
    guard bytes > 0 else { throw ModelStoreError("Stage at least one nonempty top-level model file.") }
    return try await reserving(root, adding: bytes) {
      try Task.checkCancellation()
      try FileManager.default.moveItem(at: stage, to: root)
      return root
    }
  }

  public func reserving<T: Sendable>(_ root: URL, adding bytes: UInt64, _ operation: @Sendable () async throws -> T) async throws -> T {
    guard valid(root.lastPathComponent), !fm.fileExists(atPath: marker(root).path),
          !fm.fileExists(atPath: root.path) || installed(root) else {
      throw ModelStoreError("Invalid or retired model path. Choose a new store destination.")
    }
    let id = key(root)
    guard reservations[id] == nil else { throw ModelStoreError("Model installation already active. Wait and retry.") }
    let current = try budget(root.deletingLastPathComponent())
    if let limit = current.limit, current.charged > limit || bytes > limit - current.charged {
      throw ModelStoreError("Library quota exceeded. Remove unused models or raise the quota and retry.")
    }
    let base = installed(root) ? try payload(root) : 0
    guard bytes <= UInt64.max - base else { throw ModelStoreError("Choose a smaller model.") }
    reservations[id] = base + bytes
    defer {
      reservations.removeValue(forKey: id)
      try? reclaim(root)
    }
    return try await operation()
  }
}
