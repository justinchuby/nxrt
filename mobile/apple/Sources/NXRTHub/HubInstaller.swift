import CryptoKit
import Foundation
import NXRTModelSource

@globalActor private actor HubTransfers {
  static let shared = HubTransfers()
}

/// One durable staging directory per immutable Hub URL. Only the final rename
/// exposes it to the offline library. All windows share the writer guard.
public struct HubInstaller: Sendable {
  public static let limit: UInt64 = 64 * 1024 * 1024
  public static let ceiling: UInt64 = 4096 * 1024 * 1024
  public static let graphCeiling: UInt64 = 2048 * 1024 * 1024

  public static func check(_ files: [HubArtifact], budget: UInt64) throws {
    var remaining = min(budget, ceiling)
    for file in files {
      guard file.bytes <= remaining else {
        throw HubError("Download exceeds the model limit. Raise it or choose a smaller model.")
      }
      remaining -= file.bytes
    }
    if let graph = files.first, graph.url.pathExtension.lowercased() == "onnx", graph.bytes > graphCeiling {
      throw HubError("Binary ONNX graphs must fit in 2 GiB. Use external weights or a package.")
    }
  }

  private let directory: URL
  private enum Update: Sendable {
    case bytes(Int64)
    case installed(URL)
  }

  private typealias Updates = AsyncThrowingStream<Update, Error>
  private struct Install {
    let identities: [HubArtifact.Identity]
    let worker: Task<Void, Never>
    var subscribers: [UUID: Updates.Continuation] = [:]
    var completed: Int64 = 0
  }

  @HubTransfers private static var jobs: [String: Install] = [:]
  private let source: @Sendable (HubArtifact) -> any ModelSource
  private let prefix = "HubDownload-"
  private let record = "download.json"

  public init(directory: URL, source: @escaping @Sendable (HubArtifact) -> any ModelSource = { $0 }) {
    self.directory = directory.standardizedFileURL.resolvingSymlinksInPath()
    self.source = source
  }

  public struct Item: Identifiable, Sendable {
    public let id: URL
    public let selection: HubSelection?
    public var files: [HubArtifact] { selection?.files ?? [] }
  }

  private func stage(_ pin: HubArtifact) -> URL {
    let digest = SHA256.hash(data: Data(pin.url.absoluteString.utf8))
    return directory.appendingPathComponent(prefix + digest.map { String(format: "%02x", $0) }.joined(), isDirectory: true)
  }

  private func read(_ root: URL) throws -> HubSelection {
    let url = root.appendingPathComponent(record)
    let selection = try HubSelection.read(url, maxBytes: Self.ceiling)
    guard stage(selection.files[0]).lastPathComponent == root.lastPathComponent else { throw CocoaError(.fileReadCorruptFile) }
    return selection
  }

  /// Unfinished transfers, including invalid journals that can only be discarded.
  public func list() async throws -> [Item] { try await pending() }

  @HubTransfers private func pending() throws -> [Item] {
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    let roots = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
    return roots.compactMap { url -> Item? in
      let name = url.lastPathComponent
      guard name.hasPrefix(prefix), name.count == prefix.count + 64,
            name.dropFirst(prefix.count).allSatisfy(\.isHexDigit),
            let flags = try? url.resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey]),
            flags.isDirectory == true, flags.isSymbolicLink != true else { return nil }
      return Item(id: url, selection: try? read(url))
    }.sorted { $0.id.path < $1.id.path }
  }

  public func discard(_ item: Item) async throws { try await remove(item) }

  @HubTransfers private func remove(_ item: Item) throws {
    // The stage is keyed by entrypoint. A later plan can use different companions.
    guard Self.jobs[item.id.path] == nil,
          let current = try pending().first(where: { $0.id == item.id }),
          current.selection?.identities == item.selection?.identities else {
      throw HubError("This download is active, changed or removed. Refresh the list and try again.")
    }
    try FileManager.default.removeItem(at: current.id)
  }

  /// Return a committed installation root. Cancelling the last caller pauses the transfer.
  public func install(_ pin: HubArtifact, companions: [HubArtifact] = [], progress: Progress? = nil,
                      budget: UInt64 = HubInstaller.limit) async throws -> URL {
    let plan = try HubSelection(pin, companions: companions, maxBytes: budget)
    return try await install(plan, progress: progress, budget: budget)
  }

  /// Recheck the current budget when resuming a saved plan.
  public func install(_ selection: HubSelection, progress: Progress? = nil, budget: UInt64 = HubInstaller.limit) async throws -> URL {
    try Self.check(selection.files, budget: budget)
    return try await enqueue(selection, progress: progress)
  }

  @HubTransfers private func enqueue(_ selection: HubSelection, progress: Progress?) async throws -> URL {
    let pin = selection.files[0]
    let root = stage(pin)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    let key = root.path
    if let job = Self.jobs[key] {
      guard job.identities == selection.identities, !job.subscribers.isEmpty else {
        throw HubError("Another download plan is active or stopping. Wait for it to finish or resume the saved plan.")
      }
    } else {
      try prepare(selection, at: root)
      try Task.checkCancellation()
      let worker = Task {
        do {
          let destination = ModelStore.destination(in: directory)
          let (events, writer) = AsyncStream<Int64>.makeStream(bufferingPolicy: .bufferingNewest(1))
          let relay = Task {
            for await bytes in events {
              if Task.isCancelled { break }
              report(key, bytes: bytes)
            }
          }
          defer { writer.finish(); relay.cancel() }
          try await ModelStore.shared.reserving(destination, adding: selection.bytes) {
            try await self.transfer(selection, into: root, destination: destination, writer: writer)
          }
          finish(key, result: .success(destination))
        } catch {
          finish(key, result: .failure(error))
        }
      }
      Self.jobs[key] = Install(identities: selection.identities, worker: worker)
    }
    let id = UUID()
    let (stream, continuation) = Updates.makeStream(bufferingPolicy: .bufferingNewest(1))
    Self.jobs[key]?.subscribers[id] = continuation
    progress?.completedUnitCount = Self.jobs[key]?.completed ?? 0
    defer {
      if Self.jobs[key]?.subscribers.removeValue(forKey: id) != nil,
         Self.jobs[key]?.subscribers.isEmpty == true { Self.jobs[key]?.worker.cancel() }
    }
    for try await update in stream {
      try Task.checkCancellation()
      switch update {
      case .bytes(let bytes): progress?.completedUnitCount = bytes
      case .installed(let url):
        progress?.completedUnitCount = Int64(selection.bytes)
        return url
      }
    }
    throw CancellationError()
  }

  @HubTransfers private func finish(_ key: String, result: Result<URL, Error>) {
    guard let job = Self.jobs.removeValue(forKey: key) else { return }
    for subscriber in job.subscribers.values {
      switch result {
      case .success(let url):
        subscriber.yield(.installed(url))
        subscriber.finish()
      case .failure(let error): subscriber.finish(throwing: error)
      }
    }
  }

  @HubTransfers private func report(_ key: String, bytes: Int64) {
    Self.jobs[key]?.completed = bytes
    guard let job = Self.jobs[key] else { return }
    for subscriber in job.subscribers.values { subscriber.yield(.bytes(bytes)) }
  }

  private func prepare(_ selection: HubSelection, at stage: URL) throws {
    let fm = FileManager.default
    var root = stage
    if fm.fileExists(atPath: root.path) {
      let flags = try root.resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey])
      guard flags.isDirectory == true, flags.isSymbolicLink != true,
            let saved = try? read(root), saved.identities == selection.identities else {
        throw HubError("Different or unreadable download plan. Resume or discard the saved download first.")
      }
    } else {
      try fm.createDirectory(at: root, withIntermediateDirectories: true)
      var flags = URLResourceValues()
      flags.isExcludedFromBackup = true
      try root.setResourceValues(flags)
      try selection.descriptor.write(to: root.appendingPathComponent(record), options: .atomic)
    }
  }

  private func transfer(_ selection: HubSelection, into stage: URL, destination: URL, writer: AsyncStream<Int64>.Continuation) async throws {
    let fm = FileManager.default
    var root = stage
    let payloads = Set(selection.files.map { $0.file(in: root).lastPathComponent })
    var completed: Int64 = 0
    for file in selection.files {
      try Task.checkCancellation()
      if (try? file.open(in: root)) == nil {
        // A companion may have consumed space since the previous query.
        root.removeCachedResourceValue(forKey: .volumeAvailableCapacityKey)
        let free = try? root.resourceValues(forKeys: [.volumeAvailableCapacityKey]).volumeAvailableCapacity
        let base = completed
        let source = source(file)
        let policy = StagingPolicy(maxBytes: file.bytes, availableBytes: free.flatMap { UInt64(exactly: $0) })
        let staged = try await source.stage(in: root, policy: policy) { received, _ in
          writer.yield(base + Int64(min(received, file.bytes)))
        }
        let flags = try staged.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey])
        guard staged.isFileURL, flags.isRegularFile == true, flags.isSymbolicLink == false,
              staged.deletingLastPathComponent().resolvingSymlinksInPath().path == root.resolvingSymlinksInPath().path else {
          throw HubError("The source must return a regular file inside the staging directory.")
        }
        let name = staged.lastPathComponent
        if name != file.file(in: root).lastPathComponent {
          guard !payloads.contains(name), name != record, name != "hub.json" else {
            throw HubError("The source returned a reserved path. Stage a distinct file for each pin.")
          }
          defer { try? fm.removeItem(at: staged) }
          try Task.checkCancellation()
          _ = try file.install(transfer: staged, in: root)
        }
      }
      completed += Int64(file.bytes)
      writer.yield(completed)
    }
    try Task.checkCancellation()
    // A later source can change an earlier payload in the shared stage.
    // Validate the complete snapshot before publishing any of it.
    _ = try selection.open(in: root)
    try Task.checkCancellation()
    // An official cache hit can satisfy a previously interrupted transfer.
    // Never publish leftover partials with the verified installation.
    let partials = root.appendingPathComponent(".transfers")
    if fm.fileExists(atPath: partials.path) { try fm.removeItem(at: partials) }
    let names = try fm.contentsOfDirectory(atPath: root.path)
    guard Set(names).isSubset(of: payloads.union([record, "hub.json"])) else {
      throw HubError("Unexpected staging files. Discard the download and retry.")
    }
    try selection.descriptor.write(to: root.appendingPathComponent("hub.json"), options: .atomic)
    try Task.checkCancellation()
    try fm.moveItem(at: root, to: destination)
    try? fm.removeItem(at: destination.appendingPathComponent(record))
  }
}
