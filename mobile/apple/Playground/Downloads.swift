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
  private enum Update: Sendable {
    case bytes(Int64)
    case installed(URL)
  }

  private typealias Updates = AsyncThrowingStream<Update, Error>
  private struct Install {
    let descriptor: Data
    let worker: Task<Void, Never>
    var subscribers: [UUID: Updates.Continuation] = [:]
    var completed: Int64 = 0
  }

  private var jobs: [String: Install] = [:]
  private let source: @Sendable (HubArtifact) -> any ModelSource
  private let prefix = "HubDownload-"
  private let record = "download.json"

  init(directory: URL, source: @escaping @Sendable (HubArtifact) -> any ModelSource = { HuggingFaceSource($0) }) {
    self.directory = directory
    self.source = source
  }

  struct Item: Identifiable, Sendable {
    let id: URL
    let selection: HubSelection?
    var files: [HubArtifact] { selection?.files ?? [] }
  }

  private func stage(_ pin: HubArtifact) -> URL {
    let digest = SHA256.hash(data: Data(pin.url.absoluteString.utf8))
    return directory.appendingPathComponent(prefix + digest.map { String(format: "%02x", $0) }.joined(), isDirectory: true)
  }

  private func read(_ root: URL) throws -> HubSelection {
    let url = root.appendingPathComponent(record)
    let size = try url.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey, .isSymbolicLinkKey])
    guard size.isRegularFile == true, size.isSymbolicLink != true, (size.fileSize ?? Int.max) <= 96 * 1024
    else { throw CocoaError(.fileReadCorruptFile) }
    let data = try JSONDecoder().decode([Data].self, from: Data(contentsOf: url))
    guard (1...2).contains(data.count) else { throw CocoaError(.fileReadCorruptFile) }
    let files = try data.map { try HubArtifact(descriptor: $0, maxBytes: Self.ceiling) }
    try Self.check(files, budget: Self.ceiling)
    guard stage(files[0]).lastPathComponent == root.lastPathComponent else { throw CocoaError(.fileReadCorruptFile) }
    return try HubSelection(files[0], companions: Array(files.dropFirst()), maxBytes: Self.ceiling)
  }

  func list() throws -> [Item] {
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

  func discard(_ item: Item) throws {
    guard jobs[item.id.lastPathComponent] == nil, try list().contains(where: { $0.id == item.id }) else {
      throw LabError("This download is busy or already removed.")
    }
    try FileManager.default.removeItem(at: item.id)
  }

  func install(_ pin: HubArtifact, companions: [HubArtifact], progress: Progress?, budget: UInt64 = Downloads.limit) async throws -> URL {
    let root = stage(pin)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    let files = [pin] + companions
    guard files.count <= 2 else { throw LabError("Choose a model and at most one companion.") }
    try Self.check(files, budget: budget)
    let selection = try HubSelection(pin, companions: companions, maxBytes: budget)
    let key = root.lastPathComponent
    if let job = jobs[key] {
      guard job.descriptor == selection.descriptor, !job.subscribers.isEmpty else {
        throw LabError("Another download plan is active or stopping. Wait for it to finish or resume the saved plan.")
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
      jobs[key] = Install(descriptor: selection.descriptor, worker: worker)
    }
    let id = UUID()
    let (stream, continuation) = Updates.makeStream(bufferingPolicy: .bufferingNewest(1))
    jobs[key]?.subscribers[id] = continuation
    progress?.completedUnitCount = jobs[key]?.completed ?? 0
    defer {
      if jobs[key]?.subscribers.removeValue(forKey: id) != nil,
         jobs[key]?.subscribers.isEmpty == true { jobs[key]?.worker.cancel() }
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

  private func finish(_ key: String, result: Result<URL, Error>) {
    guard let job = jobs.removeValue(forKey: key) else { return }
    for subscriber in job.subscribers.values {
      switch result {
      case .success(let url):
        subscriber.yield(.installed(url))
        subscriber.finish()
      case .failure(let error): subscriber.finish(throwing: error)
      }
    }
  }

  private func report(_ key: String, bytes: Int64) {
    jobs[key]?.completed = bytes
    guard let job = jobs[key] else { return }
    for subscriber in job.subscribers.values { subscriber.yield(.bytes(bytes)) }
  }

  private func prepare(_ selection: HubSelection, at stage: URL) throws {
    let fm = FileManager.default
    let files = selection.files
    var root = stage
    if fm.fileExists(atPath: root.path) {
      let flags = try root.resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey])
      guard flags.isDirectory == true, flags.isSymbolicLink != true,
            let saved = try? read(root), saved.files.map(\.descriptor) == files.map(\.descriptor) else {
        throw LabError("Different or unreadable download plan. Resume or discard the saved download first.")
      }
    } else {
      try fm.createDirectory(at: root, withIntermediateDirectories: true)
      var flags = URLResourceValues()
      flags.isExcludedFromBackup = true
      try root.setResourceValues(flags)
      try JSONEncoder().encode(files.map(\.descriptor)).write(to: root.appendingPathComponent(record), options: .atomic)
    }
  }

  private func transfer(_ selection: HubSelection, into stage: URL, destination: URL, writer: AsyncStream<Int64>.Continuation) async throws {
    let fm = FileManager.default
    var root = stage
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
        _ = try await source.stage(in: root, policy: policy) { received, _ in
          writer.yield(base + Int64(received))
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
    try selection.descriptor.write(to: root.appendingPathComponent("hub.json"), options: .atomic)
    try Task.checkCancellation()
    try fm.moveItem(at: root, to: destination)
    try? fm.removeItem(at: destination.appendingPathComponent(record))
  }
}
