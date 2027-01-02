import Foundation
import NXRTModelSource

public extension ModelFileFormat {
  /// Metadata resolution only. Installation rechecks the current budget.
  var resolutionLimit: UInt64 {
    switch self {
    case .onnx: HubInstaller.graphCeiling
    case .package: UInt64(Int64.max / 2)
    }
  }
}

public extension HubSnapshot {
  /// Resolve only a recognized model entrypoint. Use select for companion files.
  func selectModel(filename: String) throws -> HubArtifact {
    guard let format = ModelFileFormat(filename: filename) else {
      throw HubError("Select a .nxrtpackage or binary .onnx file.")
    }
    return try select(filename: filename, maxBytes: format.resolutionLimit)
  }
}

/// Listing-only estimate for a fresh single-file download plus its verified copy.
/// Excludes external assets, existing partials, cache hits and execution memory.
public struct HubStorageCandidate: Sendable {
  public enum Status: Int, Sendable {
    case estimatedFit, unknown, overBudget, unavailable
  }
  public enum Restriction: Sendable {
    case empty, missingDigest, formatLimit
  }

  public let file: HubFile
  public let status: Status
  public let restriction: Restriction?
  public let peakPayloadBytes: UInt64?
  public let diskShortfall: UInt64?
  public let quotaShortfall: UInt64?
  public let modelShortfall: UInt64

  /// Rank recognized entrypoints without downloading or inspecting their contents.
  public static func rankModels(_ files: [HubFile], modelLimit: UInt64, availableBytes: UInt64?,
                                library: ModelStore.Budget?) -> [Self] {
    rank(files.filter { ModelFileFormat(filename: $0.name) != nil }, modelLimit: modelLimit,
         availableBytes: availableBytes, library: library) {
      ModelFileFormat(filename: $0.name)?.resolutionLimit ?? 0
    }
  }

  /// Pass files from one snapshot. A nil library means unknown quota. A
  /// measured library with no limit means unlimited. Ties retain listing order.
  public static func rank(_ files: [HubFile], modelLimit: UInt64, availableBytes: UInt64?,
                          library: ModelStore.Budget?, formatLimit: (HubFile) -> UInt64 = { _ in .max }) -> [Self] {
    return files.map { file in
      let size = file.bytes
      let estimate = HubStorageEstimate(sizes: [size], modelLimit: modelLimit,
                                        availableBytes: availableBytes, library: library)
      let restriction: Restriction? = size == 0 ? .empty : file.sha256 == nil ? .missingDigest :
        size > formatLimit(file) ? .formatLimit : nil
      return Self(file: file, status: restriction == nil ? estimate.status : .unavailable,
                  restriction: restriction, peakPayloadBytes: estimate.peakPayloadBytes,
                  diskShortfall: estimate.diskShortfall, quotaShortfall: estimate.quotaShortfall,
                  modelShortfall: estimate.modelShortfall)
    }.sorted { ($0.status.rawValue, $0.file.bytes) < ($1.status.rawValue, $1.file.bytes) }
  }
}

/// Conservative fresh-install payload for the SDK's sequential transfer order.
/// Size limits cover the full selection even if a previous attempt can resume.
public struct HubStorageEstimate: Sendable {
  public let bytes: UInt64
  public let peakPayloadBytes, diskShortfall, quotaShortfall: UInt64?
  public let modelShortfall: UInt64
  public let status: HubStorageCandidate.Status

  public init(_ pin: HubArtifact, modelLimit: UInt64, availableBytes: UInt64?, library: ModelStore.Budget?) {
    self.init(sizes: [pin.bytes], modelLimit: modelLimit, availableBytes: availableBytes, library: library)
  }

  public init(_ selection: HubSelection, modelLimit: UInt64, availableBytes: UInt64?, library: ModelStore.Budget?) {
    self.init(sizes: selection.files.map(\.bytes), modelLimit: modelLimit, availableBytes: availableBytes, library: library)
  }

  // HubSelection has already checked the sum. One extra transfer can still overflow.
  fileprivate init(sizes: [UInt64], modelLimit: UInt64, availableBytes: UInt64?, library: ModelStore.Budget?) {
    func shortfall(_ size: UInt64, _ limit: UInt64) -> UInt64 { size - min(size, limit) }
    var retained: UInt64 = 0
    var peak: UInt64? = 0
    for size in sizes {
      retained += size
      if let prior = peak {
        peak = size <= UInt64.max - retained ? max(prior, retained + size) : nil
      }
    }
    bytes = retained
    peakPayloadBytes = peak
    diskShortfall = peak.flatMap { required in availableBytes.map { shortfall(required, $0) } }
    quotaShortfall = library.map { budget in
      budget.limit.map { shortfall(retained, shortfall($0, budget.charged)) } ?? 0
    }
    modelShortfall = shortfall(retained, modelLimit)
    if modelShortfall > 0 || (diskShortfall ?? 0) > 0 || (quotaShortfall ?? 0) > 0 { status = .overBudget }
    else if diskShortfall == nil || quotaShortfall == nil { status = .unknown }
    else { status = .estimatedFit }
  }

  public var explanation: String {
    var parts = ["\(bytes) bytes total"]
    if let peakPayloadBytes { parts.append("Fresh install peak · \(peakPayloadBytes) B") }
    else { parts.append("Fresh install peak unknown") }
    if modelShortfall > 0 { parts.append("Over model limit by \(modelShortfall) B") }
    if let quotaShortfall {
      if quotaShortfall > 0 { parts.append("Needs \(quotaShortfall) B more quota") }
    } else { parts.append("Quota unknown") }
    if let diskShortfall {
      if diskShortfall > 0 { parts.append("Free \(diskShortfall) B more for a fresh install") }
    } else if peakPayloadBytes != nil { parts.append("Free space unknown") }
    if status == .estimatedFit { parts.append("Estimated storage fit") }
    return parts.joined(separator: " · ")
  }
}
