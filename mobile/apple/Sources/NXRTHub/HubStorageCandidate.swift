import Foundation
import NXRTModelSource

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

  /// Pass files from one snapshot. A nil library means unknown quota. A
  /// measured library with no limit means unlimited. Ties retain listing order.
  public static func rank(_ files: [HubFile], modelLimit: UInt64, availableBytes: UInt64?,
                          library: ModelStore.Budget?, formatLimit: (HubFile) -> UInt64 = { _ in .max }) -> [Self] {
    func shortfall(_ size: UInt64, _ limit: UInt64) -> UInt64 { size - min(size, limit) }
    return files.map { file in
      let size = file.bytes
      let restriction: Restriction? = size == 0 ? .empty : file.sha256 == nil ? .missingDigest :
        size > formatLimit(file) ? .formatLimit : nil
      let peak = size <= UInt64.max / 2 ? size * 2 : nil
      let disk = peak.flatMap { required in availableBytes.map { shortfall(required, $0) } }
      let quota = library.map { budget in
        budget.limit.map { shortfall(size, shortfall($0, budget.charged)) } ?? 0
      }
      let model = shortfall(size, modelLimit)
      let status: Status
      if restriction != nil { status = .unavailable }
      else if model > 0 || (disk ?? 0) > 0 || (quota ?? 0) > 0 { status = .overBudget }
      else if disk == nil || quota == nil { status = .unknown }
      else { status = .estimatedFit }
      return Self(file: file, status: status, restriction: restriction, peakPayloadBytes: peak,
                  diskShortfall: disk, quotaShortfall: quota, modelShortfall: model)
    }.sorted { ($0.status.rawValue, $0.file.bytes) < ($1.status.rawValue, $1.file.bytes) }
  }
}
