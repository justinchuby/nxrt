import CryptoKit
import Foundation

/// Local history for a host-defined output check. Supply immutable identities, including
/// dependencies and concrete inputs. Skip caching if any applicable identity is unknown.
/// Records are private cache hints. Never trust imported records or skip admission.
public struct ValidationScope: Sendable {
  public enum Outcome: UInt8, Sendable { case agreed = 1, differed = 2 }

  private let key: Data
  private let device: String

  public init?(_ report: PreparationReport, artifact: String, adapter: String, workflow: String,
               workload: String, precision: String, runtimeBuild: String, hardware: String,
               osBuild: String, driver: String, providerOptions: String, budget: String, check: String) {
    let placement = report.placement
    guard !placement.mixed, placement.fallbackReason == nil, report.omittedRegions == 0,
          !report.regions.isEmpty else { return nil }
    let requested: String
    switch report.requestedPlacement {
    case .automatic: requested = "automatic"
    case .prefer(let target): requested = "prefer/" + target.rawValue
    case .require(let target): requested = "require/" + target.rawValue
    #if os(iOS)
    case .requireDriftMetal: requested = "require/ml_drift:metal"
    #endif
    }
    var fields = ["nxrt.local-comparison.v1", artifact, adapter, workflow, workload, precision,
                  report.runtimeVersion, runtimeBuild, hardware, osBuild, driver, providerOptions,
                  budget, check, requested, placement.device, String(placement.deviceIndex)]
    for region in report.regions {
      fields += [region.provider, region.device, String(region.deviceIndex), String(region.sourceNodes ?? -1)]
    }
    var digest = SHA256()
    for field in fields {
      guard !field.isEmpty, field.utf8.count <= 4096 else { return nil }
      var length = UInt32(field.utf8.count).bigEndian
      withUnsafeBytes(of: &length) { digest.update(bufferPointer: $0) }
      digest.update(data: Data(field.utf8))
    }
    key = Data(digest.finalize())
    device = placement.device
  }

  /// Call only for a completed validation using diagnostics from the same run.
  public func record(_ outcome: Outcome, diagnostics: SessionDiagnostics) -> Data? {
    guard diagnostics.successfulRuns > 0, diagnostics.device == device,
          !diagnostics.mixedPlacement, !diagnostics.fallback else { return nil }
    return encoded(outcome)
  }

  /// A missing, corrupt or mismatched record is a cache miss.
  public func previous(_ record: Data) -> Outcome? {
    guard record.count == 32 else { return nil }
    if record == encoded(.agreed) { return .agreed }
    if record == encoded(.differed) { return .differed }
    return nil
  }

  private func encoded(_ outcome: Outcome) -> Data {
    Data(SHA256.hash(data: key + Data([outcome.rawValue])))
  }
}
