import CNXRT

/// Request targets, not a list of installed providers.
public enum ExecutionDevice: String, Sendable {
  case cpu, coreML = "coreml", mlx, webGPU = "webgpu", qnn
}

public enum PlacementPolicy: Sendable, Equatable {
  #if os(iOS)
  /// Requires the app to embed both Drift Metal frameworks. No CPU fallback.
  case requireDriftMetal
  #endif
  case automatic
  case prefer(ExecutionDevice)
  case require(ExecutionDevice)

  package func apply(_ options: OpaquePointer?) throws {
    switch self {
    #if os(iOS)
    case .requireDriftMetal:
      try check(nxrt_set_session_device(options, "ml_drift:metal", 0), "Requiring Drift Metal")
    #endif
    case .automatic: break
    case .prefer(let device):
      try check(nxrt_set_session_device(options, device.rawValue, 1), "Preferring device")
    case .require(let device):
      try check(nxrt_set_session_device(options, device.rawValue, 0), "Requiring device")
    }
  }
}

/// Prepared graph placement. Region and transfer counts need a partition plan.
public struct SessionPlacement: Sendable {
  public let device: String
  public let deviceIndex: UInt32
  public let mixed: Bool
  public let regions, transfers: Int64?
  /// For local display only. Provider errors may include private paths.
  public let fallbackReason: String?

  init(_ value: NxrtSessionPlacement) {
    device = String(decoding: UnsafeBufferPointer(start: value.device, count: value.device_len), as: UTF8.self)
    deviceIndex = value.device_index
    mixed = value.mixed != 0
    regions = value.regions < 0 ? nil : value.regions
    transfers = value.transfers < 0 ? nil : value.transfers
    fallbackReason = value.fallback_reason_len == 0 ? nil : String(
      decoding: UnsafeBufferPointer(start: value.fallback_reason, count: value.fallback_reason_len), as: UTF8.self)
  }
}

/// Prepared provider assignment. The planning device does not prove kernel execution.
public struct ExecutionRegion: Sendable {
  public let provider, device: String
  public let deviceIndex: UInt32
  /// Unavailable when the executor has no source cover.
  public let sourceNodes: Int64?

  init(_ value: NxrtExecutionRegion) {
    provider = String(decoding: UnsafeBufferPointer(start: value.provider, count: value.provider_len), as: UTF8.self)
    device = String(decoding: UnsafeBufferPointer(start: value.device, count: value.device_len), as: UTF8.self)
    deviceIndex = value.device_index
    sourceNodes = value.source_nodes < 0 ? nil : value.source_nodes
  }
}

/// Immutable evidence from one prepared session. No feeds are bound and no
/// inference is requested. Provider diagnostics can contain local paths.
public struct PreparationReport: Sendable {
  public let runtimeVersion: String
  public let requestedPlacement: PlacementPolicy
  public let signature: ModelSignature
  public let placement: SessionPlacement
  /// Bounded preview in partition order. Use executionRegion for the full list.
  public let regions: [ExecutionRegion]
  /// Nil when diagnostics were disabled at load. Captured without running the model.
  public let loadNanoseconds: Int64?
  public var omittedRegions: Int64 { (placement.regions ?? 1) - Int64(regions.count) }

  /// Unknown rank, type or at least one unbound dimension. Scalars are concrete.
  public var unresolvedInputs: [ModelPort] {
    signature.inputs.filter { port in
      guard port.dataType != 0, let shape = port.shape else { return true }
      return shape.contains { $0 < 0 }
    }
  }

  public var routeSummary: String {
    var text = placement.mixed ? "Mixed devices" : "Device · \(placement.device):\(placement.deviceIndex)"
    for region in regions {
      text += "\nProvider · \(region.provider) · \(region.device):\(region.deviceIndex)"
      if let nodes = region.sourceNodes { text += " · \(nodes) source nodes" }
    }
    if omittedRegions > 0 { text += "\n\(omittedRegions) more regions" }
    if let count = placement.transfers { text += "\nPlanned transfers · \(count)" }
    if let reason = placement.fallbackReason { text += "\nCPU fallback · \(reason)" }
    return text
  }

  public var summary: String {
    let status = placement.fallbackReason == nil ? "Placement prepared" : "Partial · CPU fallback"
    let next = unresolvedInputs.isEmpty ? "Run with representative inputs." :
      "Resolve input types or shapes (\(unresolvedInputs.count)) before running."
    let load = loadNanoseconds.map { "\nNative load · \($0) ns" } ?? ""
    return "\(status) · NXRT \(runtimeVersion)\n\(routeSummary)\(load)\nExecution and peak memory unverified. \(next)"
  }
}

extension Session {
  /// Read the plan without allocating inputs. Include load time only when enabled at load.
  public func preparationReport() async throws -> PreparationReport {
    let plan = try await placement()
    var preview: [ExecutionRegion] = []
    for index in 0..<min(plan.regions ?? 1, 8) {
      preview.append(try await executionRegion(at: Int(index)))
    }
    return try await PreparationReport(runtimeVersion: Self.runtimeVersion, requestedPlacement: requestedPlacement,
                                       signature: signature(), placement: plan, regions: preview,
                                       loadNanoseconds: diagnosticsEnabled ? diagnostics().loadNanoseconds : nil)
  }
}
