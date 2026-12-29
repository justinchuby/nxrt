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

  func apply(_ options: OpaquePointer?) throws {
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
