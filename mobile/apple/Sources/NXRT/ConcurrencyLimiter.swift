import CNXRT

/// A host-selected limit shared only by sessions explicitly given this object.
/// Updates can run on any thread. No native call is interrupted by a decrease.
public final class ConcurrencyLimiter: @unchecked Sendable {
  // The opaque handle is immutable and Rust synchronizes the shared counters.
  package let handle: OpaquePointer

  public struct Snapshot: Sendable, Equatable {
    public let limit: UInt32
    public let active: UInt32
  }

  public init(limit: UInt32) throws {
    var value: OpaquePointer?
    try check(nxrt_create_concurrency_limiter(limit, &value), "Creating host admission")
    guard let value else { throw NXRTError("Missing host admission handle.") }
    handle = value
  }

  /// Zero suspends new loads, state initialization and runs. Rejections do not queue.
  public func setLimit(_ limit: UInt32) throws {
    try check(nxrt_set_concurrency_limit(handle, limit), "Updating host admission")
  }

  /// Counts synchronous native calls, excluding queued work and idle sessions.
  public func snapshot() throws -> Snapshot {
    var limit: UInt32 = 0
    var active: UInt32 = 0
    try check(nxrt_concurrency_snapshot(handle, &limit, &active), "Reading host admission")
    return Snapshot(limit: limit, active: active)
  }

  deinit { nxrt_release_concurrency_limiter(handle) }
}
