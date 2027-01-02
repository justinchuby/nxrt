import CNXRT
import Foundation

public struct NXRTError: LocalizedError, Sendable {
  /// Native status code, or nil for a Swift-side validation failure.
  public let code: UInt32?
  public let message: String
  public var errorDescription: String? { message }

  package init(_ message: String, code: UInt32? = nil) {
    self.message = message
    self.code = code
  }
}

package func check(_ status: OpaquePointer?, _ operation: String) throws {
  guard let status else { return }
  defer { nxrt_release_status(status) }
  let message = String(cString: nxrt_get_error_message(status))
  throw NXRTError("\(operation) failed: \(message)", code: nxrt_get_error_code(status).rawValue)
}

/// Prepared session port. A nil shape means unknown rank or a non-tensor.
/// An empty shape denotes a scalar. Equal negative dimensions identify one
/// symbol within this session. Substitute concrete extents before inference.
public struct ModelPort: Sendable, Equatable {
  /// Source declarations only. Nil for a prepared session port.
  public let hasInitializer: Bool?
  public let name: String
  public let dataType: Int32  // ONNX tensor type, 0 if unavailable.
  public let shape: [Int64]?

  /// Describe a logical tensor for payload estimation. Negative extents are symbol IDs.
  public init(hasInitializer: Bool? = nil, name: String, dataType: Int32, shape: [Int64]?) {
    self.hasInitializer = hasInitializer
    self.name = name
    self.dataType = dataType
    self.shape = shape
  }
}

public struct ModelSignature: Sendable {
  public let inputs: [ModelPort]
  public let outputs: [ModelPort]

  public init(inputs: [ModelPort], outputs: [ModelPort]) {
    self.inputs = inputs
    self.outputs = outputs
  }
}

private func ports(_ session: OpaquePointer, output: Int32) throws -> [ModelPort] {
  var count = 0
  try check(nxrt_session_port_count(session, output, &count), "Reading port count")
  return try (0..<count).map { index in
    var port = NxrtPort()
    try check(nxrt_session_port(session, output, index, &port, nil, 0), "Reading port")
    let name = String(decoding: UnsafeBufferPointer(start: port.name, count: port.name_len), as: UTF8.self)
    var shape: [Int64]?
    if port.rank >= 0 {
      var dims = [Int64](repeating: 0, count: Int(port.rank))
      try dims.withUnsafeMutableBufferPointer { buffer in
        try check(nxrt_session_port(session, output, index, &port, buffer.baseAddress, buffer.count),
                  "Reading dimensions for \(name)")
      }
      shape = dims
    }
    return ModelPort(hasInitializer: nil, name: name, dataType: port.data_type, shape: shape)
  }
}

/// Local, bounded aggregate. No graph identifiers or user data.
public struct SessionDiagnostics: Sendable, Codable {
  public let device: String
  public let mixedPlacement, fallback: Bool
  public let loadNanoseconds, successfulRuns, totalRunNanoseconds: Int64
  public let lastRunNanoseconds: Int64?
  public let cacheHits, cacheMisses, prebindHits: Int64
  /// Complete activation plan only. Process memory is not measured.
  public let plannedActivationBytes: Int64?

  fileprivate init(_ value: NxrtSessionDiagnostics) {
    device = String(decoding: UnsafeBufferPointer(start: value.device, count: value.device_len), as: UTF8.self)
    mixedPlacement = value.mixed != 0
    fallback = value.fallback != 0
    loadNanoseconds = value.load_ns
    successfulRuns = value.runs
    totalRunNanoseconds = value.total_run_ns
    lastRunNanoseconds = value.last_run_ns < 0 ? nil : value.last_run_ns
    cacheHits = value.cache_hits
    cacheMisses = value.cache_misses
    prebindHits = value.prebind_hits
    plannedActivationBytes = value.planned_activation_bytes < 0 ? nil : value.planned_activation_bytes
  }
}

/// A native session for a local ONNX file. Each session owns one native thread.
public final class Session: Sendable {
  public static var runtimeVersion: String { String(cString: nxrt_get_version_string()) }
  private let worker = Worker()

  public let requestedPlacement: PlacementPolicy

  let diagnosticsEnabled: Bool

  private init(placement: PlacementPolicy, diagnostics: Bool) {
    requestedPlacement = placement
    diagnosticsEnabled = diagnostics
  }

  /// maxLoadBytes tightens loader limits on source, expanded protobuf and inline tensors.
  /// It does not limit external mappings or execution memory.
  public static func load(_ model: URL, diagnostics: Bool = false, maxLoadBytes: Int? = nil,
                          placement: PlacementPolicy = .automatic, admission: ConcurrencyLimiter? = nil) async throws -> Session {
    if let maxLoadBytes, maxLoadBytes <= 0 {
      throw NXRTError("Use a positive byte limit or omit maxLoadBytes for loader defaults.")
    }
    try Task.checkCancellation()
    let path = model.path(percentEncoded: false)
    guard model.isFileURL, !path.isEmpty, !path.utf8.contains(0) else {
      throw NXRTError(
        "Expected a local ONNX file URL without NUL bytes. Download the file before loading it.")
    }
    let session = Session(placement: placement, diagnostics: diagnostics)
    try await session.worker.start(release: { nxrt_release_session($0) }) {
      var handle: OpaquePointer?
      if diagnostics || maxLoadBytes != nil || placement != .automatic || admission != nil {
        var options: OpaquePointer?
        try check(nxrt_create_session_options(&options), "Creating session options")
        defer { nxrt_release_session_options(options) }
        if let admission {
          try check(nxrt_set_session_concurrency_limiter(options, admission.handle), "Binding host admission")
        }
        try placement.apply(options)
        if diagnostics { try check(nxrt_enable_session_diagnostics(options), "Enabling diagnostics") }
        if let maxLoadBytes {
          try check(nxrt_limit_model_load_bytes(options, maxLoadBytes), "Setting load limit")
        }
        try check(nxrt_create_session_with_options(path, options, &handle), "Loading \(path)")
      } else {
        try check(nxrt_create_session(path, &handle), "Loading \(path)")
      }
      guard let handle else { throw NXRTError("Loading \(path) returned no session.") }
      return handle
    }
    return session
  }

  /// Pass exact ONNX names. Inputs and results are independent Swift values.
  /// Cancellation is observed at call boundaries. An in-flight native call runs to completion.
  public func run(_ inputs: [String: Tensor], outputs: [String]) async throws -> [String: Tensor] {
    try await worker.perform { try invoke($0, inputs, outputs) }
  }

  /// Copied graph facts. A successful query does not prove execution for a given input.
  public func signature() async throws -> ModelSignature {
    try await worker.perform {
      try ModelSignature(inputs: ports($0, output: 0), outputs: ports($0, output: 1))
    }
  }

  /// Actual prepared graph placement, available without timing.
  public func placement() async throws -> SessionPlacement {
    try await worker.perform { session in
      var value = NxrtSessionPlacement()
      try check(nxrt_session_placement(session, &value), "Reading session placement")
      return SessionPlacement(value)
    }
  }

  /// Read in plan order. Use index zero when placement().regions is nil.
  public func executionRegion(at index: Int) async throws -> ExecutionRegion {
    guard index >= 0 else { throw NXRTError("Use a nonnegative region index.") }
    return try await worker.perform { session in
      var value = NxrtExecutionRegion()
      try check(nxrt_session_region(session, index, &value), "Reading execution region")
      return ExecutionRegion(value)
    }
  }

  /// Opt into activation estimates for subsequent eligible runs of this session.
  /// Requires diagnostics at load. Use a separate session for timing.
  /// Returns false for a partitioned session without a whole-graph estimate.
  public func enableActivationMemoryPlan() async throws -> Bool {
    try await worker.perform { session in
      let status = nxrt_enable_activation_memory_plan(session)
      if let status, nxrt_get_error_code(status) == NXRT_NOT_IMPLEMENTED {
        nxrt_release_status(status)
        return false
      }
      try check(status, "Enabling activation planning")
      return true
    }
  }

  /// Requires diagnostics at load. Read before closing. The copy survives close.
  public func diagnostics() async throws -> SessionDiagnostics {
    try await worker.perform { session in
      var value = NxrtSessionDiagnostics()
      try check(nxrt_session_diagnostics(session, &value), "Reading session diagnostics")
      return SessionDiagnostics(value)
    }
  }

  /// Stop accepting work, drain accepted calls and await native teardown. Safe to repeat.
  public func close() async {
    await withCheckedContinuation { worker.stop($0) }
  }

  deinit { worker.stop(nil) }
}

// A Swift actor alone can change threads across invocations. Keep raw handles entirely
// on the owner thread. Only this condition-protected mailbox crosses thread boundaries.
package final class Worker: @unchecked Sendable {
  package init() {}
  package typealias Job = @Sendable (OpaquePointer) -> Void
  private let condition = NSCondition()
  private var pending: Job?
  private var stopping = false
  private var stopped = false
  private var waiters: [CheckedContinuation<Void, Never>] = []

  package func start(release: @escaping @Sendable (OpaquePointer) -> Void,
             create: @escaping @Sendable () throws -> OpaquePointer) async throws {
    try await withCheckedThrowingContinuation { (ready: CheckedContinuation<Void, Error>) in
      let thread = Thread { [self] in
        defer { finished() }
        do {
          let handle = try create()
          defer { release(handle) }
          ready.resume()
          while let job = next() { autoreleasepool { job(handle) } }
        } catch {
          ready.resume(throwing: error)
        }
      }
      thread.name = "NXRT Session"
      thread.stackSize = 4 * 1024 * 1024
      thread.start()
    }
    // A cancelled load cannot hand the owner to the caller. Drain before
    // unwinding so the caller can release its model files immediately.
    if Task.isCancelled {
      await withCheckedContinuation { stop($0) }
      throw CancellationError()
    }
  }

  package func perform<T: Sendable>(_ operation: @escaping @Sendable (OpaquePointer) throws -> T) async throws -> T {
    try Task.checkCancellation()
    let result = try await withCheckedThrowingContinuation {
      (reply: CheckedContinuation<T, Error>) in
      do {
        try submit { session in
          reply.resume(with: Result { try operation(session) })
        }
      } catch {
        reply.resume(throwing: error)
      }
    }
    try Task.checkCancellation()
    return result
  }

  package func submit(_ job: @escaping Job) throws {
    condition.lock()
    defer { condition.unlock() }
    guard !stopping else {
      throw NXRTError("Session closed. Load a new session before running inference.")
    }
    guard pending == nil else {
      throw NXRTError("Session queue full. Await an earlier run before retrying.")
    }
    pending = job
    condition.signal()
  }

  private func next() -> Job? {
    condition.lock()
    defer { condition.unlock() }
    while pending == nil && !stopping { condition.wait() }
    defer { pending = nil }
    return pending
  }

  package func stop(_ waiter: CheckedContinuation<Void, Never>?) {
    condition.lock()
    if stopped {
      condition.unlock()
      waiter?.resume()
      return
    }
    if let waiter { waiters.append(waiter) }
    stopping = true
    condition.signal()
    condition.unlock()
  }

  private func finished() {
    condition.lock()
    stopped = true
    let replies = waiters
    waiters.removeAll()
    condition.unlock()
    for waiter in replies { waiter.resume() }
  }
}
