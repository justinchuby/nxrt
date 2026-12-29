import CNXRT
import Foundation

public struct NXRTError: LocalizedError, Sendable {
  /// Native status code, or nil for a Swift-side validation failure.
  public let code: UInt32?
  public let message: String
  public var errorDescription: String? { message }

  init(_ message: String, code: UInt32? = nil) {
    self.message = message
    self.code = code
  }
}

func check(_ status: OpaquePointer?, _ operation: String) throws {
  guard let status else { return }
  defer { nxrt_release_status(status) }
  let message = String(cString: nxrt_get_error_message(status))
  throw NXRTError("\(operation) failed: \(message)", code: nxrt_get_error_code(status).rawValue)
}

/// Prepared session port. A nil shape means unknown rank or a non-tensor.
/// An empty shape denotes a scalar. Equal negative dimensions identify one
/// symbol within this session. Substitute concrete extents before inference.
public struct ModelPort: Sendable, Equatable {
  public let name: String
  public let dataType: Int32  // ONNX tensor type, 0 if unavailable.
  public let shape: [Int64]?
}

public struct ModelSignature: Sendable {
  public let inputs: [ModelPort]
  public let outputs: [ModelPort]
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
    return ModelPort(name: name, dataType: port.data_type, shape: shape)
  }
}

/// A CPU session for a local ONNX file. Each session owns one native thread.
public final class Session: Sendable {
  private let worker = Worker()

  private init() {}

  public static func load(_ model: URL) async throws -> Session {
    try Task.checkCancellation()
    let path = model.path(percentEncoded: false)
    guard model.isFileURL, !path.isEmpty, !path.utf8.contains(0) else {
      throw NXRTError(
        "Expected a local ONNX file URL without NUL bytes. Download the file before loading it.")
    }
    let session = Session()
    let worker = session.worker
    try await withCheckedThrowingContinuation { (ready: CheckedContinuation<Void, Error>) in
      let thread = Thread {
        var handle: OpaquePointer?
        defer {
          nxrt_release_session(handle)
          worker.finished()
        }
        do {
          try check(nxrt_create_session(path, &handle), "Loading \(path)")
          guard let handle else { throw NXRTError("Loading \(path) returned no session.") }
          ready.resume()
          while let job = worker.next() {
            autoreleasepool { job(handle) }
          }
        } catch {
          ready.resume(throwing: error)
        }
      }
      thread.name = "NXRT Session"
      thread.stackSize = 4 * 1024 * 1024
      thread.start()
    }
    try Task.checkCancellation()
    return session
  }

  /// Pass exact ONNX names. Inputs and results are independent Swift values.
  /// Cancellation is observed at call boundaries. An in-flight native call runs to completion.
  public func run(_ inputs: [String: Tensor], outputs: [String]) async throws -> [String: Tensor] {
    try await perform { try invoke($0, inputs, outputs) }
  }

  /// Copied graph facts. A successful query does not prove execution for a given input.
  public func signature() async throws -> ModelSignature {
    try await perform {
      try ModelSignature(inputs: ports($0, output: 0), outputs: ports($0, output: 1))
    }
  }

  private func perform<T: Sendable>(_ operation: @escaping @Sendable (OpaquePointer) throws -> T) async throws -> T {
    try Task.checkCancellation()
    let result = try await withCheckedThrowingContinuation {
      (reply: CheckedContinuation<T, Error>) in
      do {
        try worker.submit { session in
          reply.resume(with: Result { try operation(session) })
        }
      } catch {
        reply.resume(throwing: error)
      }
    }
    try Task.checkCancellation()
    return result
  }

  /// Stop accepting work, drain accepted calls and await native teardown. Safe to repeat.
  public func close() async {
    await withCheckedContinuation { worker.stop($0) }
  }

  deinit { worker.stop(nil) }
}

// A Swift actor alone can change threads across invocations. Keep raw handles entirely
// on the owner thread. Only this condition-protected mailbox crosses thread boundaries.
private final class Worker: @unchecked Sendable {
  typealias Job = @Sendable (OpaquePointer) -> Void
  private let condition = NSCondition()
  private var pending: Job?
  private var stopping = false
  private var stopped = false
  private var waiters: [CheckedContinuation<Void, Never>] = []

  func submit(_ job: @escaping Job) throws {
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

  func next() -> Job? {
    condition.lock()
    defer { condition.unlock() }
    while pending == nil && !stopping { condition.wait() }
    defer { pending = nil }
    return pending
  }

  func stop(_ waiter: CheckedContinuation<Void, Never>?) {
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

  func finished() {
    condition.lock()
    stopped = true
    let replies = waiters
    waiters.removeAll()
    condition.unlock()
    for waiter in replies { waiter.resume() }
  }
}
