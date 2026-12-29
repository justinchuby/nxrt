import CNXRT
import Foundation

// The Rust bridge asserts Send + Sync for immutable owners and pins. The native
// handle is never exposed publicly and ARC owns its sole release.
public final class StateOwner: @unchecked Sendable {
  fileprivate let handle: OpaquePointer

  public enum Kind: Sendable {
    case kvCache(capacity: Int)
    case tensorBundle
  }

  public init(_ kind: Kind) throws {
    let type: String
    let rows: Int
    switch kind {
    case .kvCache(let capacity):
      guard capacity > 0 else { throw NXRTError("Provide a positive KV row capacity.") }
      type = "KVCache"
      rows = capacity
    case .tensorBundle:
      type = "TensorBundle"
      rows = 1
    }
    var raw: OpaquePointer?
    try check(nxrt_create_state_owner("pkg.nxrt.state", type, rows, &raw), "Creating state owner")
    guard let raw else { throw NXRTError("Missing state owner.") }
    handle = raw
  }

  deinit { nxrt_release_state_owner(handle) }
}

/// Retain a value to retry or branch. Passing it to a call never changes it.
public final class StateValue: @unchecked Sendable {
  fileprivate let handle: OpaquePointer
  fileprivate init(_ handle: OpaquePointer?) throws {
    guard let handle else { throw NXRTError("Missing state value.") }
    self.handle = handle
  }
  deinit { nxrt_release_state(handle) }
}

public struct InvocationResult: Sendable {
  public let tensors: [String: Tensor]
  public let states: [String: StateValue]
}

private func validName(_ name: String) throws -> String {
  guard !name.isEmpty, !name.utf8.contains(0) else { throw NXRTError("Expected a nonempty name without NUL.") }
  return name
}

// Keep all UTF-8 storage and all referenced owners/pins alive through the C call.
private func withBindings<Value, Binding, Result>(
  _ values: [String: Value], make: (UnsafePointer<CChar>, Value) throws -> Binding,
  body: ([Binding]) throws -> Result
) throws -> Result {
  let pairs = Array(values)
  defer { withExtendedLifetime(pairs) {} }
  var bytes: [CChar] = [0]
  let offsets = try pairs.map { pair in
    let index = bytes.count
    bytes.append(contentsOf: try validName(pair.key).utf8CString)
    return index
  }
  return try bytes.withUnsafeBufferPointer { buffer in
    let bindings = try pairs.indices.map { try make(buffer.baseAddress! + offsets[$0], pairs[$0].value) }
    return try body(bindings)
  }
}

private func withTensors<T>(_ tensors: [String: Tensor], _ body: ([NxrtTensorInput]) throws -> T) throws -> T {
  var owned: [OpaquePointer] = []
  defer { for value in owned { nxrt_release_value(value) } }
  return try withBindings(tensors, make: { name, tensor in
    let handle = try tensor.makeValue(String(cString: name))
    owned.append(handle)
    return NxrtTensorInput(name: name, tensor: handle)
  }, body: body)
}

/// A CPU session for an opaque state graph. Each graph input gets an explicit
/// owner. Reuse an owner only where sessions are authorized to share values.
public final class InvocationSession: Sendable {
  private let worker = Worker()
  private init() {}

  public static func load(_ model: URL, owners: [String: StateOwner],
                          maxLoadBytes: Int? = nil, admission: HostAdmission? = nil) async throws -> InvocationSession {
    try Task.checkCancellation()
    let path = model.path(percentEncoded: false)
    guard model.isFileURL, !path.isEmpty, !path.utf8.contains(0), (maxLoadBytes ?? 1) > 0 else {
      throw NXRTError("Provide a local file URL and a positive optional byte limit.")
    }
    let session = InvocationSession()
    try await session.worker.start(release: { nxrt_release_invocation($0) }) {
      try withBindings(owners, make: { NxrtOwnerInput(name: $0, owner: $1.handle) }) { bindings in
        var raw: OpaquePointer?
        try check(nxrt_create_invocation(path, maxLoadBytes ?? 0, bindings, bindings.count, admission?.handle, &raw),
                  "Loading state graph")
        guard let raw else { throw NXRTError("Missing invocation session.") }
        return raw
      }
    }
    try Task.checkCancellation()
    return session
  }

  public func empty(_ name: String) async throws -> StateValue {
    try await worker.perform { session in
      var value: OpaquePointer?
      try check(nxrt_empty_state(session, try validName(name), &value), "Initializing state")
      return try StateValue(value)
    }
  }

  public func initial(_ name: String, fields: [String: Tensor]) async throws -> StateValue {
    try await worker.perform { session in
      try withTensors(fields) { inputs in
        var value: OpaquePointer?
        try check(nxrt_initial_fields(session, try validName(name), inputs, inputs.count, &value),
                  "Initializing bundle")
        return try StateValue(value)
      }
    }
  }

  /// Choose ordinary outputs and state successors separately. Cancellation at
  /// the return boundary discards the candidate and preserves all input pins.
  public func invoke(_ tensors: [String: Tensor], states: [String: StateValue],
                     outputs: [String], successors: [String]) async throws -> InvocationResult {
    try await worker.perform { session in
      var results: OpaquePointer?
      defer { nxrt_release_results(results) }
      try withTensors(tensors) { inputs in
        try withBindings(states, make: { NxrtStateInput(name: $0, state: $1.handle) }) { pins in
          try check(nxrt_invoke(session, inputs, inputs.count, pins, pins.count, &results), "Invoking graph")
        }
      }
      var values: [String: Tensor] = [:]
      for name in outputs {
        var tensor: OpaquePointer?
        try check(nxrt_take_tensor(results, try validName(name), &tensor), "Taking tensor output")
        guard let tensor else { throw NXRTError("Missing output tensor.") }
        defer { nxrt_release_value(tensor) }
        values[name] = try Tensor(copying: tensor, name: name)
      }
      var next: [String: StateValue] = [:]
      for name in successors {
        var value: OpaquePointer?
        try check(nxrt_take_state(results, try validName(name), &value), "Taking state output")
        next[name] = try StateValue(value)
      }
      return InvocationResult(tensors: values, states: next)
    }
  }

  public func close() async { await withCheckedContinuation { worker.stop($0) } }
  deinit { worker.stop(nil) }
}
