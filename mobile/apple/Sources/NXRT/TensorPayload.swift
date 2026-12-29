/// Logical dense ONNX payloads. These are not allocation sizes or a peak memory bound.
public struct TensorPayload: Sendable {
  public enum Unknown: Sendable {
    case rank, dimension, elementType, overflow
  }
  public struct Port: Sendable {
    public let name: String
    public let elements: Int64?
    public let bytes: Int64?
    public let unknown: Unknown?
  }
  public let inputs: [Port]
  public let outputs: [Port]

  private func total(_ ports: [Port], _ field: KeyPath<Port, Int64?>) -> Int64? {
    var sum: Int64 = 0
    for port in ports {
      guard let value = port[keyPath: field], value <= Int64.max - sum else { return nil }
      sum += value
    }
    return sum
  }
  public var inputBytes: Int64? { total(inputs, \.bytes) }
  public var outputBytes: Int64? { total(outputs, \.bytes) }
  public var inputElements: Int64? { total(inputs, \.elements) }

  fileprivate static func measure(_ port: ModelPort, _ sizes: [Int64: Int64]) -> Port {
    func unknown(_ reason: Unknown, elements: Int64? = nil) -> Port {
      Port(name: port.name, elements: elements, bytes: nil, unknown: reason)
    }
    guard let shape = port.shape else { return unknown(.rank) }
    let axes = shape.map { $0 < 0 ? sizes[$0] ?? -1 : $0 }
    var count: Int64 = 1
    if axes.contains(0) {
      count = 0
    } else {
      guard !axes.contains(-1) else { return unknown(.dimension) }
      for n in axes {
        guard count <= Int64.max / n else { return unknown(.overflow) }
        count *= n
      }
    }
    // Bytes per complete packing group, followed by a rounded partial group.
    let group: Int64, width: Int64
    switch port.dataType {
    case 1, 6, 12: (group, width) = (1, 4)
    case 2, 3, 9, 17...20, 24: (group, width) = (1, 1)
    case 4, 5, 10, 16: (group, width) = (1, 2)
    case 7, 11, 13, 14: (group, width) = (1, 8)
    case 15: (group, width) = (1, 16)
    case 21...23: (group, width) = (2, 1)
    case 25, 26: (group, width) = (4, 1)
    case 27, 28: (group, width) = (4, 3)
    default: return unknown(.elementType, elements: count)
    }
    let tail = ((count % group) * width + group - 1) / group
    guard count / group <= (Int64.max - tail) / width else { return unknown(.overflow, elements: count) }
    return Port(name: port.name, elements: count, bytes: count / group * width + tail, unknown: nil)
  }
}

extension ModelSignature {
  /// Bind negative symbol IDs from this signature only. Omitted symbols stay unresolved.
  /// Source inputs with default initializers are excluded unless explicitly requested.
  public func tensorPayload(sizes: [Int64: Int64] = [:], includeInitializers: Bool = false) throws -> TensorPayload {
    let symbols = Set((inputs + outputs).flatMap { $0.shape ?? [] }.filter { $0 < 0 })
    for (id, size) in sizes where !symbols.contains(id) || size < 0 {
      throw NXRTError("Invalid size \(size) for symbol \(id). Use this signature's negative IDs and nonnegative extents.")
    }
    return TensorPayload(
      inputs: inputs.filter { includeInitializers || $0.hasInitializer != true }.map { TensorPayload.measure($0, sizes) },
      outputs: outputs.map { TensorPayload.measure($0, sizes) })
  }
}

/// Logical bytes of selected inputs under two explicit shape bindings.
/// Each tensor is packed independently. This excludes allocator and provider overhead.
public struct InputPayloadChange: Sendable {
  public let before: TensorPayload
  public let after: TensorPayload

  /// Signed difference. A missing total on either side leaves the change unknown.
  public var deltaBytes: Int64? {
    guard let first = before.inputBytes, let last = after.inputBytes else { return nil }
    return last - first
  }
}

extension ModelSignature {
  /// Compare the same named feeds without counting unrelated inputs or outputs.
  /// Selecting an initializer explicitly includes it. No tensor storage is allocated.
  public func inputPayloadChange(
    names: Set<String>, from: [Int64: Int64], to: [Int64: Int64]
  ) throws -> InputPayloadChange {
    guard !names.isEmpty else { throw NXRTError("Select at least one input to compare.") }
    let selected = inputs.filter { names.contains($0.name) }
    if let missing = names.subtracting(selected.map(\.name)).sorted().first {
      throw NXRTError("Unknown input '\(missing)'. Select names from this model signature.")
    }
    let feeds = ModelSignature(inputs: selected, outputs: [])
    return try InputPayloadChange(
      before: feeds.tensorPayload(sizes: from, includeInitializers: true),
      after: feeds.tensorPayload(sizes: to, includeInitializers: true))
  }
}
