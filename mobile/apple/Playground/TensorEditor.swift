import Foundation
import NXRT

enum EditorType: Int32 {
  case float32 = 1, uint8 = 2, int8 = 3, int32 = 6, int64 = 7, bool = 9

  var name: String {
    switch self {
    case .float32: "Float32"
    case .uint8: "UInt8"
    case .int8: "Int8"
    case .int32: "Int32"
    case .int64: "Int64"
    case .bool: "Bool"
    }
  }

  private var width: Int {
    switch self {
    case .int64: 8
    case .float32, .int32: 4
    default: 1
    }
  }

  func parse(_ text: String, count: Int, port: String) throws -> Data {
    let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
    if trimmed.isEmpty { return Data(count: count * width) }
    let parts = trimmed.split(separator: ",", maxSplits: count, omittingEmptySubsequences: false)
    guard parts.count == count else { throw LabError("Enter \(count) values for \(port).") }
    var data = Data(capacity: count * width)
    for part in parts {
      let value = part.trimmingCharacters(in: .whitespacesAndNewlines)
      let error = LabError("Enter valid \(name) values for \(port).")
      switch self {
      case .float32:
        guard let f = Float(value), f.isFinite else { throw error }
        withUnsafeBytes(of: f.bitPattern.littleEndian) { data.append(contentsOf: $0) }
      case .int32:
        guard let n = Int32(value) else { throw error }
        withUnsafeBytes(of: n.littleEndian) { data.append(contentsOf: $0) }
      case .int64:
        guard let n = Int64(value) else { throw error }
        withUnsafeBytes(of: n.littleEndian) { data.append(contentsOf: $0) }
      case .int8:
        guard let n = Int8(value) else { throw error }
        data.append(UInt8(bitPattern: n))
      case .uint8:
        guard let n = UInt8(value) else { throw error }
        data.append(n)
      case .bool:
        switch value {
        case "true", "1": data.append(1)
        case "false", "0": data.append(0)
        default: throw LabError("Enter true, false, 1 or 0 for \(port).")
        }
      }
    }
    return data
  }

  func preview(_ data: Data) -> String {
    data.withUnsafeBytes { (bytes: UnsafeRawBufferPointer) in
      (0..<min(8, data.count / width)).map { index -> String in
        let offset = index * width
        switch self {
        case .float32: return String(Float(bitPattern: UInt32(littleEndian: bytes.loadUnaligned(fromByteOffset: offset, as: UInt32.self))))
        case .int32: return String(Int32(littleEndian: bytes.loadUnaligned(fromByteOffset: offset, as: Int32.self)))
        case .int64: return String(Int64(littleEndian: bytes.loadUnaligned(fromByteOffset: offset, as: Int64.self)))
        case .int8: return String(Int8(bitPattern: bytes[offset]))
        case .uint8: return String(bytes[offset])
        case .bool: return String(bytes[offset] != 0)
        }
      }.joined(separator: ", ")
    }
  }
}

func editorSymbols(_ signature: ModelSignature) -> [Int64] {
  let dims = signature.inputs.filter { $0.hasInitializer != true }.flatMap { $0.shape ?? [] }
  return Set(dims.filter { $0 < 0 }).sorted(by: >)
}

// Symbol IDs are local to one projection. Join source and prepared axes by
// port name and position, then enforce both sets of equality constraints.
func feeds(_ source: ModelSignature, _ prepared: ModelSignature, _ edits: [String: String],
           _ dimensions: [Int64: String]) throws -> [String: Tensor] {
  var remaining: Int64 = 1_000_000
  var tensors: [String: Tensor] = [:]
  var bound: [Int64: Int64] = [:]
  var ports: [String: ModelPort] = [:]
  for port in source.inputs { ports[port.name] = port }
  for port in prepared.inputs {
    guard let type = EditorType(rawValue: port.dataType),
          let declared = ports[port.name], declared.dataType == port.dataType,
          let axes = declared.shape, let plan = port.shape, axes.count == plan.count else {
      throw LabError("Unsupported type or rank for \(port.name). Check placement or use the SDK.")
    }
    var count: Int64 = 1
    let shape = try zip(axes, plan).map { dim, expected -> Int64 in
      let extent = dim < 0 ? Int64(dimensions[dim] ?? "1") : dim
      guard let n = extent, (0...1_000_000).contains(n), n == 0 || count <= remaining / n else {
        throw LabError("Use nonnegative sizes and at most one million input elements total.")
      }
      guard n == (expected < 0 ? bound[expected] ?? n : expected) else {
        throw LabError("Size for \(port.name) conflicts with the prepared graph.")
      }
      if expected < 0 { bound[expected] = n }
      count *= n
      return n
    }
    guard count <= remaining else { throw LabError("Too many input values. Choose a smaller graph.") }
    remaining -= count
    let data = try type.parse(edits[port.name] ?? "", count: Int(count), port: port.name)
    tensors[port.name] = Tensor(dataType: type.rawValue, shape: shape, bytes: data)
  }
  return tensors
}
