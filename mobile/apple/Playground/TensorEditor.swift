import Foundation
import NXRT
import NXRTWorkflow

private let editorLimit: Int64 = 1_000_000

enum EditorType: Int32, CaseIterable {
  case float32 = 1, uint8 = 2, int8 = 3, uint16 = 4, int16 = 5, int32 = 6, int64 = 7, bool = 9
  case float16 = 10, float64 = 11, uint32 = 12, uint64 = 13, bfloat16 = 16

  var name: String {
    switch self {
    case .float16: "Float16"
    case .bfloat16: "BFloat16"
    case .float64: "Float64"
    case .int16: "Int16"
    case .uint16: "UInt16"
    case .uint32: "UInt32"
    case .uint64: "UInt64"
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
    case .int64, .uint64, .float64: 8
    case .float32, .int32, .uint32: 4
    case .float16, .bfloat16, .int16, .uint16: 2
    case .bool, .int8, .uint8: 1
    }
  }

  func parse(_ text: String, count: Int, port: String) throws -> Data {
    let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
    if trimmed.isEmpty { return Data(count: count * width) }
    let parts = trimmed.split(separator: ",", maxSplits: count, omittingEmptySubsequences: false)
    guard parts.count == count else { throw LabError("Enter \(count) values for \(port).") }
    var data = Data(capacity: count * width)
    func append<T: FixedWidthInteger>(_ value: T?) throws {
      guard let value else { throw LabError("Enter valid \(name) values for \(port).") }
      withUnsafeBytes(of: value.littleEndian) { data.append(contentsOf: $0) }
    }
    for part in parts {
      let value = part.trimmingCharacters(in: .whitespacesAndNewlines)
      let error = LabError("Enter valid \(name) values for \(port).")
      switch self {
      case .float16:
        guard let f = Float(value).map({ Float16($0) }), f.isFinite else { throw error }
        try append(f.bitPattern)
      case .bfloat16:
        guard let f = Float(value), f.isFinite else { throw error }
        // Keep the upper half of binary32, rounding ties to even.
        let bits = f.bitPattern
        let upper = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16
        guard upper & 0x7f80 != 0x7f80 else { throw error }
        try append(UInt16(upper))
      case .float32:
        guard let f = Float(value), f.isFinite else { throw error }
        try append(f.bitPattern)
      case .float64:
        guard let f = Double(value), f.isFinite else { throw error }
        try append(f.bitPattern)
      case .int8: try append(Int8(value))
      case .uint8: try append(UInt8(value))
      case .int16: try append(Int16(value))
      case .uint16: try append(UInt16(value))
      case .int32: try append(Int32(value))
      case .uint32: try append(UInt32(value))
      case .int64: try append(Int64(value))
      case .uint64: try append(UInt64(value))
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
        func read<T: FixedWidthInteger>(_ type: T.Type) -> T {
          T(littleEndian: bytes.loadUnaligned(fromByteOffset: offset, as: type))
        }
        switch self {
        case .float16: return String(Float(Float16(bitPattern: read(UInt16.self))))
        case .bfloat16: return String(Float(bitPattern: UInt32(read(UInt16.self)) << 16))
        case .float32: return String(Float(bitPattern: read(UInt32.self)))
        case .float64: return String(Double(bitPattern: read(UInt64.self)))
        case .int8: return String(read(Int8.self))
        case .uint8: return String(read(UInt8.self))
        case .int16: return String(read(Int16.self))
        case .uint16: return String(read(UInt16.self))
        case .int32: return String(read(Int32.self))
        case .uint32: return String(read(UInt32.self))
        case .int64: return String(read(Int64.self))
        case .uint64: return String(read(UInt64.self))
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

enum MediaFormat: Equatable {
  case rgb(width: Int, height: Int), imageNet, waveform

  init?(_ port: ModelPort) {
    guard port.hasInitializer != true, let axes = port.shape else { return nil }
    self.init(type: port.dataType, axes: axes)
  }

  init?(_ port: Model.Descriptor.Port) {
    guard let type = EditorType.allCases.first(where: { $0.name.lowercased() == port.dtype }) else { return nil }
    self.init(type: type.rawValue, axes: port.shape.map { if case .fixed(let n) = $0 { return n }; return -1 })
  }

  private init?(type: Int32, axes: [Int64]) {
    guard axes.first == 1 || (axes.first ?? 0) < 0 else { return nil }
    switch type {
    case 2 where axes.count == 4 && (axes[3] == 3 || axes[3] < 0):
      let h = axes[1] < 0 ? 224 : axes[1], w = axes[2] < 0 ? 224 : axes[2]
      guard (1...4096).contains(h), (1...4096).contains(w), h * w * 3 <= editorLimit else { return nil }
      self = .rgb(width: Int(w), height: Int(h))
    case 1 where axes.count == 4 && zip(axes, [1, 3, 224, 224]).allSatisfy({ $0 < 0 || $0 == $1 }):
      self = .imageNet
    case 1 where axes.count == 2 && (axes[1] < 0 || (1600...160000).contains(axes[1])): self = .waveform
    default: return nil
    }
  }

  var description: String {
    switch self {
    case .rgb(let w, let h): "Center crop · RGB \(w) × \(h) · NHWC UInt8"
    case .imageNet: "Center crop · ImageNet RGB 224 × 224 · NCHW Float32"
    case .waveform: "Mono 16 kHz PCM16 WAV · 0.1–10 s · Float32 [1, samples]"
    }
  }
}

struct MediaFeed {
  let name: String
  let tensor: Tensor
  let sizes: [Int64: String]

  init(_ port: ModelPort, _ value: Tensor) throws {
    let mismatch = LabError("Media shape \(value.shape) does not match \(port.name). Choose a matching file or enter values.")
    guard port.dataType == value.dataType, let axes = port.shape, axes.count == value.shape.count else { throw mismatch }
    var symbols: [Int64: String] = [:]
    for (axis, n) in zip(axes, value.shape) {
      if axis < 0 {
        if let bound = symbols[axis], bound != String(n) { throw mismatch }
        symbols[axis] = String(n)
      } else if axis != n { throw mismatch }
    }
    name = port.name
    tensor = value
    sizes = symbols
  }
}

// Symbol IDs are local to one projection. Join source and prepared axes by
// port name and position, then enforce both sets of equality constraints.
func feeds(_ source: ModelSignature, _ prepared: ModelSignature, _ edits: [String: String],
           _ dimensions: [Int64: String], media: MediaFeed? = nil) throws -> [String: Tensor] {
  var remaining = editorLimit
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
      guard let n = extent, (0...editorLimit).contains(n), n == 0 || count <= remaining / n else {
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
    if let media, media.name == port.name {
      guard media.tensor.shape == shape, media.tensor.dataType == port.dataType else {
        throw LabError("Media no longer matches \(port.name). Remove it or restore the input sizes.")
      }
      tensors[port.name] = media.tensor
      continue
    }
    let data = try type.parse(edits[port.name] ?? "", count: Int(count), port: port.name)
    tensors[port.name] = Tensor(dataType: type.rawValue, shape: shape, bytes: data)
  }
  if let media, tensors[media.name] == nil {
    throw LabError("Prepared graph has no input \(media.name). Remove the media or change placement.")
  }
  return tensors
}

struct EditorPayload {
  let summary: String
  let blocked: Bool

  init(_ signature: ModelSignature, _ dimensions: [Int64: String]) {
    var sizes: [Int64: Int64] = [:]
    for id in editorSymbols(signature) {
      guard let size = Int64(dimensions[id] ?? "1"), (0...editorLimit).contains(size) else {
        self = EditorPayload(error: "Enter an integer from 0 to 1000000 for size s\(-id).")
        return
      }
      sizes[id] = size
    }
    guard let payload = try? signature.tensorPayload(sizes: sizes) else {
      self = EditorPayload(error: "Check input sizes against this model's dimensions.")
      return
    }
    self = EditorPayload(payload: payload)
  }

  init(error: String) {
    summary = error
    blocked = true
  }

  init(payload: TensorPayload) {
    func display(_ bytes: Int64?) -> String { bytes.map { "\($0) B" } ?? "unknown" }
    let estimate = "Estimated tensors · inputs \(display(payload.inputBytes)) · outputs \(display(payload.outputBytes))"
    var remaining = editorLimit
    blocked = payload.inputs.contains { port in
      guard let count = port.elements else { return port.unknown == .overflow }
      guard count <= remaining else { return true }
      remaining -= count
      return false
    }
    summary = estimate + (blocked ? "\nReduce input sizes to at most one million elements total or use the SDK."
      : "\nDense data only. Peak memory unknown.")
  }
}

// Keep public workflow names intact. Anonymous extents never share an editor
// with a named symbol, even when the names happen to look like axis labels.
struct WorkflowForm {
  enum Axis: Hashable {
    case symbol(String)
    case independent(String, Int)

    var label: String {
      switch self {
      case .symbol(let name): return name
      case .independent(let port, let i): return "\(port)[\(i)]"
      }
    }
  }

  let ports: Model.Descriptor.TensorPorts

  private func axis(_ dim: Model.Descriptor.Dimension, _ name: String, _ i: Int) -> Axis? {
    switch dim {
    case .fixed: return nil
    case .symbol(let key): return .symbol(key)
    case .any: return .independent(name, i)
    }
  }

  var axes: [Axis] {
    var seen = Set<Axis>()
    return ports.inputs.keys.sorted().flatMap { name in
      ports.inputs[name]!.shape.enumerated().compactMap { i, dim in
        axis(dim, name, i)
      }
    }.filter { seen.insert($0).inserted }
  }

  func label(_ name: String, _ port: Model.Descriptor.Port) -> String {
    let shape = port.shape.enumerated().map { i, dim in
      if case .fixed(let n) = dim { return String(n) }
      return axis(dim, name, i)!.label
    }
    return "\(name) · \(port.dtype) [\(shape.joined(separator: ", "))]" + (port.required == false ? " · optional" : "")
  }

  func bindings(_ media: [String: Tensor]) throws -> [Axis: String] {
    var sizes = [Axis: String]()
    var remaining = editorLimit
    for (name, tensor) in media.sorted(by: { $0.key < $1.key }) {
      let mismatch = LabError("Media shape \(tensor.shape) conflicts with \(name) or a shared dimension. Choose another file or remove media.")
      guard let port = ports.inputs[name], port.shape.count == tensor.shape.count,
            EditorType(rawValue: tensor.dataType)?.name.lowercased() == port.dtype else { throw mismatch }
      var count: Int64 = 1
      for (i, dim) in port.shape.enumerated() {
        let n = tensor.shape[i]
        guard n > 0, count <= remaining / n else {
          throw LabError("Use positive dimensions and at most one million attached elements in total.")
        }
        count *= n
        if let key = axis(dim, name, i) {
          if let bound = sizes[key], bound != String(n) { throw mismatch }
          sizes[key] = String(n)
        } else if dim != .fixed(n) { throw mismatch }
      }
      remaining -= count
    }
    return sizes
  }

  private struct Input {
    let name: String
    let type: EditorType
    let shape: [Int64]
    let count: Int
  }

  private func plan(_ edits: [String: String], _ sizes: [Axis: String], _ media: [String: Tensor]) throws -> [Input] {
    var remaining = editorLimit
    var result: [Input] = []
    for (name, port) in ports.inputs.sorted(by: { $0.key < $1.key }) {
      let text = edits[name] ?? ""
      let attached = media[name]
      if attached == nil && port.required == false && text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { continue }
      guard let type = EditorType.allCases.first(where: { $0.name.lowercased() == port.dtype }) else {
        throw LabError("The editor cannot supply \(name) as \(port.dtype). Choose another workflow or use the SDK.")
      }
      var count: Int64 = 1
      let shape = try port.shape.enumerated().map { i, dim -> Int64 in
        let size: Int64?
        if case .fixed(let n) = dim { size = n }
        else { size = Int64(sizes[axis(dim, name, i)!] ?? "1") }
        guard let n = size, (0...editorLimit).contains(n), n == 0 || count <= editorLimit / n else {
          throw LabError("Check \(name) axis \(i). Use nonnegative sizes up to one million elements.")
        }
        count *= n
        return n
      }
      guard count <= remaining else { throw LabError("Reduce workflow inputs to one million elements in total.") }
      remaining -= count
      if let attached {
        guard attached.shape == shape, attached.dataType == type.rawValue else {
          throw LabError("Sizes changed for \(name). Restore the attached shape or remove media.")
        }
      }
      result.append(Input(name: name, type: type, shape: shape, count: Int(count)))
    }
    return result
  }

  func payload(_ edits: [String: String], _ sizes: [Axis: String], media: [String: Tensor],
               outputs: [String]) throws -> TensorPayload {
    let inputs = try plan(edits, sizes, media)
    var symbols: [String: Int64] = [:]
    for input in inputs {
      for (dim, n) in zip(ports.inputs[input.name]!.shape, input.shape) {
        if case .symbol(let name) = dim { symbols[name] = n }
      }
    }
    // Output-only extents have no binding. Never apply the editor's input default to them.
    let selected = try outputs.map { name in
      guard let port = ports.outputs[name] else { throw LabError("Choose an output declared by this workflow.") }
      let shape = port.shape.map { dim -> Int64 in
        switch dim {
        case .fixed(let n): return n
        case .symbol(let key): return symbols[key] ?? -1
        case .any: return -1
        }
      }
      let type = EditorType.allCases.first { $0.name.lowercased() == port.dtype }
      return ModelPort(name: name, dataType: type?.rawValue ?? 0, shape: shape)
    }
    let feeds = inputs.map { ModelPort(name: $0.name, dataType: $0.type.rawValue, shape: $0.shape) }
    return try ModelSignature(inputs: feeds, outputs: selected).tensorPayload()
  }

  func feeds(_ edits: [String: String], _ sizes: [Axis: String], media: [String: Tensor] = [:]) throws -> [String: Tensor] {
    var result: [String: Tensor] = [:]
    for input in try plan(edits, sizes, media) {
      if let attached = media[input.name] { result[input.name] = attached; continue }
      let bytes = try input.type.parse(edits[input.name] ?? "", count: input.count, port: input.name)
      result[input.name] = Tensor(dataType: input.type.rawValue, shape: input.shape, bytes: bytes)
    }
    return result
  }
}
