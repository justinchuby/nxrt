import CNXRT
import Foundation

/// Row-major little-endian ONNX data. The native runtime validates dtype, shape and bytes at run time.
public struct Tensor: Sendable {
  public let dataType: Int32
  public let shape: [Int64]
  public let bytes: Data

  public init(dataType: Int32, shape: [Int64], bytes: Data) {
    self.dataType = dataType
    self.shape = shape
    self.bytes = bytes
  }

  public init(_ values: [Float], shape: [Int64]) {
    self.init(dataType: 1, shape: shape, bytes: values.withUnsafeBytes { Data($0) })
  }

  public func floats() throws -> [Float] {
    let stride = MemoryLayout<Float>.stride
    guard dataType == 1, bytes.count.isMultiple(of: stride) else {
      throw NXRTError(
        "Expected a float32 tensor. Received ONNX type \(dataType) and \(bytes.count) bytes.")
    }
    var values = [Float](repeating: 0, count: bytes.count / stride)
    _ = values.withUnsafeMutableBytes { bytes.copyBytes(to: $0) }
    return values
  }

  fileprivate func makeValue(_ name: String) throws -> OpaquePointer {
    var value: OpaquePointer?
    try bytes.withUnsafeBytes { data in
      try check(
        nxrt_create_tensor(data.baseAddress, data.count, shape, shape.count, dataType, &value),
        "Creating input \(name)")
    }
    guard let value else { throw NXRTError("Missing native handle for input \(name).") }
    return value
  }

  fileprivate init(copying value: OpaquePointer, name: String) throws {
    var type: Int32 = 0
    var rank = 0
    var data: UnsafeRawPointer?
    var size = 0
    let operation = "Reading output \(name)"
    try check(nxrt_get_tensor_dtype(value, &type), operation)
    try check(nxrt_get_tensor_rank(value, &rank), operation)
    var dimensions = [Int64](repeating: 0, count: rank)
    try check(nxrt_get_tensor_shape(value, &dimensions, rank), operation)
    try check(nxrt_get_tensor_data(value, &data, &size), operation)
    guard let data else { throw NXRTError("Missing native data for output \(name).") }
    self.init(dataType: type, shape: dimensions, bytes: Data(bytes: data, count: size))
  }
}

func invoke(_ session: OpaquePointer, _ inputs: [String: Tensor], _ outputs: [String]) throws
  -> [String: Tensor]
{
  guard !outputs.isEmpty, Set(outputs).count == outputs.count else {
    throw NXRTError("Request at least one output and list each output name only once.")
  }
  let ports = Array(inputs)
  let names = ports.map(\.key)
  var utf8: [CChar] = []
  let offsets = try (names + outputs).map { name in
    guard !name.isEmpty, !name.utf8.contains(0) else {
      throw NXRTError("Use nonempty ONNX port names without NUL bytes.")
    }
    let offset = utf8.count
    utf8.append(contentsOf: name.utf8CString)
    return offset
  }
  var arguments: [OpaquePointer?] = []
  var results = [OpaquePointer?](repeating: nil, count: outputs.count)
  defer {
    for value in arguments { nxrt_release_value(value) }
    for value in results { nxrt_release_value(value) }
  }
  for (name, tensor) in ports {
    arguments.append(try tensor.makeValue(name))
  }
  try utf8.withUnsafeBufferPointer { buffer in
    let pointers = offsets.map { buffer.baseAddress?.advanced(by: $0) }
    try pointers.withUnsafeBufferPointer { ports in
      try check(
        nxrt_run(
          session, ports.baseAddress, arguments, names.count,
          ports.baseAddress?.advanced(by: names.count), outputs.count, &results),
        "Running inference")
    }
  }
  var tensors: [String: Tensor] = [:]
  for (name, value) in zip(outputs, results) {
    guard let value else { throw NXRTError("Missing native handle for output \(name).") }
    tensors[name] = try Tensor(copying: value, name: name)
  }
  return tensors
}
