import CNXRT
import Foundation

/// Source declarations only. Zero IR or opset means missing or ambiguous information.
/// No kernels, weights or memory fit have been verified.
public struct ModelDeclaration: Sendable {
  public let irVersion: Int64
  public let defaultOpset: Int64
  /// Counts root dense and sparse initializer tensors. Nested dependencies may still exist.
  public let externalInitializerTensors: Int
  public let signature: ModelSignature

  /// Keep source initializers at their defaults when preparing automatic feeds.
  /// Pass the prepared signature of this same immutable model.
  public func usingDefaults(_ prepared: ModelSignature) -> ModelSignature {
    let initialized = Set(signature.inputs.filter { $0.hasInitializer == true }.map(\.name))
    return ModelSignature(inputs: prepared.inputs.filter { !initialized.contains($0.name) }, outputs: prepared.outputs)
  }
}

extension Session {
  /// Keep this local ONNX file immutable through the call. Does not create a session.
  public static func inspect(_ model: URL, maxLoadBytes: Int? = nil) async throws -> ModelDeclaration {
    try Task.checkCancellation()
    let path = model.path(percentEncoded: false)
    guard model.isFileURL, !path.isEmpty, !path.utf8.contains(0) else {
      throw NXRTError("Provide a local ONNX file URL without NUL bytes.")
    }
    if let maxLoadBytes, maxLoadBytes <= 0 {
      throw NXRTError("Use a positive byte limit or omit maxLoadBytes.")
    }
    var info = NxrtSourceInfo()
    var handle: OpaquePointer?
    try check(nxrt_inspect_model(path, maxLoadBytes ?? 0, &info, &handle), "Inspecting ONNX source")
    defer { nxrt_release_declarations(handle) }
    try Task.checkCancellation()
    func read(_ count: Int, output: Int32) throws -> [ModelPort] {
      try (0..<count).map { index in
        var entry = NxrtDeclaredPort()
        try check(nxrt_declared_port(handle, output, index, &entry), "Reading declared port")
        let p = entry.port
        let name = String(decoding: UnsafeBufferPointer(start: p.name, count: p.name_len), as: UTF8.self)
        let shape = p.rank < 0 ? nil : Array(UnsafeBufferPointer(start: entry.dimensions, count: Int(p.rank)))
        return ModelPort(hasInitializer: entry.has_initializer != 0, name: name, dataType: p.data_type, shape: shape)
      }
    }
    return try ModelDeclaration(
      irVersion: info.ir_version, defaultOpset: info.default_opset,
      externalInitializerTensors: info.external_initializer_tensors,
      signature: ModelSignature(inputs: read(info.inputs, output: 0), outputs: read(info.outputs, output: 1)))
  }
}
