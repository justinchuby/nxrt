import CNXRT
import Foundation
import NXRT

/// Local Hugging Face tokenizer. Load once and reuse on the same executor.
public final class Tokenizer {
  private let handle: OpaquePointer

  public init(json: Data) throws {
    var value: OpaquePointer?
    try json.withUnsafeBytes { bytes in
      try check(nxrt_tokenizer_create(bytes.bindMemory(to: UInt8.self).baseAddress, bytes.count, &value),
                "Loading tokenizer.json")
    }
    guard let value else { throw NXRTError("Missing tokenizer handle.") }
    handle = value
  }

  deinit { nxrt_tokenizer_release(handle) }

  public func encode(_ text: String, addSpecialTokens: Bool = false) throws -> [Int64] {
    var value: OpaquePointer?
    defer { nxrt_release_value(value) }
    try Array(text.utf8).withUnsafeBufferPointer { bytes in
      try check(nxrt_tokenizer_encode(handle, bytes.baseAddress, bytes.count,
                                      addSpecialTokens ? 1 : 0, &value), "Encoding text")
    }
    guard let value else { throw NXRTError("Missing token IDs.") }
    let ids = try Tensor(copying: value, name: "ids")
    var output = [Int64](repeating: 0, count: ids.bytes.count / MemoryLayout<Int64>.stride)
    _ = output.withUnsafeMutableBytes { ids.bytes.copyBytes(to: $0) }
    return output
  }

  public func decode(_ ids: [Int64], skipSpecialTokens: Bool = false) throws -> String {
    var value: OpaquePointer?
    defer { nxrt_release_value(value) }
    try check(nxrt_tokenizer_decode(handle, ids, ids.count, skipSpecialTokens ? 1 : 0, &value),
              "Decoding token IDs")
    guard let value else { throw NXRTError("Missing decoded text.") }
    return try String(decoding: Tensor(copying: value, name: "text").bytes, as: UTF8.self)
  }
}
