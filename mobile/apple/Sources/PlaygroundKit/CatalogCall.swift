import Foundation
import NXRT

struct Binding: Sendable {
  let key, port: String
  let dtype: Int32
  let shape: [Int64]

  init(_ key: String, _ port: String, _ dtype: Int32, _ shape: [Int64]) {
    self.key = key
    self.port = port
    self.dtype = dtype
    self.shape = shape
  }

  func checked(_ value: Tensor?, _ symbols: inout [Int64: Int64]) throws -> Tensor {
    guard let value, value.dataType == dtype, value.shape.count == shape.count else {
      throw ContractError("Expected \(port) with type \(dtype) and rank \(shape.count). Check the catalog revision.")
    }
    for (dim, actual) in zip(shape, value.shape) {
      let expected = dim < 0 ? symbols[dim] ?? actual : dim
      guard actual >= 0, actual == expected else {
        throw ContractError("Unexpected shape \(value.shape) for \(port). Check the input and catalog revision.")
      }
      if dim < 0 { symbols[dim] = actual }
    }
    return value
  }
}

private struct ContractError: LocalizedError {
  let errorDescription: String?
  init(_ message: String) { errorDescription = message }
}

/// A signed catalog stage compiled from an application-input tensor workflow.
public struct CatalogCall: Sendable {
  public let artifact: String
  private let inputs, outputs: [Binding]
  public let carries: [String]
  public let inputPorts: [String: String]
  public let outputPorts: [String: String]

  init(_ artifact: String, _ inputs: [Binding], _ outputs: [Binding]) {
    self.artifact = artifact
    self.inputs = inputs
    self.outputs = outputs
    inputPorts = Dictionary(uniqueKeysWithValues: inputs.map { ($0.key, $0.port) })
    let ports = Dictionary(uniqueKeysWithValues: outputs.map { ($0.key, $0.port) })
    outputPorts = ports
    carries = inputs.map(\.key).filter { ports[$0] != nil }
  }

  public func initialState() throws -> [String: Tensor] {
    var state: [String: Tensor] = [:]
    for item in inputs where outputPorts[item.key] != nil {
      let shape = item.shape.map { max(0, $0) }
      let count = shape.reduce(item.dtype == 7 ? 8 : item.dtype == 1 ? 4 : 1) { $0 * Int($1) }
      state[item.key] = Tensor(dataType: item.dtype, shape: shape, bytes: Data(count: count))
    }
    return state
  }

  public func run(_ session: Session, _ values: [String: Tensor],
                  selecting: Set<String>? = nil) async throws -> [String: Tensor] {
    guard values.count == inputs.count,
          selecting.map({ !$0.isEmpty && $0.isSubset(of: outputPorts.keys) }) ?? true else {
      throw ContractError("Check the input and output names for \(artifact).")
    }
    var symbols: [Int64: Int64] = [:]
    var feeds: [String: Tensor] = [:]
    for item in inputs { feeds[item.port] = try item.checked(values[item.key], &symbols) }
    let requested = outputs.filter { selecting?.contains($0.key) ?? true }
    let result = try await session.run(feeds, outputs: requested.map(\.port))
    var published: [String: Tensor] = [:]
    for item in requested { published[item.key] = try item.checked(result[item.port], &symbols) }
    return published
  }
}
