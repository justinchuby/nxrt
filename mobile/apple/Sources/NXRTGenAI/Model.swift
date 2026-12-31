import CNXRT
import Foundation
import NXRT

/// An inspected local package. Prepare once on the inspection's owner worker.
public final class Model: Sendable {
  public struct Descriptor: Decodable, Sendable {
    public let entry: String?
    public let contract: String
    public let version: UInt32
    public let availability: Availability

    public struct Availability: Decodable, Sendable {
      public let status: String
      public let field: String?
      public let reason: String?
    }
  }

  public let descriptors: [Descriptor]
  /// Complete Rust projection, including logical keys, constraints and defaults.
  public let descriptorData: Data
  fileprivate let worker: Worker

  private init(worker: Worker, data: Data) throws {
    self.worker = worker
    descriptorData = data
    descriptors = try JSONDecoder().decode([Descriptor].self, from: data)
  }

  public static func inspect(_ root: URL, maxLoadBytes: Int? = nil,
                             admission: HostAdmission? = nil) async throws -> Model {
    try Task.checkCancellation()
    let path = root.path(percentEncoded: false)
    guard root.isFileURL, !path.isEmpty, !path.utf8.contains(0), (maxLoadBytes ?? 1) > 0 else {
      throw NXRTError("Provide a local package and a positive load limit.")
    }
    let worker = Worker()
    try await worker.start(release: { nxrt_release_workflow_model($0) }) {
      var options: OpaquePointer?
      try check(nxrt_create_session_options(&options), "Creating inspection options")
      defer { nxrt_release_session_options(options) }
      if let admission {
        try check(nxrt_set_session_admission(options, admission.handle), "Binding model admission")
      }
      if let maxLoadBytes {
        try check(nxrt_limit_model_load_bytes(options, maxLoadBytes), "Limiting model load")
      }
      var handle: OpaquePointer?
      try check(nxrt_inspect_workflow_model(path, options, &handle), "Inspecting workflow model")
      guard let handle else { throw NXRTError("Missing inspected model handle.") }
      return handle
    }
    do {
      let data = try await worker.perform { handle in
        var bytes: UnsafePointer<UInt8>?
        var size = 0
        try check(nxrt_workflow_model_descriptors(handle, &bytes, &size), "Reading model descriptors")
        guard let bytes, size > 0 else { throw NXRTError("Missing model descriptors.") }
        return Data(bytes: bytes, count: size)
      }
      return try Model(worker: worker, data: data)
    } catch {
      await withCheckedContinuation { worker.stop($0) }
      throw error
    }
  }

  public func prepareTensors(entry: String? = nil) async throws -> TensorModel {
    guard entry?.utf8.contains(0) != true else { throw NXRTError("Remove NUL from the entry key.") }
    try await worker.perform {
      try check(nxrt_prepare_tensor_model($0, entry), "Preparing tensor model")
    }
    return TensorModel(model: self)
  }

  public func close() async { await withCheckedContinuation { worker.stop($0) } }
  deinit { worker.stop(nil) }
}

/// Retains its originating model. Closing either handle ends the shared scope.
public struct TensorModel: Sendable {
  fileprivate let model: Model

  public func run(_ inputs: [String: Tensor], outputs: [String]) async throws -> [String: Tensor] {
    try await model.worker.perform { try invoke($0, inputs, outputs, using: nxrt_run_tensor_model) }
  }

  public func close() async { await model.close() }
}
