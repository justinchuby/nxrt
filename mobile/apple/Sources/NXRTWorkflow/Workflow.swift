import CNXRT
import Foundation
import NXRT

/// An exclusive managed sequence. The Rust worker owns all graph and state handles.
public final class Workflow: Sendable {
  private let worker = Worker()
  private init() {}

  /// Pass a slot capacity for a managed entrypoint. Omit it for ordinary directory execution.
  /// Feedback retains equal logical input/output names, starting with zero values
  /// and empty symbolic axes. Leave it off for workflows with their own state.
  public static func load(_ root: URL, entry: String? = nil, capacity: Int? = nil,
                          feedback: Bool = false, maxLoadBytes: Int? = nil,
                          admission: ConcurrencyLimiter? = nil) async throws -> Workflow {
    try Task.checkCancellation()
    let path = root.path(percentEncoded: false)
    guard root.isFileURL, !path.isEmpty, !path.utf8.contains(0),
          entry?.utf8.contains(0) != true, (capacity ?? 1) > 0, (maxLoadBytes ?? 1) > 0 else {
      throw NXRTError("Provide a local workflow and positive limits.")
    }
    let result = Workflow()
    try await result.worker.start(release: { nxrt_release_workflow($0) }) {
      var options: OpaquePointer?
      try check(nxrt_create_session_options(&options), "Creating workflow options")
      defer { nxrt_release_session_options(options) }
      if let admission {
        try check(nxrt_set_session_concurrency_limiter(options, admission.handle), "Binding workflow admission")
      }
      if let maxLoadBytes {
        try check(nxrt_limit_model_load_bytes(options, maxLoadBytes), "Limiting workflow load")
      }
      var handle: OpaquePointer?
      try check(nxrt_create_workflow(path, entry, capacity ?? 0, feedback ? 1 : 0, options, &handle),
                "Loading workflow")
      guard let handle else { throw NXRTError("Missing workflow handle.") }
      return handle
    }
    return result
  }

  public func run(_ inputs: [String: Tensor], outputs: [String]) async throws -> [String: Tensor] {
    try await worker.perform { try invoke($0, inputs, outputs, using: nxrt_run_workflow) }
  }

  public func reset() async throws {
    try await worker.perform { try check(nxrt_reset_workflow($0), "Resetting workflow") }
  }

  public func info(token: Int64 = -1) async throws -> (vocabulary: Int, stop: Bool, feedbackBytes: Int) {
    try await worker.perform {
      var vocabulary = 0, bytes = 0
      var stop: Int32 = 0
      try check(nxrt_workflow_info($0, token, &vocabulary, &stop, &bytes), "Reading workflow information")
      return (vocabulary, stop != 0, bytes)
    }
  }

  public func close() async { await withCheckedContinuation { worker.stop($0) } }
  deinit { worker.stop(nil) }
}
