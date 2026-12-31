#if NXRT_WORKFLOW
import Foundation
import NXRT
import NXRTWorkflow

/// Assemble verified local files with the app's bundled workflow document.
/// Only the Rust runtime interprets the document.
public final class Stage: Sendable {
  public enum Execution: Sendable { case tensors, privateNodes, feedback }

  private enum Executor: Sendable {
    case tensors(TensorModel)
    case workflow(Workflow)
  }

  private let executor: Executor
  public var workflow: Workflow {
    get throws {
      guard case let .workflow(session) = executor else {
        throw NXRTError("This stage has no decoder state. Load a feedback workflow to reset or inspect it.")
      }
      return session
    }
  }
  private let directory: URL

  private init(_ executor: Executor, directory: URL) {
    self.executor = executor
    self.directory = directory
  }

  public static func assemble(_ metadata: URL, files: [(URL, String)]) throws -> URL {
    let fm = FileManager.default
    let directory = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try fm.createDirectory(at: directory, withIntermediateDirectories: false)
    do {
      func install(_ file: URL, _ leaf: String) throws {
        guard !leaf.isEmpty, !leaf.contains("/"), leaf != ".", leaf != ".." else { throw CocoaError(.fileWriteInvalidFileName) }
        let target = directory.appendingPathComponent(leaf)
        do { try fm.linkItem(at: file, to: target) }
        catch { try fm.copyItem(at: file, to: target) }
      }
      try install(metadata, "inference_metadata.json")
      for (file, name) in files { try install(file, name) }
      return directory
    } catch {
      try? fm.removeItem(at: directory)
      throw error
    }
  }

  public static func withModel<T: Sendable>(
    _ name: String, _ graph: URL, maxLoadBytes: Int? = nil,
    admission: ConcurrencyLimiter? = nil, metadataRoot: URL? = nil, sidecar: (URL, String)? = nil,
    _ body: @Sendable (Model) async throws -> T
  ) async throws -> T {
    let directory = try stage(name, graph, metadataRoot, sidecar)
    defer { try? FileManager.default.removeItem(at: directory) }
    let model = try await Model.inspect(directory, maxLoadBytes: maxLoadBytes, admission: admission)
    do {
      let result = try await body(model)
      await model.close()
      return result
    } catch {
      await model.close()
      throw error
    }
  }

  private static func stage(_ name: String, _ graph: URL, _ metadataRoot: URL?,
                            _ externalData: (URL, String)?) throws -> URL {
    guard let root = metadataRoot ?? Bundle.main.url(forResource: "workflows", withExtension: nil),
          !name.contains("/"), name != ".." else {
      throw CocoaError(.fileReadNoSuchFile)
    }
    let metadata = root.appendingPathComponent(name).appendingPathComponent("inference_metadata.json")
    var files = [(graph, graph.pathExtension == "textproto" ? "model.onnx.textproto" : "model.onnx")]
    if let externalData { files.append(externalData) }
    let input = metadata.deletingLastPathComponent().appendingPathComponent("input.onnx.textproto")
    if FileManager.default.fileExists(atPath: input.path) { files.append((input, input.lastPathComponent)) }
    return try assemble(metadata, files: files)
  }

  public static func load(_ name: String, _ graph: URL, maxLoadBytes: Int? = nil,
                          admission: ConcurrencyLimiter? = nil, execution: Stage.Execution = .tensors,
                          externalData: (URL, String)? = nil, metadataRoot: URL? = nil) async throws -> Stage {
    let fm = FileManager.default
    let directory = try stage(name, graph, metadataRoot, externalData)
    do {
      if execution != .tensors {
        let session = try await Workflow.load(directory, feedback: execution == .feedback, maxLoadBytes: maxLoadBytes,
                                              admission: admission)
        return Stage(.workflow(session), directory: directory)
      }
      let model = try await Model.inspect(directory, maxLoadBytes: maxLoadBytes, admission: admission)
      do {
        return Stage(.tensors(try await model.prepareTensors()), directory: directory)
      } catch {
        await model.close()
        throw error
      }
    } catch {
      try? fm.removeItem(at: directory)
      throw error
    }
  }

  public func run(_ inputs: [String: Tensor], outputs: [String]) async throws -> [String: Tensor] {
    switch executor {
    case let .tensors(model): try await model.run(inputs, outputs: outputs)
    case let .workflow(session): try await session.run(inputs, outputs: outputs)
    }
  }

  public func close() async {
    switch executor {
    case let .tensors(model): await model.close()
    case let .workflow(session): await session.close()
    }
    try? FileManager.default.removeItem(at: directory)
  }
}
#endif
