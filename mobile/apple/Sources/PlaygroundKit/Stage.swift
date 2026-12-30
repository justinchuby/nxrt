#if NXRT_WORKFLOW
import Foundation
import NXRT
import NXRTGenAI

/// Assemble verified local files with the app's bundled workflow document.
/// Only the Rust runtime interprets the document.
public final class Stage: Sendable {
  public let workflow: Workflow
  private let directory: URL

  private init(_ workflow: Workflow, directory: URL) {
    self.workflow = workflow
    self.directory = directory
  }

  public static func load(_ name: String, _ graph: URL, maxLoadBytes: Int? = nil,
                          admission: HostAdmission? = nil, feedback: Bool = false,
                          externalData: (URL, String)? = nil, metadataRoot: URL? = nil) async throws -> Stage {
    let fm = FileManager.default
    guard let root = metadataRoot ?? Bundle.main.url(forResource: "workflows", withExtension: nil),
          !name.contains("/"), name != ".." else {
      throw CocoaError(.fileReadNoSuchFile)
    }
    let directory = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try fm.createDirectory(at: directory, withIntermediateDirectories: false)
    do {
      func install(_ file: URL, _ leaf: String) throws {
        guard !leaf.isEmpty, !leaf.contains("/"), leaf != ".", leaf != ".." else { throw CocoaError(.fileWriteInvalidFileName) }
        let target = directory.appendingPathComponent(leaf)
        do { try fm.linkItem(at: file, to: target) }
        catch { try fm.copyItem(at: file, to: target) }
      }
      try install(root.appendingPathComponent(name).appendingPathComponent("inference_metadata.json"),
                  "inference_metadata.json")
      try install(graph, graph.pathExtension == "textproto" ? "model.onnx.textproto" : "model.onnx")
      if let externalData { try install(externalData.0, externalData.1) }
      return Stage(try await Workflow.load(directory, feedback: feedback, maxLoadBytes: maxLoadBytes,
                                           admission: admission), directory: directory)
    } catch {
      try? fm.removeItem(at: directory)
      throw error
    }
  }

  public func run(_ inputs: [String: Tensor], outputs: [String]) async throws -> [String: Tensor] {
    try await workflow.run(inputs, outputs: outputs)
  }

  public func close() async {
    await workflow.close()
    try? FileManager.default.removeItem(at: directory)
  }
}
#endif
