import NXRTHub
import Foundation
import NXRT
#if NXRT_WORKFLOW
import NXRTWorkflow
#endif

// This descriptor is part of the signed application. Never decode it from the network.
public struct DigitModel: Decodable, Sendable {
  private struct Entry: Codable {
    let repository, revision, filename, sha256, license: String
    let bytes: Int
  }

  let artifact: HubArtifact
  private let entry: Entry
  public var repository: String { entry.repository }
  public var revision: String { entry.revision }
  public var filename: String { entry.filename }
  public var license: String { entry.license }
  public var bytes: Int { entry.bytes }
  public var sha256: String { entry.sha256 }
  public var source: URL { artifact.url }

  public init(from decoder: Decoder) throws {
    entry = try Entry(from: decoder)
    artifact = try HubArtifact(descriptor: JSONEncoder().encode(entry), maxBytes: 1024 * 1024)
  }

  public func file(in directory: URL) -> URL { artifact.file(in: directory) }

  public func download(to directory: URL) async throws {
    try await artifact.download(to: directory)
  }

  public func checkLocal(in directory: URL) throws {
    _ = try artifact.open(in: directory)
  }

  #if NXRT_WORKFLOW
  public func classify(_ pixels: [Float], in directory: URL, admission: ConcurrencyLimiter? = nil, metadataRoot: URL? = nil) async throws -> Classification {
    try checkLocal(in: directory)
    return try await Stage.withModel("mnist", file(in: directory), admission: admission, metadataRoot: metadataRoot) { model in
      let classifier = try await model.prepareClassifier()
      let result = try await classifier.classify(Tensor(pixels, shape: [1, 1, 28, 28]))
      guard result.indices.count == 10 else {
        throw Failure("Expected ten digit classes. Check the installed model.")
      }
      return result
    }
  }
  #endif
}

private struct Failure: LocalizedError {
  let errorDescription: String?
  init(_ message: String) { errorDescription = message }
}
