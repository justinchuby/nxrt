import NXRTHub
import Foundation
import NXRT

// This descriptor is part of the signed application. Never decode it from the network.
public struct DigitModel: Decodable, Sendable {
  private struct Entry: Codable {
    let repository, revision, filename, sha256, license, input, output: String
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
  public var input: String { entry.input }
  public var output: String { entry.output }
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

  public func classify(_ pixels: [Float], in directory: URL, admission: HostAdmission? = nil) async throws -> Int {
    try checkLocal(in: directory)
    let session = try await Session.load(file(in: directory), admission: admission)
    let result: [String: Tensor]
    do {
      result = try await session.run([input: Tensor(pixels, shape: [1, 1, 28, 28])], outputs: [output])
    } catch {
      await session.close()
      throw error
    }
    await session.close()
    guard let logits = result[output], logits.shape == [1, 10] else {
      throw Failure("Expected \(output) with shape [1, 10]. Check the installed model.")
    }
    let scores = try logits.floats()
    guard scores.count == 10, scores.allSatisfy(\.isFinite),
          let best = scores.indices.max(by: { scores[$0] < scores[$1] }) else {
      throw Failure("Invalid digit scores. Check the input and retry.")
    }
    return best
  }
}

private struct Failure: LocalizedError {
  let errorDescription: String?
  init(_ message: String) { errorDescription = message }
}
