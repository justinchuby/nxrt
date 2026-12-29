import CryptoKit
import Foundation
import NXRT

// This descriptor is part of the signed application. Never decode it from the network.
public struct DigitModel: Decodable, Sendable {
  public let repository, revision, filename, sha256, license, input, output: String
  public let bytes: Int

  public var source: URL {
    URL(string: "https://huggingface.co/\(repository)/resolve/\(revision)/\(filename)")!
  }

  public func file(in directory: URL) -> URL {
    directory.appendingPathComponent(sha256 + ".onnx")
  }

  private func verify(_ data: Data) throws {
    guard data.count == bytes,
          SHA256.hash(data: data).map({ String(format: "%02x", $0) }).joined() == sha256
    else { throw Failure("Invalid size or SHA-256 for \(filename). Download it again.") }
  }

  public func download(to directory: URL) async throws {
    let session = URLSession(configuration: .ephemeral)
    defer { session.invalidateAndCancel() }
    let (stream, response) = try await session.bytes(from: source)
    guard let http = response as? HTTPURLResponse, http.statusCode == 200,
          http.url?.scheme == "https"
    else { throw Failure("Could not retrieve \(filename) from Hugging Face. Check your connection and retry.") }
    var data = Data()
    for try await byte in stream {
      guard data.count < bytes else { throw Failure("Download exceeded \(bytes) bytes. Check the model revision.") }
      data.append(byte)
    }
    try Task.checkCancellation()
    try install(data, in: directory)
  }

  func install(_ data: Data, in directory: URL) throws {
    try verify(data)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    try data.write(to: file(in: directory), options: .atomic)
  }

  public func checkLocal(in directory: URL) throws {
    let handle = try FileHandle(forReadingFrom: file(in: directory))
    defer { try? handle.close() }
    try verify(try handle.read(upToCount: bytes + 1) ?? Data())
  }

  public func classify(_ pixels: [Float], in directory: URL) async throws -> Int {
    try checkLocal(in: directory)
    let session = try await Session.load(file(in: directory))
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
