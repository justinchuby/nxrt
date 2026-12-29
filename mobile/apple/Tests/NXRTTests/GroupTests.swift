import CryptoKit
import Foundation
import NXRT
import NXRTHub
import Testing

@Test func externalWeightsOffline() async throws {
  let graph = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
    .appendingPathComponent("../../../native/external.onnx.textproto")
  let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: dir) }
  let weights = dir.appendingPathComponent("transfer")
  try Data([0, 0, 0, 0, 0, 0, 0, 64]).write(to: weights)
  let revision = String(repeating: "a", count: 40)
  var siblings: [[String: Any]] = []
  var descriptor = Data()
  for (name, url) in [("dir/model.onnx.textproto", graph), ("dir/weights/w.bin", weights)] {
    let bytes = try Data(contentsOf: url)
    let hash = SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
    siblings.append(["rfilename": name, "size": bytes.count, "lfs": ["sha256": hash, "size": bytes.count]])
    if url == graph {
      descriptor = try JSONSerialization.data(withJSONObject: [
        "repository": "org/demo", "revision": revision, "filename": name,
        "bytes": bytes.count, "sha256": hash])
    }
  }
  let listing = try JSONSerialization.data(withJSONObject: ["sha": revision, "siblings": siblings])
  let entry = try HubArtifact(descriptor: descriptor, maxBytes: 4096)
  try entry.install(transfer: graph, in: dir)
  let plan = try HubGroup.plan(graph: entry, in: dir, listing: listing, maxBytes: 4096)
  #expect(plan.downloadBytes == 8)
  #expect(plan.additionalPeakBytes == entry.bytes + 16)
  #expect(throws: HubError.self) { try plan.publish(in: dir) }
  try #require(plan.files.first).install(transfer: weights, in: dir)
  _ = try plan.publish(in: dir)
  let url = try HubGroup.open(descriptor: plan.descriptor, in: dir, maxBytes: 4096)
  let session = try await Session.load(url)
  let outputs = try await session.run(["X": Tensor([3], shape: [1])], outputs: ["Y"])
  #expect(try outputs["Y"]?.floats() == [5])
  await session.close()
}

@Test func installedPackageOffline() async throws {
  let archive = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
    .appendingPathComponent("../../../native/external.nxrtpackage")
  let bytes = try Data(contentsOf: archive)
  let digest = SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
  let descriptor = try JSONSerialization.data(withJSONObject: [
    "repository": "org/demo", "revision": String(repeating: "a", count: 40),
    "filename": "nested/model.nxrtpackage", "bytes": bytes.count, "sha256": digest])
  let pin = try HubArtifact(descriptor: descriptor, maxBytes: 4096)
  let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
  try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
  defer { try? FileManager.default.removeItem(at: dir) }
  try pin.install(transfer: archive, in: dir)
  let reopened = try HubArtifact(descriptor: descriptor, maxBytes: 4096).open(in: dir)
  #expect(reopened.lastPathComponent == digest + ".nxrtpackage")
  let session = try await Session.load(reopened)
  let outputs = try await session.run(["X": Tensor([3], shape: [1])], outputs: ["Y"])
  await session.close()
  #expect(try outputs["Y"]?.floats() == [5])
}
