import Foundation
import NXRT
import NXRTGenAI
import NXRTWorkflow
import Testing

private func loadDecoder() async throws -> GenerationModel {
  let file = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
  let local = file.appendingPathComponent("../../../../tests/fixtures/tiny-llm")
  let staged = file.appendingPathComponent("../../../native/tiny-llm")
  return try await GenerationModel.load(FileManager.default.fileExists(atPath: staged.path) ? staged : local)
}

private func collect(_ sequence: Generation) async throws -> [GenerationEvent] {
  var events: [GenerationEvent] = []
  for try await event in sequence { events.append(event) }
  return events
}

@Test(.timeLimit(.minutes(1)))
func independentTurnsAndBackpressure() async throws {
  let model = try await loadDecoder()
  await #expect(throws: NXRTError.self) { try await collect(model.chat([.init(.user, "hello")])) }
  let sequence = model.generate("a", maxNewTokens: 3)
  let first = sequence.makeAsyncIterator()
  let initial = try await first.next()
  try await Task.sleep(for: .milliseconds(20))
  await #expect(throws: NXRTError.self) { try await collect(sequence) }
  first.cancel()
  await #expect(throws: CancellationError.self) { try await first.next() }
  let output = try await collect(sequence)
  #expect(output.count == 4)
  #expect(output.first == initial)
  #expect(output.last == .finished(.maxTokens))
  for try await _ in sequence { break }
  let repeated = try await collect(sequence)
  #expect(repeated == output)
  await model.close()
}

@Test(.timeLimit(.minutes(1)))
func concurrentCloseUnblocksSuspendedProducer() async throws {
  let model = try await loadDecoder()
  let turn = model.generate("a", maxNewTokens: 3).makeAsyncIterator()
  _ = try await turn.next()
  async let close1: Void = model.close()
  async let close2: Void = model.close()
  _ = await (close1, close2)
  await #expect(throws: CancellationError.self) { try await turn.next() }
  await #expect(throws: NXRTError.self) { try await collect(model.generate("a")) }
}

@Test(.timeLimit(.minutes(1)))
func invalidRequestAndTaskCancellationKeepModelUsable() async throws {
  let model = try await loadDecoder()
  await #expect(throws: NXRTError.self) { try await collect(model.generate("a", maxNewTokens: 0)) }
  let task = Task {
    let turn = model.generate("a", maxNewTokens: 3).makeAsyncIterator()
    _ = try await turn.next()
    withUnsafeCurrentTask { $0?.cancel() }
    _ = try await turn.next()
  }
  await #expect(throws: CancellationError.self) { try await task.value }
  let output = try await collect(model.generate("a", maxNewTokens: 1))
  #expect(output.last == .finished(.maxTokens))
  await model.close()
}

@Test(.timeLimit(.minutes(1)))
func managedArchiveCancellationAndEOS() async throws {
  let package = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
    .appendingPathComponent("../../../native/generation.nxrtpackage")
  for (file, graph) in [(package, false), (package.deletingLastPathComponent().appendingPathComponent("external.nxrtpackage"), true)] {
    let bytes = try Data(contentsOf: file)
    let preview = try PackagePreview(tail: bytes, totalBytes: UInt64(bytes.count))
    #expect(preview.hasManifest == graph)
    #expect(preview.metadataDocuments == (graph ? 0 : 1))
    #expect(preview.declaredBytes > 0)
    #expect(throws: NXRTError.self) { try PackagePreview(tail: bytes, totalBytes: UInt64(bytes.count + 1)) }
  }
  try await GenerationModel.checkTextGeneration(package)
  await #expect(throws: NXRTError.self) {
    try await GenerationModel.checkTextGeneration(package.deletingLastPathComponent().appendingPathComponent("external.nxrtpackage"))
  }
  let model = try await GenerationModel.load(package)
  await #expect(throws: NXRTError.self) { try await collect(model.chat([])) }
  let sequence = model.chat([.init(.user, "hello")], maxNewTokens: 3)
  let turn = sequence.makeAsyncIterator()
  let reply = try await turn.next()
  #expect(reply == .token(id: 4, text: "reply"))
  turn.cancel()
  await #expect(throws: CancellationError.self) { try await turn.next() }
  let output = try await collect(sequence)
  let raw = try await collect(model.generate("user hello assistant", maxNewTokens: 3))
  #expect(raw == output)
  let history = [ChatMessage(.user, "hello"), .init(.assistant, "reply"), .init(.user, "hello")]
  // This fixture has an exact [1, 3] prompt contract. A second turn
  // exceeds it and must not be silently truncated to the last message.
  await #expect(throws: NXRTError.self) { try await collect(model.chat(history, maxNewTokens: 3)) }
  let retried = try await collect(sequence)
  #expect(retried == output)
  #expect(output == [.token(id: 4, text: "reply"), .token(id: 5, text: ""), .finished(.eos)])
  await model.close()
}

@Test(.timeLimit(.minutes(1)))
@MainActor
func scopedCancellationAndFailure() async throws {
  let package = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
    .appendingPathComponent("../../../native/generation.nxrtpackage")
  let prompt = "user hello assistant"
  var held: GenerationModel?
  enum ConsumerFailure: Error { case stop }
  do {
    try await GenerationModel.withModel(package) { model in
      held = model
      let sequence = model.generate(prompt)
      let first = sequence.makeAsyncIterator()
      _ = try await first.next()
      let cancelled = sequence.makeAsyncIterator()
      cancelled.cancel()
      do {
        _ = try await cancelled.next()
        Issue.record("Cancelled iterator started")
      } catch is CancellationError {}
      let token = try await first.next()
      #expect(token == .token(id: 5, text: ""))
      throw ConsumerFailure.stop
    }
    Issue.record("Consumer error swallowed")
  } catch ConsumerFailure.stop {}
  let closed = try #require(held)
  await #expect(throws: NXRTError.self) { try await collect(closed.generate(prompt)) }
  let events = try await GenerationModel.withModel(package) { model in
    try await collect(model.generate(prompt))
  }
  #expect(events.last == .finished(.eos))
}

@Test(.timeLimit(.minutes(1)))
func fullHistoryChangesTheNextReply() async throws {
  let package = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
    .appendingPathComponent("../../../native/chat.nxrtpackage")
  try await GenerationModel.withModel(package) { model in
    let first = ChatMessage(.user, "hello")
    let next = ChatMessage(.user, "hello hello")
    let reply = GenerationEvent.token(id: 4, text: "reply")
    let expected: [GenerationEvent] = [reply, .token(id: 5, text: ""), .finished(.eos)]
    let initial = try await collect(model.chat([first], maxNewTokens: 4))
    #expect(initial == expected)
    let turn = try await collect(model.chat([first, .init(.assistant, "reply"), next], maxNewTokens: 4))
    #expect(turn == expected)
    let fresh = try await collect(model.chat([next], maxNewTokens: 4))
    #expect(fresh == [reply, .token(id: 4, text: " reply"), .token(id: 5, text: ""), .finished(.eos)])
  }
}

@Test(.timeLimit(.minutes(1)))
func cancelAndWaitAllowsImmediateReuse() async throws {
  let model = try await loadDecoder()
  let sequence = model.generate("a", maxNewTokens: 4)
  let baseline = try await collect(sequence)
  for count in [0, 1, 2, 3] {
    let iterator = sequence.makeAsyncIterator()
    for expected in baseline.prefix(count) {
      let next = try await iterator.next()
      #expect(next == expected)
    }
    await iterator.cancelAndWait()
    await iterator.cancelAndWait()
    await #expect(throws: CancellationError.self) { try await iterator.next() }
    let retry = try await collect(sequence)
    #expect(retry == baseline)
  }
  await model.close()
}
