import Foundation
import NXRT
import NXRTWorkflow
import Testing

private func loadDecoder() async throws -> Model {
  let file = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
  let local = file.appendingPathComponent("../../../../tests/fixtures/tiny-llm")
  let staged = file.appendingPathComponent("../../../native/tiny-llm")
  return try await Model.openDecoder(FileManager.default.fileExists(atPath: staged.path) ? staged : local)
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
  try await Model.checkTextGeneration(package)
  await #expect(throws: NXRTError.self) {
    try await Model.checkTextGeneration(package.deletingLastPathComponent().appendingPathComponent("external.nxrtpackage"))
  }
  let model = try await Model.openDecoder(package)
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
  // This fixture admits six consumed rows. A second turn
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
  var held: Model?
  enum ConsumerFailure: Error { case stop }
  do {
    try await Model.withDecoder(package) { model in
      held = model
      let sequence = model.generate(prompt, maxNewTokens: 4)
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
  let events = try await Model.withDecoder(package) { model in
    try await collect(model.generate(prompt, maxNewTokens: 4))
  }
  #expect(events.last == .finished(.eos))
}

@Test(.timeLimit(.minutes(1)))
func fullHistoryChangesTheNextReply() async throws {
  let package = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
    .appendingPathComponent("../../../native/chat.nxrtpackage")
  try await Model.withDecoder(package) { model in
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

@Test(.timeLimit(.minutes(1)))
@MainActor
func inspectedScopeDrainsBeforeReturning() async throws {
  let package = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
    .appendingPathComponent("../../../native/chat.nxrtpackage")
  let prompt = "user hello assistant"
  let limiter = try ConcurrencyLimiter(limit: 1)
  enum ConsumerError: Error { case stop }
  var held: TensorModel?

  func checkReleased() async throws {
    guard let program = held else {
      Issue.record("Model was never prepared")
      return
    }
    do {
      try await program.withTokens(prompt, interface: "reply", maxPromptTokens: 3, maxNewTokens: 2) { _ in }
      Issue.record("Prepared program survived the model scope")
    } catch let error as NXRTError {
      #expect(error.message.contains("closed"))
    }
    held = nil
  }

  do {
    try await Model.withInspected(package, admission: limiter) { model in
      held = try await model.prepareTensors()
      throw ConsumerError.stop
    }
    Issue.record("Lost the original consumer error")
  } catch ConsumerError.stop {}
  try await checkReleased()

  let cancelled = Task {
    try await Model.withInspected(package, admission: limiter) { model in
      let program = try await model.prepareTensors()
      held = program
      try await program.withTokens(prompt, interface: "reply", maxPromptTokens: 3, maxNewTokens: 2) { events in
        for try await _ in events {
          withUnsafeCurrentTask { $0?.cancel() }
          try Task.checkCancellation()
        }
      }
    }
  }
  await #expect(throws: CancellationError.self) { try await cancelled.value }
  try await checkReleased()

  let tokens = try await Model.withInspected(package, maxLoadBytes: 1 << 20, admission: limiter) { model in
    let program = try await model.prepareTensors()
    held = program
    return try await program.withTokens(prompt, interface: "reply", maxPromptTokens: 3, maxNewTokens: 2) { events in
      var ids: [UInt32] = []
      for try await event in events { ids.append(event.token) }
      return ids
    }
  }
  #expect(tokens == [4, 5])
  try await checkReleased()
}

@Test
func inspectedScopeHonorsDisabledDrivers() async throws {
  let package = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
    .appendingPathComponent("../../../native/chat.nxrtpackage")
  let driver = "pkg.nxrt.text.generate@1"
  try await Model.withInspected(package, disabledDrivers: [driver]) { model in
    #expect(model.generationChoices.isEmpty)
    let view = try #require(model.descriptors.compactMap { $0.generation["reply"] }.first)
    #expect(view.status == "unavailable")
    #expect(view.reason?.contains(driver) == true)
  }
}
