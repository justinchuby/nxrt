import CNXRT
import Foundation
import NXRT

fileprivate enum Prompt: Sendable {
  case raw(String)
  case chat([ChatMessage])
}

/// The final successful event reports why the engine stopped. Failures and
/// cancellation throw instead. Empty UTF-8 deltas still carry a token ID.
public enum GenerationEvent: Sendable, Equatable {
  case token(id: UInt32, text: String)
  case finished(FinishReason)

  public enum FinishReason: Sendable {
    case maxTokens, eos, stopSequence, length, indentationLimit, predictionTimeLimit, toolCalls, other

    fileprivate init(_ reason: NxrtFinish) {
      switch reason {
      case NXRT_FINISH_MAX_TOKENS: self = .maxTokens
      case NXRT_FINISH_EOS: self = .eos
      case NXRT_FINISH_STOP_SEQUENCE: self = .stopSequence
      case NXRT_FINISH_LENGTH: self = .length
      case NXRT_FINISH_INDENTATION_LIMIT: self = .indentationLimit
      case NXRT_FINISH_PREDICTION_TIME_LIMIT: self = .predictionTimeLimit
      case NXRT_FINISH_TOOL_CALLS: self = .toolCalls
      default: self = .other
      }
    }
  }
}

extension Model {
  /// Bind a decoder directory or the default generation entry of a package.
  /// For V3, use a named token stream if multiple generation views are available.
  public static func openDecoder(_ url: URL) async throws -> Model {
    try Task.checkCancellation()
    let path = url.path(percentEncoded: false)
    guard url.isFileURL, !path.isEmpty, !path.utf8.contains(0) else {
      throw NXRTError("Provide a local decoder URL without NUL bytes.")
    }
    let worker = Worker()
    try await worker.start(release: { nxrt_release_workflow_model($0) }) {
      var handle: OpaquePointer?
      try check(nxrt_open_decoder(path, &handle), "Opening decoder")
      guard let handle else { throw NXRTError("Missing decoder handle.") }
      return handle
    }
    return try await describe(worker, decoder: true)
  }

  /// Scope one or more turns to a local model. Always await native teardown
  /// before returning the result or propagating an error, including cancellation.
  public static func withDecoder<Value: Sendable>(
    _ url: URL, isolation: isolated (any Actor)? = #isolation,
    _ body: (Model) async throws -> Value
  ) async throws -> Value {
    let model = try await openDecoder(url)
    do {
      let value = try await body(model)
      await model.close()
      return value
    } catch {
      await model.close()
      throw error
    }
  }

  /// Cold sequence. Each iterator starts an independent turn at its first next().
  /// Finish or cancel the current iterator before starting another on this model.
  public func generate(_ prompt: String, maxNewTokens: Int = 128) -> Generation {
    Generation(model: self, prompt: .raw(prompt), limit: maxNewTokens)
  }

  /// Stream a reply using the package chat template. Supply the complete history
  /// on every call. Missing templates fail on first demand.
  public func chat(_ messages: [ChatMessage], maxNewTokens: Int = 128) -> Generation {
    Generation(model: self, prompt: .chat(messages), limit: maxNewTokens)
  }

  fileprivate func start(_ turn: Turn, prompt: Prompt, limit: Int) throws {
    guard limit > 0 else { throw NXRTError("Use a positive maxNewTokens for text generation.") }
    guard let gate = decoderGate else { throw NXRTError("Open a decoder before generating text.") }
    try gate.admit(turn)
    do {
      try worker.submit { [gate] handle in
        let outcome = Result { try turn.run(handle, prompt: prompt, limit: limit) }
        gate.release(turn)
        turn.finish(outcome)
      }
    } catch {
      gate.release(turn)
      throw error
    }
  }
}

// Serialize admission against close. Never hold this lock across native work.
final class DecoderGate: @unchecked Sendable {
  private let lock = NSLock()
  private var current: Turn?
  private var closed = false

  fileprivate func admit(_ turn: Turn) throws {
    try lock.withLock {
      guard !closed else { throw NXRTError("Generation model closed. Load a new model.") }
      if let current, !current.cancelled {
        throw NXRTError("Generation in progress. Finish or cancel the active iterator first.")
      }
      current = turn
    }
  }

  fileprivate func release(_ turn: Turn) {
    lock.withLock { if current === turn { current = nil } }
  }

  func close() {
    let turn = lock.withLock {
      closed = true
      return current
    }
    turn?.cancel()
  }
}

public struct Generation: AsyncSequence, Sendable {
  public typealias Element = GenerationEvent
  fileprivate let model: Model
  fileprivate let prompt: Prompt
  fileprivate let limit: Int

  public func makeAsyncIterator() -> Iterator { Iterator(self) }

  /// Drop the iterator or call cancel() to release a paused producer.
  public final class Iterator: AsyncIteratorProtocol {
    private let sequence: Generation
    private let turn = Turn()
    private var started = false
    private var ended = false

    fileprivate init(_ sequence: Generation) { self.sequence = sequence }

    public func next() async throws -> GenerationEvent? {
      guard !ended else { return nil }
      do {
        try Task.checkCancellation()
        if !started {
          if turn.cancelled { throw CancellationError() }
          try sequence.model.start(turn, prompt: sequence.prompt, limit: sequence.limit)
          started = true
        }
        let event = try await turn.next()
        if case .finished = event { ended = true }
        return event
      } catch {
        ended = true
        await cancelAndWait()
        throw error
      }
    }

    /// Request cancellation without waiting for an in-flight native call.
    public func cancel() { turn.cancel() }

    /// Stop this turn and wait for its request to be freed on the owner thread.
    /// The model stays open. Calling this before first demand starts no work.
    public func cancelAndWait() async {
      turn.cancel()
      if started { await turn.waitForRelease() }
    }

    deinit { cancel() }
  }
}

// The worker reads one native event per demand. Rust owns queue credit and
// cancellation. Never hold the condition across a blocking stream read.
private final class Turn: @unchecked Sendable {
  private typealias Waiter = CheckedContinuation<GenerationEvent, any Error>
  private let condition = NSCondition()
  private var demand: Waiter?
  private var terminal: Result<GenerationEvent, any Error>?
  private var request: StreamRun?
  private var stopped = false
  private var releaseWaiters: [CheckedContinuation<Void, Never>] = []

  var cancelled: Bool { condition.withLock { stopped } }

  func cancel() {
    condition.withLock {
      stopped = true
      request?.cancel()
      condition.signal()
    }
  }

  func next() async throws -> GenerationEvent {
    let event = try await withTaskCancellationHandler {
      try await withCheckedThrowingContinuation { (reply: Waiter) in
        condition.withLock {
          if stopped {
            reply.resume(throwing: CancellationError())
          } else if let terminal {
            reply.resume(with: terminal)
          } else if demand != nil {
            reply.resume(throwing: NXRTError("Await the previous next() before requesting a token."))
          } else {
            demand = reply
            condition.signal()
          }
        }
      }
    } onCancel: {
      self.cancel()
    }
    try Task.checkCancellation()
    return event
  }

  func waitForRelease() async {
    await withCheckedContinuation { waiter in
      condition.withLock {
        if terminal != nil { waiter.resume() }
        else { releaseWaiters.append(waiter) }
      }
    }
  }

  // Called only after the native request is freed and the model gate released.
  func finish(_ result: Result<GenerationEvent, any Error>) {
    condition.withLock {
      let outcome = stopped ? .failure(CancellationError()) : result
      terminal = outcome
      demand?.resume(with: outcome)
      demand = nil
      for waiter in releaseWaiters { waiter.resume() }
      releaseWaiters.removeAll()
    }
  }

  func run(_ handle: OpaquePointer, prompt: Prompt, limit: Int) throws -> GenerationEvent {
    let input: Data
    let chat: Int32
    switch prompt {
    case .raw(let text): input = Data(text.utf8); chat = 0
    case .chat(let messages): input = try JSONEncoder().encode(messages); chat = 1
    }
    var stream: OpaquePointer?
    try input.withUnsafeBytes { bytes in
      try check(nxrt_start_decoder(handle, bytes.bindMemory(to: UInt8.self).baseAddress,
                                   bytes.count, chat, limit, 1, 1 << 20, &stream), "Starting decoder")
    }
    let reader = try StreamRun(handle: stream)
    defer {
      condition.withLock { request = nil }
      reader.close()
    }
    condition.withLock { request = reader }
    while true {
      try condition.withLock {
        while demand == nil && !stopped { condition.wait() }
        if stopped { throw CancellationError() }
      }
      guard let event = try reader.nextStep(operation: 4, terminal: {
        GenerationEvent.finished(.init($0))
      }, project: { .token(id: $1.token, text: $0) }) else {
        throw NXRTError("Decoder ended without a finish reason.")
      }
      if case .finished = event { return event }
      try condition.withLock {
        guard !stopped else { throw CancellationError() }
        demand?.resume(returning: event)
        demand = nil
      }
    }
  }
}
