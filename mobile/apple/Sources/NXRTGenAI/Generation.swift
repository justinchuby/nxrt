import CNXRT
import Foundation
import NXRT

/// A text turn in a complete conversation supplied to a package template.
public struct ChatMessage: Encodable, Sendable, Equatable {
  public enum Role: String, Encodable, Sendable { case system, user, assistant }
  public let role: Role
  public let content: String

  public init(_ role: Role, _ content: String) {
    self.role = role
    self.content = content
  }
}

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

    fileprivate init(_ reason: OgeFinish) {
      switch reason {
      case OGE_FINISH_MAX_TOKENS: self = .maxTokens
      case OGE_FINISH_EOS: self = .eos
      case OGE_FINISH_STOP_SEQUENCE: self = .stopSequence
      case OGE_FINISH_LENGTH: self = .length
      case OGE_FINISH_INDENTATION_LIMIT: self = .indentationLimit
      case OGE_FINISH_PREDICTION_TIME_LIMIT: self = .predictionTimeLimit
      case OGE_FINISH_TOOL_CALLS: self = .toolCalls
      default: self = .other
      }
    }
  }
}

private func failure(_ operation: String) -> NXRTError {
  NXRTError(operation + " failed: " + (oge_last_error().map { String(cString: $0) } ?? "unknown engine error"))
}

/// Directory claims only. Load the verified package before trusting its contents.
public struct PackagePreview: Sendable {
  public let entries: Int
  public let declaredBytes: UInt64
  public let hasManifest: Bool
  public let metadataDocuments: Int

  public init(tail: Data, totalBytes: UInt64) throws {
    var info = OgePackagePreview()
    let ok = tail.withUnsafeBytes { bytes in
      oge_preview_package(bytes.bindMemory(to: UInt8.self).baseAddress, bytes.count, totalBytes, &info)
    }
    guard ok == 1 else { throw failure("Inspecting package directory") }
    entries = info.entries
    declaredBytes = info.declared_bytes
    hasManifest = info.has_manifest != 0
    metadataDocuments = info.metadata_documents
  }
}

/// A text decoder or a managed .nxrtpackage with a default text generation workflow.
public final class GenerationModel: Sendable {
  private let worker = Worker()
  private let gate = Gate()
  private init() {}

  private static func localPath(_ url: URL) throws -> String {
    try Task.checkCancellation()
    let path = url.path(percentEncoded: false)
    guard url.isFileURL, !path.isEmpty, !path.utf8.contains(0) else {
      throw NXRTError("Download the decoder or package first and pass a local URL without NUL bytes.")
    }
    return path
  }

  /// Checks the default managed workflow without binding sessions or testing device support.
  public static func checkTextGeneration(_ url: URL) async throws {
    let path = try localPath(url)
    guard oge_check_text_generation(path) == 1 else { throw failure("Checking text generation") }
    try Task.checkCancellation()
  }

  public static func load(_ url: URL) async throws -> GenerationModel {
    let path = try localPath(url)
    let model = GenerationModel()
    try await model.worker.start(release: { oge_engine_free($0) }) {
      guard let engine = oge_engine_load(path) else { throw failure("Loading " + path) }
      return engine
    }
    return model
  }

  /// Scope one or more turns to a local model. Always await native teardown
  /// before returning the result or propagating an error, including cancellation.
  public static func withModel<Value: Sendable>(
    _ url: URL, isolation: isolated (any Actor)? = #isolation,
    _ body: (GenerationModel) async throws -> Value
  ) async throws -> Value {
    let model = try await load(url)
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

  /// Stream a reply using package.prompt_template. Supply the complete history
  /// on every call. Missing templates fail on first demand.
  public func chat(_ messages: [ChatMessage], maxNewTokens: Int = 128) -> Generation {
    Generation(model: self, prompt: .chat(messages), limit: maxNewTokens)
  }

  /// Cancel outstanding demand and wait asynchronously for owner-thread teardown.
  public func close() async {
    gate.close()
    await withCheckedContinuation { worker.stop($0) }
  }

  deinit {
    gate.close()
    worker.stop(nil)
  }

  fileprivate func start(_ turn: Turn, prompt: Prompt, limit: Int) throws {
    guard limit > 0 else { throw NXRTError("Use a positive maxNewTokens for text generation.") }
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
private final class Gate: @unchecked Sendable {
  private let lock = NSLock()
  private var current: Turn?
  private var closed = false

  func admit(_ turn: Turn) throws {
    try lock.withLock {
      guard !closed else { throw NXRTError("Generation model closed. Load a new model.") }
      if let current, !current.cancelled {
        throw NXRTError("Generation in progress. Finish or cancel the active iterator first.")
      }
      current = turn
    }
  }

  func release(_ turn: Turn) {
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
  fileprivate let model: GenerationModel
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

// One waiter, no event queue. Only the native owner thread waits on this
// condition. It cannot leave the callback until another next() or cancellation.
private final class Turn: @unchecked Sendable {
  private typealias Waiter = CheckedContinuation<GenerationEvent, any Error>
  private let condition = NSCondition()
  private var demand: Waiter?
  private var terminal: Result<GenerationEvent, any Error>?
  private var request: OpaquePointer?
  private var stopped = false
  private var releaseWaiters: [CheckedContinuation<Void, Never>] = []

  var cancelled: Bool { condition.withLock { stopped } }

  func cancel() {
    condition.withLock {
      stopped = true
      if let request { oge_generation_cancel(request) }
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

  private func deliver(_ event: GenerationEvent) -> UInt8 {
    condition.lock()
    defer { condition.unlock() }
    while demand == nil && !stopped { condition.wait() }
    guard !stopped, let waiter = demand else { return 0 }
    demand = nil
    waiter.resume(returning: event)
    while demand == nil && !stopped { condition.wait() }
    return stopped ? 0 : 1
  }

  func run(_ handle: OpaquePointer, prompt: Prompt, limit: Int) throws -> GenerationEvent {
    guard let control = oge_generation_new(handle) else { throw failure("Creating request") }
    defer {
      condition.withLock { request = nil }
      oge_generation_free(control)
    }
    try condition.withLock {
      if stopped { throw CancellationError() }
      request = control
    }
    let context = Unmanaged.passUnretained(self).toOpaque()
    let receive: OgeTokenFn = { context, id, data, count in
      guard let context else { return 0 }
      let turn = Unmanaged<Turn>.fromOpaque(context).takeUnretainedValue()
      let text = String(decoding: UnsafeBufferPointer(start: data, count: count), as: UTF8.self)
      return turn.deliver(.token(id: id, text: text))
    }
    let result: OgeFinish
    switch prompt {
    case .raw(let text):
      result = text.utf8CString.withUnsafeBytes { bytes in
        oge_engine_stream(handle, control, bytes.bindMemory(to: UInt8.self).baseAddress,
                          bytes.count - 1, limit, receive, context)
      }
    case .chat(let messages):
      result = try JSONEncoder().encode(messages).withUnsafeBytes { bytes in
        oge_engine_stream_chat(handle, control, bytes.bindMemory(to: UInt8.self).baseAddress,
                               bytes.count, limit, receive, context)
      }
    }
    switch result {
    case OGE_FINISH_ERROR: throw failure("Generating text")
    case OGE_FINISH_CANCELLED: throw CancellationError()
    default: return .finished(.init(result))
    }
  }
}
