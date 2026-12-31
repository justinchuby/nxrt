import CNXRT
import Foundation
import NXRT

public struct SpeechCapability: Sendable, Decodable {
  public let sampleRate: UInt32
  public let windowSamples: Int
  public let overlapSamples: Int
  public let languages: [String]
  public let modes: [String]
  public let defaultMode: String

  private enum CodingKeys: String, CodingKey {
    case sampleRate = "sample_rate"
    case windowSamples = "window_samples"
    case overlapSamples = "overlap_samples"
    case languages, modes
    case defaultMode = "default_mode"
  }
}

public struct StreamMetrics: Sendable {
  public struct Queue: Sendable {
    public let peakItems, peakBytes: Int
    public let accepted, blockedAttempts: UInt64
  }
  public let input, output: Queue
  public let firstPublicationNs, cancellationToOutcomeNs: Int64?

  fileprivate init(_ m: NxrtStreamMetrics) {
    input = Queue(peakItems: m.input_peak_items, peakBytes: m.input_peak_bytes,
                  accepted: m.input_accepted, blockedAttempts: m.input_blocked)
    output = Queue(peakItems: m.output_peak_items, peakBytes: m.output_peak_bytes,
                   accepted: m.output_accepted, blockedAttempts: m.output_blocked)
    firstPublicationNs = m.first_publication_ns < 0 ? nil : m.first_publication_ns
    cancellationToOutcomeNs = m.cancellation_to_outcome_ns < 0 ? nil : m.cancellation_to_outcome_ns
  }
}

public struct CaptionWindow: Sendable, Equatable {
  public struct Unit: Sendable, Equatable {
    public let text: String
    public let samples: Range<UInt64>
  }
  public enum Stop: Int32, Sendable { case end = 1, noSpeech, length }
  public let transcript: String
  public let context: Range<UInt64>
  public let coverage: Range<UInt64>
  public let sampleRate: UInt32
  public let stop: Stop
  public let units: [Unit]?

  fileprivate init(_ caption: OpaquePointer) throws {
    var info = NxrtCaptionInfo()
    try check(nxrt_caption_info(caption, &info), "Reading caption")
    guard let reason = Stop(rawValue: info.stop) else { throw NXRTError("Unknown speech stop code.") }
    stop = reason
    transcript = String(decoding: UnsafeBufferPointer(start: info.text, count: info.text_len), as: UTF8.self)
    context = info.context_start..<info.end
    coverage = info.coverage_start..<info.end
    sampleRate = info.sample_rate
    units = info.has_timing == 0 ? nil : try (0..<info.units).map { index in
      var start: UInt64 = 0, end: UInt64 = 0, size = 0
      var bytes: UnsafePointer<UInt8>?
      try check(nxrt_caption_unit(caption, index, &start, &end, &bytes, &size), "Reading aligned unit")
      return Unit(text: String(decoding: UnsafeBufferPointer(start: bytes, count: size), as: UTF8.self),
                  samples: start..<end)
    }
  }
}

extension Model {
  public func prepareSpeech() async throws -> SpeechModel {
    try await worker.perform { try check(nxrt_prepare_speech($0), "Preparing speech") }
    return SpeechModel(model: self)
  }
}

public struct SpeechModel: Sendable {
  fileprivate let model: Model
  public struct Options: Sendable {
    public var sampleRate: UInt32
    public var origin: UInt64 = 0
    public var language: String?
    public var mode: String?
    public var timing = false
    public var resample = false
    public var maxWindowSamples: Int
    public var queueItems = 2
    public var inputBytes = 1024 * 1024
    public var outputBytes = 1024 * 1024

    public init(sampleRate: UInt32, maxWindowSamples: Int) {
      self.sampleRate = sampleRate
      self.maxWindowSamples = maxWindowSamples
    }
  }

  /// One scoped reader. Feed contiguous mono PCM at the declared rate.
  /// Each transcript includes the full window context, possibly overlapping.
  public func withCaptions<Source: AsyncSequence & Sendable, T: Sendable>(
    _ source: Source, options: Options,
    onMetrics: (@Sendable (StreamMetrics) -> Void)? = nil,
    _ body: @Sendable @escaping (StreamEvents<CaptionWindow>) async throws -> T
  ) async throws -> T where Source.Element == [Float] {
    let run = try await model.worker.perform { try StreamRun($0, options) }
    return try await run.scope(onMetrics, produce: {
      var offset = options.origin
      for try await samples in source {
        try Task.checkCancellation()
        let (end, overflow) = offset.addingReportingOverflow(UInt64(samples.count))
        guard !overflow else { throw NXRTError("PCM sample position overflow.") }
        let start = offset
        let accepted = try await blocking { try run.send(samples, at: start) }
        if !accepted { return }
        offset = end
      }
    }, read: { try run.next() }, body)
  }
}

extension Model {
  public func prepareTensorStream(entry: String? = nil) async throws -> TensorStreamModel {
    guard entry?.utf8.contains(0) != true else { throw NXRTError("Remove NUL from the entry key.") }
    try await worker.perform {
      try check(nxrt_prepare_tensor_stream($0, entry), "Preparing tensor stream")
    }
    return TensorStreamModel(model: self)
  }
}

public struct TensorStreamModel: Sendable {
  fileprivate let model: Model

  /// Each input is an independent call. Returning early cancels the producer.
  public func withOutputs<Source: AsyncSequence & Sendable, T: Sendable>(
    _ source: Source, input: String, output: String, inputBytes: Int, outputBytes: Int,
    queueItems: Int = 2, onMetrics: (@Sendable (StreamMetrics) -> Void)? = nil,
    _ body: @Sendable @escaping (StreamEvents<Tensor>) async throws -> T
  ) async throws -> T where Source.Element == Tensor {
    guard inputBytes > 0, outputBytes > 0, queueItems > 0,
          !input.utf8.contains(0), !output.utf8.contains(0) else {
      throw NXRTError("Supply positive stream limits and port names without NUL.")
    }
    let run = try await model.worker.perform { handle in
      var limits = NxrtStreamLimits(input_items: queueItems, input_bytes: inputBytes,
                                    output_items: queueItems, output_bytes: outputBytes)
      var stream: OpaquePointer?
      try check(nxrt_start_tensor_stream(handle, input, output, &limits, &stream), "Starting tensor stream")
      return try StreamRun(handle: stream)
    }
    return try await run.scope(onMetrics, produce: {
      for try await tensor in source {
        try Task.checkCancellation()
        let accepted = try await blocking { try run.send(tensor) }
        if !accepted { return }
      }
    }, read: { try run.nextTensor() }, body)
  }

  public func close() async { await model.close() }
}

private extension StreamRun {
  func scope<Element: Sendable, T: Sendable>(
    _ onMetrics: (@Sendable (StreamMetrics) -> Void)?,
    produce: @escaping @Sendable () async throws -> Void,
    read: @escaping @Sendable () throws -> Element?,
    _ body: @Sendable @escaping (StreamEvents<Element>) async throws -> T
  ) async throws -> T {
    let run = self
    defer {
      if let onMetrics, let metrics = try? run.metrics() { onMetrics(metrics) }
    }
    return try await withTaskCancellationHandler {
      do {
        let result = try await withThrowingTaskGroup(of: T?.self, returning: T.self) { group in
          group.addTask {
            do {
              try await produce()
              try run.finish()
              return nil
            } catch {
              run.cancel()
              throw error
            }
          }
          group.addTask {
            defer { run.cancel() }
            return .some(try await body(StreamEvents(read: read)))
          }
          defer { group.cancelAll() }
          while let completed = try await group.next() {
            if let result = completed { return result }
          }
          throw CancellationError()
        }
        await run.shutdown()
        try Task.checkCancellation()
        return result
      } catch {
        await run.shutdown()
        throw error
      }
    } onCancel: { run.cancel() }
  }
}

public struct StreamEvents<Element: Sendable>: AsyncSequence, Sendable {
  fileprivate let read: @Sendable () throws -> Element?
  public struct AsyncIterator: AsyncIteratorProtocol {
    fileprivate let read: @Sendable () throws -> Element?
    public mutating func next() async throws -> Element? {
      try Task.checkCancellation()
      return try await blocking(read)
    }
  }
  public func makeAsyncIterator() -> AsyncIterator { AsyncIterator(read: read) }
}

// Never park Swift's cooperative executor in a native readiness wait.
private func blocking<T: Sendable>(_ work: @escaping @Sendable () throws -> T) async throws -> T {
  try await withCheckedThrowingContinuation { reply in
    DispatchQueue.global(qos: .userInitiated).async { reply.resume(with: Result(catching: work)) }
  }
}

private final class StreamRun: @unchecked Sendable {
  private let run: OpaquePointer
  private let producer: OpaquePointer
  private let consumer: OpaquePointer
  private let readLock = NSLock()
  private var closed = false

  convenience init(_ model: OpaquePointer, _ options: SpeechModel.Options) throws {
    guard options.queueItems > 0, options.maxWindowSamples > 0, options.inputBytes > 0,
          options.outputBytes > 0, options.language?.utf8.contains(0) != true,
          options.mode?.utf8.contains(0) != true else {
      throw NXRTError("Choose positive speech limits and remove NUL from language and mode.")
    }
    var handle: OpaquePointer?
    func start(_ language: UnsafePointer<CChar>?, _ mode: UnsafePointer<CChar>?) throws {
      var config = NxrtSpeechOptions(origin: options.origin, sample_rate: options.sampleRate,
        language: language, mode: mode, timing: options.timing ? 1 : 0, resample: options.resample ? 1 : 0,
        max_window_samples: options.maxWindowSamples, input_items: options.queueItems,
        input_bytes: options.inputBytes, output_items: options.queueItems, output_bytes: options.outputBytes)
      try check(nxrt_start_speech(model, &config, &handle), "Starting speech")
    }
    try (options.language ?? "").withCString { lang in
      try (options.mode ?? "").withCString { mode in
        try start(options.language == nil ? nil : lang, options.mode == nil ? nil : mode)
      }
    }
    try self.init(handle: handle)
  }

  init(handle: OpaquePointer?) throws {
    var sender: OpaquePointer?, reader: OpaquePointer?
    do {
      try check(nxrt_stream_waiter(handle, &sender), "Creating input waiter")
      try check(nxrt_stream_waiter(handle, &reader), "Creating output waiter")
      guard let handle, let sender, let reader else { throw NXRTError("Missing stream endpoints.") }
      run = handle
      producer = sender
      consumer = reader
    } catch {
      nxrt_release_stream_waiter(sender)
      nxrt_release_stream_waiter(reader)
      nxrt_release_stream_run(handle)
      throw error
    }
  }

  func send(_ samples: [Float], at offset: UInt64) throws -> Bool {
    while true {
      var status: Int32 = 0
      try check(nxrt_speech_send(run, offset, samples, samples.count, &status), "Sending PCM")
      if status != 0 { return status == 1 }
      try check(nxrt_stream_wait(producer), "Waiting for input credit")
    }
  }

  func finish() throws { try check(nxrt_stream_finish(run), "Finishing stream input") }

  func send(_ tensor: Tensor) throws -> Bool {
    let value = try tensor.makeValue("stream input")
    defer { nxrt_release_value(value) }
    while true {
      var status: Int32 = 0
      try check(nxrt_stream_send_tensor(run, value, &status), "Sending tensor")
      if status != 0 { return status == 1 }
      try check(nxrt_stream_wait(producer), "Waiting for input credit")
    }
  }

  func nextTensor() throws -> Tensor? {
    guard readLock.try() else { throw NXRTError("Use one tensor reader at a time.") }
    defer { readLock.unlock() }
    if closed { return nil }
    while true {
      var status: Int32 = 0
      var value: OpaquePointer?
      try check(nxrt_stream_next_tensor(run, &value, &status), "Reading tensor stream")
      if let value {
        defer { nxrt_release_value(value) }
        return try Tensor(copying: value, name: "stream output")
      }
      if status == 3 { throw CancellationError() }
      if status != 0 { return nil }
      try check(nxrt_stream_wait(consumer), "Waiting for tensor output")
    }
  }

  func next() throws -> CaptionWindow? {
    guard readLock.try() else { throw NXRTError("Use one caption reader at a time.") }
    defer { readLock.unlock() }
    if closed { return nil }
    while true {
      var status: Int32 = 0
      var event: OpaquePointer?
      try check(nxrt_speech_next(run, &event, &status), "Reading speech")
      if let event {
        defer { nxrt_release_caption(event) }
        return try CaptionWindow(event)
      }
      if status == 3 { throw CancellationError() }
      if status != 0 { return nil }
      try check(nxrt_stream_wait(consumer), "Waiting for captions")
    }
  }

  func metrics() throws -> StreamMetrics {
    var value = NxrtStreamMetrics()
    try check(nxrt_stream_metrics(consumer, &value), "Reading stream metrics")
    return StreamMetrics(value)
  }

  func cancel() { nxrt_release_status(nxrt_stream_cancel(consumer)) }

  private func close() {
    cancel()
    readLock.withLock {
      if !closed {
        closed = true
        nxrt_release_stream_run(run)
      }
    }
  }

  func shutdown() async {
    await withCheckedContinuation { reply in
      DispatchQueue.global().async { self.close(); reply.resume() }
    }
  }

  deinit {
    close()
    nxrt_release_stream_waiter(consumer)
    nxrt_release_stream_waiter(producer)
  }
}

/// One stream's cursor at transaction admission.
public struct BaselineCursor: Sendable {
  public let output, stream: String
  public let head, sequence, lineage: UInt64
  public let closed: Bool
}

public struct PreviewDecision: Sendable {
  public enum Reason: Int32, Sendable { case execution = 1, cancellation, commit }
  public enum Outcome: Sendable {
    case committed
    case aborted(Reason, [BaselineCursor], diagnostic: String?)
  }
  public let transaction, baseline: UInt64
  public let outcome: Outcome
}

extension Model {
  public func preparePreview(entry: String? = nil) async throws -> PreviewModel {
    guard entry?.utf8.contains(0) != true else { throw NXRTError("Remove NUL from the entry key.") }
    try await worker.perform { try check(nxrt_prepare_preview($0, entry), "Preparing live preview") }
    return PreviewModel(model: self)
  }
}

public struct PreviewModel: Sendable {
  fileprivate let model: Model

  /// The callback runs on a background queue. Return false to request cancellation.
  /// Always reconcile the returned decision, including when cancellation raced a commit.
  public func preview(_ inputs: [String: Tensor], maxItems: Int, maxBytes: Int,
                      queueItems: Int = 1, queueBytes: Int,
                      receive: @escaping @Sendable (Publication) -> Bool) async throws -> PreviewDecision {
    guard min(maxItems, maxBytes, queueItems, queueBytes) > 0 else {
      throw NXRTError("Use positive preview queue and journal limits.")
    }
    let session = try await model.worker.perform { model in
      var handle: OpaquePointer?
      try withTensors(inputs) { feeds in
        try check(nxrt_start_preview(model, feeds, feeds.count, maxItems, maxBytes, queueItems,
                                     queueBytes, &handle), "Starting live preview")
      }
      return try StreamRun(handle: handle)
    }
    return try await withTaskCancellationHandler {
      try await blocking { try session.preview(receive) }
    } onCancel: { session.cancel() }
  }

  public func close() async { await model.close() }
}

private extension StreamRun {
  func preview(_ receive: (Publication) -> Bool) throws -> PreviewDecision {
    defer { close() }
    var reading = true
    while reading {
      var lease: OpaquePointer?, row = NxrtPublication(), status: Int32 = 0
      try check(nxrt_preview_next(run, &lease, &row, &status), "Reading live preview")
      defer {
        nxrt_release_value(row.payload)
        nxrt_release_preview_lease(lease)
      }
      switch status {
      case 0: try check(nxrt_stream_wait(consumer), "Waiting for revision")
      case 1:
        if !receive(try Publication(row)) {
          cancel()
          reading = false
        }
      default: reading = false
      }
    }
    var decision = NxrtDecision()
    while true {
      try check(nxrt_preview_decision(run, &decision), "Resolving preview")
      if decision.kind != 0 { break }
      try check(nxrt_stream_wait(consumer), "Waiting for preview decision")
    }
    let outcome: PreviewDecision.Outcome
    if decision.kind == 1 {
      outcome = .committed
    } else {
      guard let reason = PreviewDecision.Reason(rawValue: decision.reason) else {
        throw NXRTError("Unknown abort reason. Check the native SDK version.")
      }
      let cursors = try (0..<decision.streams).map { index in
        var c = NxrtBaselineCursor()
        try check(nxrt_preview_cursor(run, index, &c), "Reading rollback cursor")
        return BaselineCursor(
          output: String(decoding: UnsafeBufferPointer(start: c.output, count: c.output_len), as: UTF8.self),
          stream: String(decoding: UnsafeBufferPointer(start: c.stream, count: c.stream_len), as: UTF8.self),
          head: c.head, sequence: c.sequence, lineage: c.lineage, closed: c.closed != 0)
      }
      var diagnostic: String?
      var status: Int32 = 0, hasEnd: Int32 = 0, end: UInt64 = 0
      do {
        try check(nxrt_stream_outcome(consumer, &status, &hasEnd, &end), "Executing preview")
      } catch { diagnostic = error.localizedDescription }
      outcome = .aborted(reason, cursors, diagnostic: diagnostic)
    }
    return PreviewDecision(transaction: decision.transaction, baseline: decision.baseline, outcome: outcome)
  }
}
