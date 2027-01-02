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

  static func resolve(_ descriptors: [Model.Descriptor], entry: String?) -> Self? {
    let profiles = descriptors.compactMap { entry == nil || $0.entry == entry ? $0.speech : nil }
    return profiles.count == 1 ? profiles.first : nil
  }

  /// Use the declared model window and ask Rust to resample only when rates differ.
  /// Check windowSamples against the application's budget before opting in.
  public func options(inputSampleRate: UInt32) -> SpeechModel.Options {
    var options = SpeechModel.Options(sampleRate: inputSampleRate, maxWindowSamples: windowSamples)
    options.resample = inputSampleRate != sampleRate
    return options
  }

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
  /// Returns exactly one available profile. A missing explicit entry never falls back.
  public func speechCapability(entry: String?) -> SpeechCapability? {
    SpeechCapability.resolve(descriptors, entry: entry)
  }

  public func prepareSpeech(entry: String? = nil) async throws -> SpeechModel {
    guard entry?.utf8.contains(0) != true else { throw NXRTError("Remove NUL from the entry key.") }
    try await worker.perform { try check(nxrt_prepare_speech_entry($0, entry), "Preparing speech") }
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
      try await run.producePCM(source, origin: options.origin)
    }, read: { try run.next() }, body)
  }
}

extension Model {
  public func prepareTensorStream(entry: String? = nil) async throws -> TensorStreamModel {
    guard entry?.utf8.contains(0) != true else { throw NXRTError("Remove NUL from the entry key.") }
    try await worker.perform {
      try check(nxrt_prepare_tensor_stream($0, entry, 1), "Preparing tensor stream")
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
            try await produce()
            // An AsyncSequence may return nil when its task is cancelled.
            try Task.checkCancellation()
            try run.finish()
            return nil
          }
          group.addTask {
            .some(try await body(StreamEvents(run: run, read: read)))
          }
          // Observe the child's result before waking its peer. Cancelling
          // inside the producer can mask a source error with CancellationError.
          defer {
            run.cancel()
            group.cancelAll()
          }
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

/// Single-consumer events. Cancelling a pending next() cancels the current
/// native run even when the reader is a child of a still-active scope.
public struct StreamEvents<Element: Sendable>: AsyncSequence, Sendable {
  fileprivate let run: StreamRun
  fileprivate let read: @Sendable () throws -> Element?
  public struct AsyncIterator: AsyncIteratorProtocol {
    fileprivate let events: StreamEvents
    public mutating func next() async throws -> Element? {
      let events = self.events
      return try await withTaskCancellationHandler {
        try Task.checkCancellation()
        let value = try await blocking(events.read)
        try Task.checkCancellation()
        return value
      } onCancel: { events.run.cancel() }
    }
  }
  public func makeAsyncIterator() -> AsyncIterator { AsyncIterator(events: self) }
}

// Never park Swift's cooperative executor in a native readiness wait.
private func blocking<T: Sendable>(_ work: @escaping @Sendable () throws -> T) async throws -> T {
  try await withCheckedThrowingContinuation { reply in
    DispatchQueue.global(qos: .userInitiated).async { reply.resume(with: Result(catching: work)) }
  }
}

final class StreamRun: @unchecked Sendable {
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

  func close() {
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

/// Offset counts elements of the flattened input, starting at zero.
public struct TensorChunk: Sendable {
  public let offset: Int
  public let values: Tensor
  public init(offset: Int, values: Tensor) { self.offset = offset; self.values = values }
}

extension Model {
  public func prepareUpload(entry: String? = nil) async throws -> UploadModel {
    guard entry?.utf8.contains(0) != true else { throw NXRTError("Remove NUL from the entry key.") }
    try await worker.perform {
      try check(nxrt_prepare_tensor_stream($0, entry, 2), "Preparing tensor upload")
    }
    return UploadModel(model: self)
  }
}

public struct UploadModel: Sendable {
  fileprivate let model: Model

  /// Execute once after all chunks arrive and the source finishes.
  public func upload<Source: AsyncSequence & Sendable>(
    _ source: Source, input: String, fixed: [String: Tensor] = [:], outputs: [String],
    stagingBytes: Int, inputBytes: Int, outputBytes: Int, queueItems: Int = 2,
    onMetrics: (@Sendable (StreamMetrics) -> Void)? = nil
  ) async throws -> [String: Tensor] where Source.Element == TensorChunk {
    guard min(stagingBytes, inputBytes, outputBytes, queueItems) > 0, !input.utf8.contains(0),
          !outputs.isEmpty, outputs.allSatisfy({ !$0.utf8.contains(0) }) else {
      throw NXRTError("Supply positive upload limits and input and output names without NUL.")
    }
    let run = try await model.worker.perform { model in
      var handle: OpaquePointer?
      var limits = NxrtStreamLimits(input_items: queueItems, input_bytes: inputBytes,
                                    output_items: 1, output_bytes: outputBytes)
      var bytes: [CChar] = []
      let offsets = outputs.map { name in
        let position = bytes.count
        bytes.append(contentsOf: name.utf8CString)
        return position
      }
      try bytes.withUnsafeBufferPointer { buffer in
        let names = offsets.map { buffer.baseAddress?.advanced(by: $0) }
        try withTensors(fixed) { feeds in
          try check(nxrt_start_upload(model, input, feeds, feeds.count, names, names.count,
                                      stagingBytes, &limits, &handle), "Starting tensor upload")
        }
      }
      return try StreamRun(handle: handle)
    }
    return try await run.scope(onMetrics, produce: {
      for try await chunk in source {
        try Task.checkCancellation()
        let accepted = try await blocking { try run.send(chunk) }
        if !accepted { return }
      }
    }, read: { try run.uploadResult(outputs) }) { bundles in
      var iterator = bundles.makeAsyncIterator()
      guard let bundle = try await iterator.next() else {
        throw NXRTError("Upload ended without outputs. Reopen the model.")
      }
      return bundle
    }
  }

  public func close() async { await model.close() }
}

private extension StreamRun {
  func send(_ chunk: TensorChunk) throws -> Bool {
    guard chunk.offset >= 0 else { throw NXRTError("Use a nonnegative upload offset.") }
    let value = try chunk.values.makeValue("upload chunk")
    defer { nxrt_release_value(value) }
    while true {
      var status: Int32 = 0
      try check(nxrt_upload_send(run, chunk.offset, value, &status), "Sending upload chunk")
      if status != 0 { return status == 1 }
      try check(nxrt_stream_wait(producer), "Waiting for upload credit")
    }
  }

  func uploadResult(_ names: [String]) throws -> [String: Tensor]? {
    var outputs = [OpaquePointer?](repeating: nil, count: names.count)
    defer { for value in outputs { nxrt_release_value(value) } }
    while true {
      var status: Int32 = 0
      try check(nxrt_upload_next(run, &outputs, names.count, &status), "Reading upload outputs")
      if status == 1 {
        var result: [String: Tensor] = [:]
        for (name, value) in zip(names, outputs) {
          guard let value else { throw NXRTError("Missing upload result for \(name).") }
          result[name] = try Tensor(copying: value, name: name)
        }
        return result
      }
      if status == 3 { throw CancellationError() }
      if status != 0 { return nil }
      try check(nxrt_stream_wait(consumer), "Waiting for upload outputs")
    }
  }
}

extension Model {
  /// Resolve exactly one live caption interface across both streaming contracts.
  /// Pass its entry when preparing the transducer or paired utterances.
  public func captionInterface(entry: String? = nil) -> Descriptor? {
    let matches = descriptors.filter {
      (entry == nil || $0.entry == entry) && ($0.transducer != nil || $0.utterances != nil)
    }
    return matches.count == 1 ? matches.first : nil
  }

  /// Resolve one available transducer before loading weights. An explicit key never falls back.
  public func transducerCapability(entry: String? = nil) -> TransducerCapability? {
    let profiles = descriptors.compactMap { entry == nil || $0.entry == entry ? $0.transducer : nil }
    return profiles.count == 1 ? profiles.first : nil
  }

  /// Select a public transducer interface. Omit the key for default resolution.
  public func prepareTransducer(entry: String? = nil) async throws -> TransducerModel {
    guard entry?.utf8.contains(0) != true else { throw NXRTError("Remove NUL from the entry key.") }
    try await worker.perform { try check(nxrt_prepare_transducer_entry($0, entry), "Preparing transducer") }
    return TransducerModel(model: self)
  }
}

public struct TranscriptStep: Sendable {
  public let delta: String
  public let elapsed: Duration
  public let flushing: Bool
}

public struct TransducerModel: Sendable {
  fileprivate let model: Model

  /// Each run starts a new recording. Append all deltas in order, including the flush.
  public func withSteps<Source: AsyncSequence & Sendable, T: Sendable>(
    _ source: Source, sampleRate: UInt32, maxWindowSamples: Int, lineBreakAfter: Int = 0,
    queueItems: Int = 2, inputBytes: Int = 1024 * 1024, outputBytes: Int = 1024 * 1024,
    onMetrics: (@Sendable (StreamMetrics) -> Void)? = nil,
    _ body: @Sendable @escaping (StreamEvents<TranscriptStep>) async throws -> T
  ) async throws -> T where Source.Element == [Float] {
    guard maxWindowSamples > 0, lineBreakAfter >= 0, queueItems > 0, inputBytes > 0, outputBytes > 0 else {
      throw NXRTError("Choose positive transducer limits and a nonnegative blank gap.")
    }
    let run = try await model.worker.perform { model in
      var handle: OpaquePointer?
      var limits = NxrtStreamLimits(input_items: queueItems, input_bytes: inputBytes,
                                    output_items: queueItems, output_bytes: outputBytes)
      try check(nxrt_start_transducer(model, sampleRate, maxWindowSamples, lineBreakAfter, &limits, &handle),
                "Starting transducer")
      return try StreamRun(handle: handle)
    }
    return try await run.scope(onMetrics, produce: {
      try await run.producePCM(source, origin: 0)
    }, read: {
      try run.nextStep(operation: 1) { text, info in
        TranscriptStep(delta: text, elapsed: .nanoseconds(info.elapsed_ns), flushing: info.flushing != 0)
      }
    }, body)
  }
}

private extension StreamRun {
  func producePCM<Source: AsyncSequence & Sendable>(_ source: Source, origin: UInt64) async throws
    where Source.Element == [Float] {
    var offset = origin
    for try await samples in source {
      try Task.checkCancellation()
      let (end, overflow) = offset.addingReportingOverflow(UInt64(samples.count))
      guard !overflow else { throw NXRTError("PCM sample position overflow.") }
      let start = offset
      let accepted = try await blocking { try self.send(samples, at: start) }
      if !accepted { return }
      offset = end
    }
  }
}

extension StreamRun {
  func nextStep<T>(operation: Int32, terminal: ((NxrtFinish) -> T)? = nil, project: (String, NxrtStepInfo) -> T) throws -> T? {
    guard readLock.try() else { throw NXRTError("Use one text reader at a time.") }
    defer { readLock.unlock() }
    if closed { return nil }
    while true {
      var status: Int32 = 0
      var event: OpaquePointer?
      var info = NxrtStepInfo()
      try check(nxrt_text_next(run, &event, &info, &status), "Reading text output")
      if let event {
        defer { nxrt_release_text_step(event) }
        let bytes = UnsafeBufferPointer(start: info.text, count: info.text_len)
        guard let text = String(bytes: bytes, encoding: .utf8) else {
          throw NXRTError("Expected UTF-8 text. Check the native SDK version.")
        }
        guard info.operation == operation else { throw NXRTError("Unexpected text operation. Check the native SDK version.") }
        return project(text, info)
      }
      if status == 3 { throw CancellationError() }
      if status == 2 { return terminal?(info.finish) }
      if status != 0 { return nil }
      try check(nxrt_stream_wait(consumer), "Waiting for text output")
    }
  }
}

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

public struct ChatOptions: Sendable {
  /// Attach oriented RGB before the text of a zero-based user message.
  public struct Image: Sendable {
    public let messageIndex: Int
    public let rgb: Tensor

    public init(messageIndex: Int, rgb: Tensor) {
      self.messageIndex = messageIndex
      self.rgb = rgb
    }
  }

  public let image: Image?
  public let maxRenderedBytes: Int
  public let maxOperations: UInt64
  public let toolsJSON: String?

  public init(maxRenderedBytes: Int, maxOperations: UInt64, toolsJSON: String? = nil, image: Image? = nil) {
    self.image = image
    self.maxRenderedBytes = maxRenderedBytes
    self.maxOperations = maxOperations
    self.toolsJSON = toolsJSON
  }
}

private func startTokens(_ model: Model, key: String, prompt: String, maxPromptTokens: Int,
                             maxNewTokens: Int, samplingJSON: String?, queueItems: Int,
                             outputBytes: Int, rendering: TokenRendering = .ids, chat: ChatOptions? = nil) async throws -> StreamRun {
  guard !key.utf8.contains(0) else { throw NXRTError("Remove NUL from the generation key.") }
  guard maxPromptTokens > 0, maxNewTokens >= 0, queueItems > 0, outputBytes > 0 else {
    throw NXRTError("Use nonnegative maxNewTokens and positive prompt and queue limits.")
  }
  return try await model.worker.perform { model in
    var handle: OpaquePointer?
    let bytes = Array(prompt.utf8)
    guard samplingJSON?.isEmpty != true else { throw NXRTError("Supply a sampling JSON object.") }
    let policy = Array((samplingJSON ?? "").utf8)
    func start(_ options: UnsafePointer<NxrtChatOptions>?) throws {
      let image = try chat?.image?.rgb.makeValue("rgb")
      defer { if let image { nxrt_release_value(image) } }
      try check(nxrt_start_tokens_with_image(model, key, options, image, bytes, bytes.count, policy, policy.count,
                                      rendering.rawValue, maxPromptTokens, maxNewTokens,
                                      queueItems, outputBytes, &handle), "Starting token stream")
    }
    if let chat {
      guard chat.maxRenderedBytes > 0, chat.maxOperations > 0 else {
        throw NXRTError("Choose positive chat byte and operation limits.")
      }
      guard chat.toolsJSON?.utf8.contains(0) != true, chat.toolsJSON?.isEmpty != true else {
        throw NXRTError("Supply nonempty JSON tool declarations without NUL.")
      }
      try (chat.toolsJSON ?? "").withCString { tools in
        var options = NxrtChatOptions(max_rendered_bytes: chat.maxRenderedBytes,
                                      max_operations: chat.maxOperations,
                                      tools_json: chat.toolsJSON == nil ? nil : tools)
        try start(&options)
      }
    } else {
      try start(nil)
    }
    return try StreamRun(handle: handle)
  }
}

public enum TokenRendering: Int32, Sendable {
  case ids = 0
  case generated = 1
  case withPrompt = 2
}

public struct TokenEvent: Sendable {
  public let elapsed: Duration
  public let feedbackBytes: Int
  public let changed: Bool
  /// Replacement snapshot excluding any stop ID, nil for ID-only streams.
  public let text: String?
  public let token: UInt32
  /// Number of rows consumed before this selection.
  public let consumed: Int
  public let stopped: Bool
}

extension TensorModel {
  /// Select a generation view on the prepared logits program. Each run starts fresh.
  public func withTokens<T: Sendable>(
    _ prompt: String, interface: String, maxPromptTokens: Int, maxNewTokens: Int,
    samplingJSON: String? = nil, queueItems: Int = 2, outputBytes: Int = 4096,
    rendering: TokenRendering = .ids, onMetrics: (@Sendable (StreamMetrics) -> Void)? = nil,
    _ body: @Sendable @escaping (StreamEvents<TokenEvent>) async throws -> T
  ) async throws -> T {
    let run = try await startTokens(model, key: interface, prompt: prompt, maxPromptTokens: maxPromptTokens,
                                        maxNewTokens: maxNewTokens, samplingJSON: samplingJSON,
                                        queueItems: queueItems, outputBytes: outputBytes, rendering: rendering)
    return try await readTokens(run, rendering: rendering, onMetrics: onMetrics, body)
  }

  /// Render the full history once with the selected program's chat template.
  public func withChat<T: Sendable>(
    _ messages: [ChatMessage], interface: String, options: ChatOptions, maxPromptTokens: Int, maxNewTokens: Int,
    samplingJSON: String? = nil, queueItems: Int = 2, outputBytes: Int = 4096,
    rendering: TokenRendering = .generated, onMetrics: (@Sendable (StreamMetrics) -> Void)? = nil,
    _ body: @Sendable @escaping (StreamEvents<TokenEvent>) async throws -> T
  ) async throws -> T {
    let json: String
    if let image = options.image {
      guard messages.indices.contains(image.messageIndex), messages[image.messageIndex].role == .user else {
        throw NXRTError("Attach the image to a user message in this conversation.")
      }
      var history: [[String: Any]] = messages.map { ["role": $0.role.rawValue, "content": $0.content] }
      history[image.messageIndex]["content"] = [
        ["type": "image"], ["type": "text", "text": messages[image.messageIndex].content]
      ]
      json = String(decoding: try JSONSerialization.data(withJSONObject: history), as: UTF8.self)
    } else {
      json = String(decoding: try JSONEncoder().encode(messages), as: UTF8.self)
    }
    let run = try await startTokens(model, key: interface, prompt: json, maxPromptTokens: maxPromptTokens,
                                        maxNewTokens: maxNewTokens, samplingJSON: samplingJSON,
                                        queueItems: queueItems, outputBytes: outputBytes, rendering: rendering, chat: options)
    return try await readTokens(run, rendering: rendering, onMetrics: onMetrics, body)
  }

  private func readTokens<T: Sendable>(
    _ run: StreamRun, rendering: TokenRendering, onMetrics: (@Sendable (StreamMetrics) -> Void)?,
    _ body: @Sendable @escaping (StreamEvents<TokenEvent>) async throws -> T
  ) async throws -> T {
    return try await run.scope(onMetrics, produce: {}, read: {
      try run.nextStep(operation: 3) { text, info in
        TokenEvent(elapsed: .nanoseconds(info.elapsed_ns), feedbackBytes: info.feedback_bytes,
                   changed: info.changed != 0, text: rendering == .ids ? nil : text,
                   token: info.token, consumed: info.rows, stopped: info.stopped != 0)
      }
    }, body)
  }
}

/// Converts ordered mono PCM blocks with continuous filter history. Each
/// iterator has its own clock. Only normal EOF drains the filter tail.
public struct ResampledPCM<Source: AsyncSequence & Sendable>: AsyncSequence, Sendable
where Source.Element == [Float] {
  public typealias Element = [Float]
  private let source: Source
  private let inputRate, outputRate: UInt32

  public init(_ source: Source, from inputRate: UInt32, to outputRate: UInt32) throws {
    guard (8000...192000).contains(inputRate), (8000...192000).contains(outputRate) else {
      throw NXRTError("Choose PCM rates from 8000 to 192000 Hz.")
    }
    self.source = source
    self.inputRate = inputRate
    self.outputRate = outputRate
  }

  public func makeAsyncIterator() -> Iterator {
    Iterator(source.makeAsyncIterator(), inputRate, outputRate)
  }

  public final class Iterator: AsyncIteratorProtocol {
    private var input: Source.AsyncIterator
    private let inputRate, outputRate: UInt32
    private var handle: OpaquePointer?
    private var ended = false

    fileprivate init(_ input: Source.AsyncIterator, _ inputRate: UInt32, _ outputRate: UInt32) {
      self.input = input
      self.inputRate = inputRate
      self.outputRate = outputRate
    }

    deinit { nxrt_release_resampler(handle) }

    public func next() async throws -> [Float]? {
      guard !ended else { return nil }
      do {
        while !ended {
          try Task.checkCancellation()
          let block = try await input.next()
          try Task.checkCancellation()
          if block?.isEmpty == true { continue }
          ended = block == nil
          if inputRate == outputRate { return block }
          if handle == nil {
            try check(nxrt_create_resampler(inputRate, outputRate, &handle), "Opening PCM converter")
          }
          var samples: UnsafePointer<Float>?
          var count = 0
          try (block ?? []).withUnsafeBufferPointer { buffer in
            try check(nxrt_resample_pcm(handle, buffer.baseAddress, buffer.count, &samples, &count),
                      "Converting PCM")
          }
          if count > 0 { return Array(UnsafeBufferPointer(start: samples, count: count)) }
        }
        return nil
      } catch {
        ended = true
        throw error
      }
    }
  }
}
