import CNXRT
import Foundation
import NXRT

/// Directory claims only. Load the verified package before trusting its contents.
public struct PackagePreview: Sendable {
  public let entries: Int
  public let declaredBytes: UInt64
  public let hasManifest: Bool
  public let metadataDocuments: Int

  public init(tail: Data, totalBytes: UInt64) throws {
    var info = NxrtPackagePreview()
    let status = tail.withUnsafeBytes { bytes in
      nxrt_preview_package(bytes.bindMemory(to: UInt8.self).baseAddress, bytes.count, totalBytes, &info)
    }
    try check(status, "Inspecting package directory")
    entries = info.entries
    declaredBytes = info.declared_bytes
    hasManifest = info.has_manifest != 0
    metadataDocuments = info.metadata_documents
  }
}

/// An inspected local package. Prepare once on the inspection's owner worker.
public final class Model: Sendable {
  public struct Descriptor: Decodable, Sendable {
    public let entry: String?
    public let contract: String
    public let version: UInt32
    public let availability: Availability
    public let execution: Execution
    /// Declared ports of a finite tensor program or direct projection.
    public let tensors: TensorPorts?
    /// Interfaces accepting source RGB with package-defined geometry.
    public enum ImageTask: Sendable { case classification, foreground, semanticSegmentation, promptableSegmentation }
    public struct VideoCaptionCapability: Decodable, Sendable {
      public struct Languages: Decodable, Sendable {
        public let source, target: String
      }
      public let rgb: Port
      public let languages: Languages
      public let maxTextBytes: Int
      private enum CodingKeys: String, CodingKey {
        case rgb, languages, maxTextBytes = "max_text_bytes"
      }
    }
    public let videoCaption: VideoCaptionCapability?
    public let promptable: PromptableCapability?

    public struct PromptableCapability: Decodable, Sendable {
      public let rgb: Port
      public let edits: [String]
      public let pointCounts: [String: Dimension]
      private enum CodingKeys: String, CodingKey {
        case rgb, edits, pointCounts = "point_counts"
      }
    }
    public let semantic: SemanticCapability?

    public struct SemanticCapability: Decodable, Sendable {
      public let rgb, classes: Port
      public let labels: [String]
      public let ignoreIndex: Int64?

      private enum CodingKeys: String, CodingKey {
        case rgb, classes, labels, ignoreIndex = "ignore_index"
      }
    }

    public let imageTask: ImageTask?
    public let hasClassLabels: Bool
    /// The output is a tensor. Its shape alone does not specify a media format.
    public let seededNormal: SeededNormalCapability?

    public struct SeededNormalCapability: Decodable, Sendable {
      public let noise, sample: Port
      public static let validSeeds: ClosedRange<Int64> = 1...2_147_483_646
    }

    /// One complete PCM clip per call. The model does not retain a streaming prefix.
    public let ctc: CTCCapability?

    public struct CTCCapability: Decodable, Sendable {
      public let sampleRate, maxSamples: UInt64

      private enum CodingKeys: String, CodingKey {
        case sampleRate = "sample_rate", maxSamples = "max_samples"
      }
    }

    public let entailment: EntailmentCapability?

    public struct EntailmentCapability: Decodable, Sendable {
      public let maxUTF8Bytes, maxTokens: UInt64

      private enum CodingKeys: String, CodingKey {
        case maxUTF8Bytes = "max_utf8_bytes", maxTokens = "max_tokens"
      }
    }

    public let synthesis: SynthesisCapability?

    /// Character rules are descriptive. The runtime validates and encodes text.
    public struct SynthesisCapability: Decodable, Sendable {
      public let alphabet, separators: String
      public let lowercaseASCII: Bool
      public let maxUTF8Bytes, sampleRate: UInt64

      private enum CodingKeys: String, CodingKey {
        case alphabet, separators
        case lowercaseASCII = "lowercase_ascii"
        case maxUTF8Bytes = "max_utf8_bytes"
        case sampleRate = "sample_rate"
      }
    }
    public let generation: [String: GenerationView]

    public struct GenerationView: Decodable, Sendable {
      public let status: String
      public let reason: String?
      public let maxRows, vocabSize, inputRows, feedbackBytesPerRow: Int?
      public let stopIDs: [UInt32]?
      public let chat: Bool?
      public let rgb: String?

      private enum CodingKeys: String, CodingKey {
        case status, reason, chat, rgb
        case feedbackBytesPerRow = "feedback_bytes_per_row"
        case maxRows = "max_rows", vocabSize = "vocab_size", inputRows = "input_rows", stopIDs = "stop_ids"
      }
    }

    public struct TensorPorts: Decodable, Sendable {
      public let inputs, outputs: [String: Port]
    }

    public struct Port: Decodable, Sendable {
      public let dtype: String
      public let shape: [Dimension]
      /// Only inputs declare whether a caller must supply a value.
      public let required: Bool?
    }

    public enum Dimension: Decodable, Equatable, Sendable {
      case fixed(Int64)
      case symbol(String)
      case any

      public init(from decoder: Decoder) throws {
        let value = try decoder.singleValueContainer()
        if let size = try? value.decode(Int64.self) {
          self = .fixed(size)
        } else {
          let name = try value.decode(String.self)
          self = name == "Any" ? .any : .symbol(name)
        }
      }
    }

    public struct Execution: Decodable, Sendable {
      public let provider, device: String
      public let fallback, exclusion: String?
      public let binaryLimitBytes: Int
      public let workflowIOBytes: Int?
      public let estimateSource: String

      private enum CodingKeys: String, CodingKey {
        case provider, device, fallback, exclusion
        case binaryLimitBytes = "binary_limit_bytes"
        case workflowIOBytes = "workflow_io_bytes"
        case estimateSource = "estimate_source"
      }
    }

    public let speech: SpeechCapability?
    public let transducer: TransducerCapability?
    public let utterances: UtteranceCapability?

    private enum Key: String, CodingKey { case entry, contract, version, availability, execution, generation }
    private enum Field: String, CodingKey { case io }

    private enum ImageField: String, CodingKey { case canvas, labels, geometry }

    public init(from decoder: Decoder) throws {
      let data = try decoder.container(keyedBy: Key.self)
      generation = try data.decodeIfPresent([String: GenerationView].self, forKey: .generation) ?? [:]
      entry = try data.decodeIfPresent(String.self, forKey: .entry)
      contract = try data.decode(String.self, forKey: .contract)
      version = try data.decode(UInt32.self, forKey: .version)
      execution = try data.decode(Execution.self, forKey: .execution)
      availability = try data.decode(Availability.self, forKey: .availability)
      if version == 1, availability.status == "needs_preparation", contract == "pkg.nxrt.semantic_segmentation" {
        semantic = try data.nestedContainer(keyedBy: Field.self, forKey: .availability)
          .decode(SemanticCapability.self, forKey: .io)
      } else {
        semantic = nil
      }
      if version == 1, availability.status == "needs_preparation", contract == "pkg.nxrt.video_caption" {
        videoCaption = try data.nestedContainer(keyedBy: Field.self, forKey: .availability)
          .decode(VideoCaptionCapability.self, forKey: .io)
      } else {
        videoCaption = nil
      }
      var labeled = false
      if version == 1, availability.status == "needs_preparation", contract == "pkg.nxrt.promptable_segmentation" {
        promptable = try data.nestedContainer(keyedBy: Field.self, forKey: .availability)
          .decode(PromptableCapability.self, forKey: .io)
      } else {
        promptable = nil
      }
      if promptable != nil {
        imageTask = .promptableSegmentation
      } else if semantic != nil {
        imageTask = .semanticSegmentation
      } else if version == 1, availability.status == "needs_preparation",
         contract == "pkg.nxrt.classification" || contract == "pkg.nxrt.foreground" {
        let io = try data.nestedContainer(keyedBy: Field.self, forKey: .availability)
          .nestedContainer(keyedBy: ImageField.self, forKey: .io)
        func declared(_ field: ImageField) throws -> Bool {
          try io.contains(field) && !io.decodeNil(forKey: field)
        }
        if contract == "pkg.nxrt.classification" {
          imageTask = try declared(.canvas) ? .classification : nil
          labeled = try declared(.labels)
        } else {
          imageTask = try declared(.geometry) ? .foreground : nil
        }
      } else {
        imageTask = nil
      }
      hasClassLabels = labeled
      if (contract == "nxrt.tensor" || contract == "nxrt.projection"),
         version == 1, availability.status == "needs_preparation" {
        tensors = try data.nestedContainer(keyedBy: Field.self, forKey: .availability)
          .decode(TensorPorts.self, forKey: .io)
      } else {
        tensors = nil
      }
      if contract == "pkg.nxrt.seeded_normal", version == 1, availability.status == "needs_preparation" {
        seededNormal = try data.nestedContainer(keyedBy: Field.self, forKey: .availability)
          .decode(SeededNormalCapability.self, forKey: .io)
      } else {
        seededNormal = nil
      }
      if contract == "pkg.nxrt.speech.ctc", version == 1, availability.status == "needs_preparation" {
        ctc = try data.nestedContainer(keyedBy: Field.self, forKey: .availability)
          .decode(CTCCapability.self, forKey: .io)
      } else {
        ctc = nil
      }
      if contract == "pkg.nxrt.text.entailment", version == 1, availability.status == "needs_preparation" {
        entailment = try data.nestedContainer(keyedBy: Field.self, forKey: .availability)
          .decode(EntailmentCapability.self, forKey: .io)
      } else {
        entailment = nil
      }
      if contract == "pkg.nxrt.synthesis.characters", version == 1, availability.status == "needs_preparation" {
        synthesis = try data.nestedContainer(keyedBy: Field.self, forKey: .availability)
          .decode(SynthesisCapability.self, forKey: .io)
      } else {
        synthesis = nil
      }
      if contract == "pkg.nxrt.speech.utterances", version == 1, availability.status == "needs_preparation" {
        utterances = try data.nestedContainer(keyedBy: Field.self, forKey: .availability)
          .decode(UtteranceCapability.self, forKey: .io)
      } else {
        utterances = nil
      }
      if contract == "pkg.nxrt.speech.transducer", version == 1, availability.status == "needs_preparation" {
        transducer = try data.nestedContainer(keyedBy: Field.self, forKey: .availability)
          .decode(TransducerCapability.self, forKey: .io)
      } else {
        transducer = nil
      }
      if contract == "pkg.nxrt.speech.encoder_decoder", version == 1,
         availability.status == "needs_preparation" {
        speech = try data.nestedContainer(keyedBy: Field.self, forKey: .availability)
          .decode(SpeechCapability.self, forKey: .io)
      } else {
        speech = nil
      }
    }

    public struct Availability: Decodable, Sendable {
      public let status: String
      public let field: String?
      public let reason: String?
    }
  }

  /// A declared interface and its owning program. Preparation still validates the assets.
  public struct GenerationChoice: Sendable, Hashable {
    public let program: String?
    public let name: String
    public let chat: Bool
    public let rgb: String?
    public let maxRows: Int
    public let feedbackBytesPerRow: Int?

    /// Reserve at least one prompt token. The final sampled token is never fed back.
    public func budget(requestedOutput: Int) -> (prompt: Int, output: Int) {
      precondition(requestedOutput > 0)
      let output = min(requestedOutput, maxRows)
      return (maxRows - output + 1, output)
    }

    /// One logical copy of the feedback tensors. This does not predict peak memory.
    public func feedbackBytes(consumedRows: Int) -> Int? {
      guard let stride = feedbackBytesPerRow, stride >= 0, (0...maxRows).contains(consumedRows) else { return nil }
      let (bytes, overflow) = stride.multipliedReportingOverflow(by: consumedRows)
      return overflow ? nil : bytes
    }
  }

  public var generationChoices: [GenerationChoice] { workflowReport.generationChoices }

  /// Declaration-time evidence. This snapshot outlives the inspected model.
  public struct WorkflowReport: Sendable {
    public let descriptors: [Descriptor]

    /// Named views available under the inspected driver and placement policy.
    public var generationChoices: [GenerationChoice] {
      descriptors.flatMap { descriptor -> [GenerationChoice] in
        guard descriptor.execution.exclusion == nil, descriptor.contract == "nxrt.tensor", descriptor.tensors != nil else { return [] }
        return descriptor.generation.keys.sorted().compactMap { key in
          guard let view = descriptor.generation[key], view.status == "needs_preparation",
                let rows = view.maxRows, rows > 0 else { return nil }
          return GenerationChoice(program: descriptor.entry, name: key, chat: view.chat == true, rgb: view.rgb, maxRows: rows,
                                  feedbackBytesPerRow: view.feedbackBytesPerRow)
        }
      }
    }

    /// Entries with SDK input descriptions. Preparation can still fail.
    public var inputInterfaces: [Descriptor] {
      descriptors.filter {
        $0.videoCaption != nil || $0.tensors != nil || $0.imageTask != nil || $0.synthesis != nil ||
        $0.entailment != nil || $0.seededNormal != nil || $0.ctc != nil ||
        $0.transducer != nil || $0.speech != nil || $0.utterances != nil
      }
    }

    public var summary: String {
      descriptors.map { item in
        let availability = item.availability
        let execution = item.execution
        var lines = ["\(item.entry ?? "Default") · \(item.contract) v\(item.version)"]
        if availability.status == "needs_preparation", execution.exclusion == nil {
          lines.append("Planned · \(execution.provider) · \(execution.device) · execution untested")
          if let fallback = execution.fallback { lines.append("Fallback · " + fallback) }
        } else {
          let reason = availability.reason ?? execution.exclusion ?? availability.status
          lines.append("Unavailable · " + [availability.field, reason].compactMap { $0 }.joined(separator: " · "))
        }
        let size = execution.workflowIOBytes.map { "\($0) B" } ?? "unknown"
        lines.append("Declared I/O · " + size + " · excludes weights, state and scratch")
        for name in item.generation.keys.sorted() {
          if let reason = item.generation[name]?.reason { lines.append(name + " · " + reason) }
        }
        return lines.joined(separator: "\n")
      }.joined(separator: "\n\n")
    }
  }

  public var workflowReport: WorkflowReport { WorkflowReport(descriptors: descriptors) }
  public let descriptors: [Descriptor]
  /// Declaration only. Successful preparation still depends on weights and memory.
  public var speech: SpeechCapability? { speechCapability(entry: nil) }
  /// Complete Rust projection, including logical keys, constraints and defaults.
  public let descriptorData: Data
  let worker: Worker
  let decoderGate: DecoderGate?

  private init(worker: Worker, data: Data, decoder: Bool) throws {
    decoderGate = decoder ? DecoderGate() : nil
    self.worker = worker
    descriptorData = data
    descriptors = try JSONDecoder().decode([Descriptor].self, from: data)
  }

  /// Validate the default text generation entry without creating sessions.
  public static func checkTextGeneration(_ root: URL) async throws {
    try Task.checkCancellation()
    let path = root.path(percentEncoded: false)
    guard root.isFileURL, !path.isEmpty, !path.utf8.contains(0) else {
      throw NXRTError("Provide a local package URL without NUL bytes.")
    }
    try check(nxrt_check_text_generation(path), "Checking text generation")
    try Task.checkCancellation()
  }

  /// Inspect, prepare and run within the caller's isolation. Native teardown
  /// finishes before the result or error is delivered, including cancellation.
  /// Return detached results. Prepared handles share the model's lifetime.
  public static func withInspected<Value: Sendable>(
    _ root: URL, maxLoadBytes: Int? = nil, admission: ConcurrencyLimiter? = nil,
    placement: PlacementPolicy = .automatic, disabledDrivers: Set<String> = [],
    isolation: isolated (any Actor)? = #isolation,
    _ body: (Model) async throws -> Value
  ) async throws -> Value {
    let model = try await inspect(root, maxLoadBytes: maxLoadBytes, admission: admission,
                                  placement: placement, disabledDrivers: disabledDrivers)
    return try await model.withLifetime(isolation: isolation, body)
  }

  func withLifetime<Value: Sendable>(
    isolation: isolated (any Actor)?, _ body: (Model) async throws -> Value
  ) async throws -> Value {
    do {
      try Task.checkCancellation()
      let value = try await body(self)
      await close()
      return value
    } catch {
      await close()
      throw error
    }
  }

  /// Omit exact v3 application contracts such as pkg.nxrt.text.generate@1.
  public static func inspect(_ root: URL, maxLoadBytes: Int? = nil,
                             admission: ConcurrencyLimiter? = nil, placement: PlacementPolicy = .automatic,
                             disabledDrivers: Set<String> = []) async throws -> Model {
    try Task.checkCancellation()
    let path = root.path(percentEncoded: false)
    guard root.isFileURL, !path.isEmpty, !path.utf8.contains(0), (maxLoadBytes ?? 1) > 0 else {
      throw NXRTError("Provide a local package and a positive load limit.")
    }
    let worker = Worker()
    try await worker.start(release: { nxrt_release_workflow_model($0) }) {
      var options: OpaquePointer?
      try check(nxrt_create_session_options(&options), "Creating inspection options")
      defer { nxrt_release_session_options(options) }
      try placement.apply(options)
      if let admission {
        try check(nxrt_set_session_concurrency_limiter(options, admission.handle), "Binding model admission")
      }
      if let maxLoadBytes {
        try check(nxrt_limit_model_load_bytes(options, maxLoadBytes), "Limiting model load")
      }
      var handle: OpaquePointer?
      var bytes = [CChar]()
      var offsets = [Int]()
      for driver in disabledDrivers {
        guard !driver.utf8.contains(0) else { throw NXRTError("Remove NUL from the driver contract.") }
        offsets.append(bytes.count)
        bytes.append(contentsOf: driver.utf8CString)
      }
      try bytes.withUnsafeBufferPointer { buffer in
        let names = offsets.map { buffer.baseAddress?.advanced(by: $0) }
        try check(nxrt_inspect_workflow_model(path, options, names, names.count, &handle),
                  "Inspecting workflow model")
      }
      guard let handle else { throw NXRTError("Missing inspected model handle.") }
      return handle
    }
    return try await describe(worker)
  }

  static func describe(_ worker: Worker, decoder: Bool = false) async throws -> Model {
    do {
      let data = try await worker.perform { handle in
        var bytes: UnsafePointer<UInt8>?
        var size = 0
        try check(nxrt_workflow_model_descriptors(handle, &bytes, &size), "Reading model descriptors")
        guard let bytes, size > 0 else { throw NXRTError("Missing model descriptors.") }
        return Data(bytes: bytes, count: size)
      }
      return try Model(worker: worker, data: data, decoder: decoder)
    } catch {
      await withCheckedContinuation { worker.stop($0) }
      throw error
    }
  }

  public func preparePublications(entry: String? = nil) async throws -> PublicationModel {
    guard entry?.utf8.contains(0) != true else { throw NXRTError("Remove NUL from the entry key.") }
    try await worker.perform {
      try check(nxrt_prepare_tensor_model($0, entry, "nxrt.publications", 1), "Preparing publications")
    }
    return PublicationModel(model: self)
  }

  public func prepareEntailment(entry: String? = nil) async throws -> EntailmentModel {
    EntailmentModel(tensors: try await prepareTensors(entry: entry, contract: "pkg.nxrt.text.entailment"))
  }

  public func prepareCTC(entry: String? = nil) async throws -> CTCModel {
    CTCModel(tensors: try await prepareTensors(entry: entry, contract: "pkg.nxrt.speech.ctc"))
  }

  public func prepareSynthesis(entry: String? = nil) async throws -> Synthesizer {
    Synthesizer(tensors: try await prepareTensors(entry: entry, contract: "pkg.nxrt.synthesis.characters"))
  }

  public func prepareVideoCaption(entry: String? = nil) async throws -> VideoCaptionModel {
    let choices = descriptors.filter { $0.videoCaption != nil && (entry == nil || $0.entry == entry) }
    guard choices.count == 1, let choice = choices.first, let capability = choice.videoCaption else {
      throw NXRTError("Select one available video caption interface.")
    }
    return VideoCaptionModel(capability: capability,
      tensors: try await prepareTensors(entry: choice.entry, contract: choice.contract))
  }

  public func preparePromptableSegmentation(entry: String? = nil) async throws -> PromptableSegmentationModel {
    let choices = descriptors.filter { $0.promptable != nil && (entry == nil || $0.entry == entry) }
    guard choices.count == 1, let choice = choices.first, let capability = choice.promptable else {
      throw NXRTError("Select one available promptable segmentation interface.")
    }
    return PromptableSegmentationModel(capability: capability,
      tensors: try await prepareTensors(entry: choice.entry, contract: choice.contract))
  }

  public func prepareSemanticSegmentation(entry: String? = nil) async throws -> SemanticSegmentationModel {
    let choices = descriptors.filter { $0.semantic != nil && (entry == nil || $0.entry == entry) }
    guard choices.count == 1, let choice = choices.first, let capability = choice.semantic else {
      throw NXRTError("Select one available semantic segmentation interface.")
    }
    let tensors = try await prepareTensors(entry: choice.entry, contract: choice.contract)
    return SemanticSegmentationModel(capability: capability, tensors: tensors)
  }

  public func prepareForeground(entry: String? = nil) async throws -> ForegroundModel {
    ForegroundModel(tensors: try await prepareTensors(entry: entry, contract: "pkg.nxrt.foreground"))
  }

  public func prepareSeededNormal(entry: String? = nil) async throws -> SeededNormalModel {
    SeededNormalModel(tensors: try await prepareTensors(entry: entry, contract: "pkg.nxrt.seeded_normal"))
  }

  public func prepareClassifier(entry: String? = nil) async throws -> ClassificationModel {
    let model = try await prepareTensors(entry: entry, contract: "pkg.nxrt.classification")
    let labeled = descriptors.contains {
      (entry == nil || $0.entry == entry) && $0.hasClassLabels
    }
    return ClassificationModel(tensors: model, labeled: labeled)
  }

  /// Revalidate a detached choice against this inspection before preparing its owner.
  public func prepareGeneration(_ choice: GenerationChoice) async throws -> GenerationModel {
    guard generationChoices.contains(choice) else {
      throw NXRTError("Generation interface unavailable or changed. Inspect the model again and select an available interface.")
    }
    return GenerationModel(tensors: try await prepareTensors(entry: choice.program), choice: choice)
  }

  public func prepareTensors(entry: String? = nil, contract: String = "nxrt.tensor", version: UInt32 = 1) async throws -> TensorModel {
    guard !contract.isEmpty, !contract.utf8.contains(0) else { throw NXRTError("Provide a contract ID without NUL.") }
    guard entry?.utf8.contains(0) != true else { throw NXRTError("Remove NUL from the entry key.") }
    try await worker.perform {
      try check(nxrt_prepare_tensor_model($0, entry, contract, version), "Preparing tensor model")
    }
    return TensorModel(model: self)
  }

  public func close() async {
    decoderGate?.close()
    await withCheckedContinuation { worker.stop($0) }
  }
  deinit { decoderGate?.close(); worker.stop(nil) }
}

/// A generation interface bound to its prepared program. Each call starts fresh.
public struct GenerationModel: Sendable {
  fileprivate let tensors: TensorModel
  public let choice: Model.GenerationChoice

  public enum Input: Sendable {
    case text(String)
    case chat([ChatMessage], options: ChatOptions)
  }

  /// Reserve context for the requested output before Rust encodes the prompt.
  public func withGeneration<T: Sendable>(
    _ input: Input, maxNewTokens: Int, maxPromptTokens: Int = .max,
    samplingJSON: String? = nil, queueItems: Int = 2, outputBytes: Int = 4096,
    rendering: TokenRendering = .generated, onMetrics: (@Sendable (StreamMetrics) -> Void)? = nil,
    _ body: @Sendable @escaping (StreamEvents<TokenEvent>) async throws -> T
  ) async throws -> T {
    guard maxPromptTokens > 0, (1...choice.maxRows).contains(maxNewTokens) else {
      throw NXRTError("Use a positive prompt limit and request 1–\(choice.maxRows) new tokens.")
    }
    let prompt = min(maxPromptTokens, choice.budget(requestedOutput: maxNewTokens).prompt)
    switch input {
    case .text(let text):
      return try await tensors.withTokens(text, interface: choice.name, maxPromptTokens: prompt,
        maxNewTokens: maxNewTokens, samplingJSON: samplingJSON, queueItems: queueItems,
        outputBytes: outputBytes, rendering: rendering, onMetrics: onMetrics, body)
    case .chat(let messages, let options):
      guard choice.chat else { throw NXRTError("Select a chat interface or supply plain text.") }
      return try await tensors.withChat(messages, interface: choice.name, options: options, maxPromptTokens: prompt,
        maxNewTokens: maxNewTokens, samplingJSON: samplingJSON, queueItems: queueItems,
        outputBytes: outputBytes, rendering: rendering, onMetrics: onMetrics, body)
    }
  }
}

/// Retains its originating model. Closing either handle ends the shared scope.
public struct TensorModel: Sendable {
  let model: Model

  /// Select a direct projection of this program for one call, or use its prepared ports.
  public func run(_ inputs: [String: Tensor], outputs: [String],
                  projection: String? = nil) async throws -> [String: Tensor] {
    guard projection?.utf8.contains(0) != true else { throw NXRTError("Remove NUL from the projection key.") }
    return try await model.worker.perform { handle in
      try invoke(handle, inputs, outputs) { session, names, values, count, requested, size, results in
        nxrt_run_tensor_model(session, projection, names, values, count, requested, size, results)
      }
    }
  }

  public func close() async { await model.close() }
}


/// Class indices in descending score order with aligned probabilities.
public struct Classification: Sendable {
  public let indices: [Int64]
  public let probabilities: [Float]
}

public struct SeededNormalModel: Sendable {
  fileprivate let tensors: TensorModel

  /// Replay a sample using a seed in 1..<2147483647.
  public func sample(seed: Int64) async throws -> Tensor {
    let input = try Tensor(int64: [seed], shape: [1])
    let result = try await tensors.run(["seed": input], outputs: ["sample"])
    guard let sample = result["sample"] else { throw NXRTError("Missing generated sample.") }
    return sample
  }

  public func close() async { await tensors.close() }
}

public struct ClassificationModel: Sendable {
  fileprivate let tensors: TensorModel

  fileprivate let labeled: Bool

  /// Classify packed sRGB8 [1,H,W,3]. Labels are empty when the interface omits them.
  public func classifyImage(_ rgb: Tensor) async throws -> (canvas: Tensor, labels: [String], ranking: Classification) {
    var outputs = ["indices", "probabilities", "canvas"]
    if labeled { outputs.append("labels") }
    let result = try await tensors.run(["input": rgb], outputs: outputs)
    let ranking = try Self.decode(result)
    guard let canvas = result["canvas"] else { throw NXRTError("Expected an RGB canvas.") }
    guard labeled else { return (canvas, [], ranking) }
    guard let data = result["labels"]?.bytes,
          let text = String(data: data, encoding: .utf8) else {
      throw NXRTError("Expected UTF-8 labels. Check the image classification contract.")
    }
    let names = text.components(separatedBy: "\n")
    guard names.count == ranking.indices.count else { throw NXRTError("Expected one label per ranked class.") }
    return (canvas, names, ranking)
  }

  public func classify(_ input: Tensor) async throws -> Classification {
    let result = try await tensors.run(["input": input], outputs: ["indices", "probabilities"])
    return try Self.decode(result)
  }

  fileprivate static func decode(_ result: [String: Tensor]) throws -> Classification {
    guard let indices = try result["indices"]?.int64s(), let probabilities = try result["probabilities"]?.floats(),
          !indices.isEmpty, indices.count == probabilities.count else {
      throw NXRTError("Incomplete classification ranking. Check the native SDK version.")
    }
    return Classification(indices: indices, probabilities: probabilities)
  }

  public func close() async { await tensors.close() }
}

/// Maps an RGB8 canvas to one aligned plane of foreground probabilities.
public struct ForegroundModel: Sendable {
  fileprivate let tensors: TensorModel

  public func segmentAligned(_ rgb: Tensor) async throws -> (canvas: Tensor, mask: Tensor) {
    let result = try await tensors.run(["rgb": rgb], outputs: ["canvas", "mask"])
    guard let canvas = result["canvas"], let mask = result["mask"] else {
      throw NXRTError("Missing aligned image or foreground mask. Check the native SDK version.")
    }
    return (canvas, mask)
  }

  public func segment(_ rgb: Tensor) async throws -> Tensor {
    let result = try await tensors.run(["rgb": rgb], outputs: ["mask"])
    guard let mask = result["mask"] else { throw NXRTError("Missing foreground mask. Check the native SDK version.") }
    return mask
  }

  public func close() async { await tensors.close() }
}

/// Draft replaces the pending subtitle. Commit publishes one immutable sentence.
public enum CaptionUpdate: Sendable, Equatable {
  case idle, retract
  case draft(startUs: Int64, endUs: Int64, text: String)
  case commit(startUs: Int64, endUs: Int64, text: String)
}

/// One sequence per handle. Send frames serially in capture order.
public struct VideoCaptionModel: Sendable {
  public let capability: Model.Descriptor.VideoCaptionCapability
  fileprivate let tensors: TensorModel

  /// Supply upright, unmirrored RGB8 [1,H,W,3] and monotonic capture microseconds.
  public func push(_ rgb: Tensor, captureUs: Int64, finalFrame: Bool = false) async throws -> CaptionUpdate {
    let clock = try Tensor(int64: [captureUs, finalFrame ? 1 : 0], shape: [2])
    let result = try await tensors.run(["rgb": rgb, "clock": clock], outputs: ["event", "text"])
    guard let event = try result["event"]?.int64s(), event.count == 4,
          let buffer = result["text"], buffer.dataType == 2,
          let length = Int(exactly: event[3]), (0...buffer.bytes.count).contains(length),
          let text = String(data: buffer.bytes.prefix(length), encoding: .utf8) else {
      throw NXRTError("Invalid video caption payload. Check the native SDK version.")
    }
    switch event[0] {
    case 0: return .idle
    case 1: return .draft(startUs: event[1], endUs: event[2], text: text)
    case 2: return .commit(startUs: event[1], endUs: event[2], text: text)
    case 3: return .retract
    default: throw NXRTError("Unknown video caption event. Check the native SDK version.")
    }
  }

  public func close() async { await tensors.close() }
}

/// One oriented image at a time. Closing the owner releases its features and feedback.
public struct PromptableSegmentationModel: Sendable {
  public let capability: Model.Descriptor.PromptableCapability
  fileprivate let tensors: TensorModel

  public func encode(_ rgb: Tensor) async throws -> PromptImage {
    let result = try await tensors.run(["rgb": rgb], outputs: ["revision"])
    guard let revision = result["revision"] else { throw NXRTError("Missing encoded image revision.") }
    return PromptImage(tensors: tensors, revision: revision, mask: nil)
  }

  public func close() async { await tensors.close() }
}

/// Use the returned image for the next edit. Older revisions become stale.
public struct PromptImage: Sendable {
  public struct Point: Sendable {
    public let x, y: Float
    public let include: Bool
    public init(x: Float, y: Float, include: Bool) { self.x = x; self.y = y; self.include = include }
  }

  public struct Box: Sendable {
    public let left, top, right, bottom: Float
    public init(left: Float, top: Float, right: Float, bottom: Float) {
      self.left = left; self.top = top; self.right = right; self.bottom = bottom
    }
  }

  fileprivate let tensors: TensorModel
  private let revision: Tensor
  /// Source-aligned float32 [1,H,W] probabilities, absent before the first edit.
  public let mask: Tensor?

  fileprivate init(tensors: TensorModel, revision: Tensor, mask: Tensor?) {
    self.tensors = tensors; self.revision = revision; self.mask = mask
  }

  /// Coordinates use the oriented photo edges in [0,1]. Supply the complete prompt.
  public func edit(points: [Point] = [], box: Box? = nil, refine: Bool = false) async throws -> PromptImage {
    var inputs = [refine ? "previous" : "revision": revision]
    if !points.isEmpty {
      let n = Int64(points.count)
      inputs["points"] = Tensor(points.flatMap { [$0.x, $0.y] }, shape: [n, 2])
      inputs["labels"] = try Tensor(int64: points.map { $0.include ? 1 : 0 }, shape: [n])
    }
    if let box {
      inputs["box"] = Tensor([box.left, box.top, box.right, box.bottom], shape: [4])
    }
    let result = try await tensors.run(inputs, outputs: ["mask", "revision"])
    guard let mask = result["mask"], let next = result["revision"] else {
      throw NXRTError("Missing prompt mask or revision. Re-encode the photo.")
    }
    return PromptImage(tensors: tensors, revision: next, mask: mask)
  }
}

public struct SemanticSegmentationModel: Sendable {
  public let capability: Model.Descriptor.SemanticCapability
  fileprivate let tensors: TensorModel

  /// Oriented uint8 RGB [1,H,W,3] to int64 class IDs [1,H,W] in the same coordinates.
  public func segment(_ rgb: Tensor) async throws -> Tensor {
    let result = try await tensors.run(["rgb": rgb], outputs: ["classes"])
    guard let classes = result["classes"] else { throw NXRTError("Missing semantic class map.") }
    return classes
  }

  public func close() async { await tensors.close() }
}

/// One complete mono float32 prediction at its source sample rate.
public struct Waveform: Sendable {
  public let samples: Tensor
  public let sampleRate: Int
}

public struct CTCModel: Sendable {
  fileprivate let tensors: TensorModel

  /// One unpadded clip of normalized mono Float32 PCM shaped [1, samples].
  public func transcribe(_ pcm: Tensor, sampleRate: Int) async throws -> String {
    let rate = try Tensor(int64: [Int64(sampleRate)], shape: [1])
    let result = try await tensors.run(["pcm": pcm, "sample_rate": rate], outputs: ["text"])
    guard let text = result["text"], text.dataType == 2, text.shape == [Int64(text.bytes.count)],
          let transcript = String(data: text.bytes, encoding: .utf8) else {
      throw NXRTError("Expected UTF-8 CTC text. Check the native SDK version.")
    }
    return transcript
  }

  public func close() async { await tensors.close() }
}

public struct Synthesizer: Sendable {
  fileprivate let tensors: TensorModel

  public func synthesize(_ text: String) async throws -> Waveform {
    let bytes = Data(text.utf8)
    let input = Tensor(dataType: 2, shape: [Int64(bytes.count)], bytes: bytes)
    let result = try await tensors.run(["text": input], outputs: ["samples", "sample_rate"])
    guard let samples = result["samples"], let rate = try result["sample_rate"]?.int64s().first, rate > 0 else {
      throw NXRTError("Incomplete waveform. Check the native SDK version.")
    }
    return Waveform(samples: samples, sampleRate: Int(rate))
  }

  public func close() async { await tensors.close() }
}

/// Original envelope inside a committed journal. Inapplicable counters are zero.
public struct Publication: Sendable {
  public enum Kind: Int32, Sendable { case materialized = 1, event, revision, commit }
  public enum Operation: Int32, Sendable { case none, append, replace, retract, finalize }
  public let kind: Kind
  public let operation: Operation
  public let provisional: Bool
  public let output, stream: String
  public let sequence, revision, lineage, base, transaction, baseline: UInt64
  public let payload: Tensor?

  init(_ row: NxrtPublication) throws {
    guard let family = Kind(rawValue: row.kind), let op = Operation(rawValue: row.operation) else {
      throw NXRTError("Unrecognized publication. Check the native SDK version.")
    }
    kind = family
    operation = op
    provisional = row.provisional != 0
    output = String(decoding: UnsafeBufferPointer(start: row.output, count: row.output_len), as: UTF8.self)
    stream = String(decoding: UnsafeBufferPointer(start: row.stream, count: row.stream_len), as: UTF8.self)
    sequence = row.sequence
    revision = row.revision
    lineage = row.lineage
    base = row.base
    transaction = row.transaction
    baseline = row.baseline
    let key = output
    payload = try row.payload.map { try Tensor(copying: $0, name: key) }
  }
}

/// One bounded journal per call, copied on the model worker after commit.
public struct PublicationModel: Sendable {
  fileprivate let model: Model

  public func run(_ inputs: [String: Tensor], maxItems: Int, maxBytes: Int) async throws -> [Publication] {
    guard maxItems > 0, maxBytes > 0 else { throw NXRTError("Use positive publication item and byte limits.") }
    try Task.checkCancellation()
    return try await model.worker.perform { handle in
      var journal: OpaquePointer?
      try withTensors(inputs) { feeds in
        try check(nxrt_run_publications(handle, feeds, feeds.count, maxItems, maxBytes, &journal),
                  "Running publication workflow")
      }
      defer { nxrt_release_journal(journal) }
      var records: [Publication] = []
      while true {
        var row = NxrtPublication()
        try check(nxrt_next_publication(journal, &row), "Reading publication")
        guard row.kind != 0 else { return records }
        defer { nxrt_release_value(row.payload) }
        records.append(try Publication(row))
      }
    }
  }

  public func close() async { await model.close() }
}

public struct TransducerCapability: Decodable, Sendable {
  public let sampleRate: UInt32
  public let hop: Int
  public let window: Int
  public let flush: Int

  private enum CodingKeys: String, CodingKey {
    case sampleRate = "sample_rate"
    case hop, window, flush
  }
}

public struct Entailment: Sendable {
  public let entailmentLogit: Float
  public let entailment, neutral, contradiction: Float
}

public struct EntailmentModel: Sendable {
  fileprivate let tensors: TensorModel

  /// Relative weights across alternatives, in descending order. Indices refer
  /// to the original hypotheses. Use compare for an independent claim.
  public func rank(premise: String, hypotheses: [String]) async throws -> Classification {
    guard !hypotheses.isEmpty else { throw NXRTError("Provide at least one hypothesis to rank.") }
    var logits: [Float] = []
    for hypothesis in hypotheses {
      try Task.checkCancellation()
      let row = try await compare(premise: premise, hypothesis: hypothesis)
      logits.append(row.entailmentLogit)
    }
    try Task.checkCancellation()
    let input = Tensor(logits, shape: [Int64(logits.count)])
    let result = try await tensors.run(["entailment_logits": input], outputs: ["indices", "probabilities"])
    return try ClassificationModel.decode(result)
  }

  public func compare(premise: String, hypothesis: String) async throws -> Entailment {
    func text(_ value: String) -> Tensor {
      let data = Data(value.utf8)
      return Tensor(dataType: 2, shape: [Int64(data.count)], bytes: data)
    }
    let result = try await tensors.run(["premise": text(premise), "hypothesis": text(hypothesis)],
                                       outputs: ["probabilities", "entailment_logit"])
    guard let scores = try result["probabilities"]?.floats(), scores.count == 3,
          let logits = try result["entailment_logit"]?.floats(), logits.count == 1 else {
      throw NXRTError("Expected three probabilities and one entailment logit. Check the native SDK version.")
    }
    return Entailment(entailmentLogit: logits[0], entailment: scores[0], neutral: scores[1], contradiction: scores[2])
  }

  public func close() async { await tensors.close() }
}
