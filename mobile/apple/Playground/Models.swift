import Foundation
import NXRT
import NXRTHub
import SwiftUI
import UniformTypeIdentifiers

struct LabError: LocalizedError {
  let message: String
  var errorDescription: String? { message }
  init(_ message: String) { self.message = message }
}

private struct Entry: Identifiable, Sendable {
  let id: URL
  let label: String
  let source: URL?

  func open() async throws -> URL {
    if let plan = try Library.storedPlan(in: id) { return try plan.open(in: id) }
    return Library.localFile(in: id)
  }

  func delete() async throws { try FileManager.default.removeItem(at: id) }
}

private enum Library {
  static let directory = URL.applicationSupportDirectory
  static let limit: UInt64 = 64 * 1024 * 1024
  static let prefix = "ModelLab-"
  static let pin = "hub.json"
  static let example = "relu.onnx.textproto"

  static func localFile(in root: URL) -> URL {
    let bundled = root.appendingPathComponent(example)
    return FileManager.default.fileExists(atPath: bundled.path) ? bundled : root.appendingPathComponent("local.onnx")
  }

  // Only committed directories appear here. ModelLab is the original single install.
  static func entries() async throws -> [Entry] {
    let fm = FileManager.default
    try fm.createDirectory(at: directory, withIntermediateDirectories: true)
    let keys: Set<URLResourceKey> = [.isDirectoryKey, .isSymbolicLinkKey]
    var entries: [Entry] = []
    for root in try fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: Array(keys)) {
      let name = root.lastPathComponent
      guard name == "ModelLab" || (name.hasPrefix(prefix) && UUID(uuidString: String(name.dropFirst(prefix.count))) != nil)
      else { continue }
      let values = try root.resourceValues(forKeys: keys)
      guard values.isDirectory == true, values.isSymbolicLink != true else { continue }
      let suffix = name.suffix(6)
      do {
        let plan = try storedPlan(in: root)
        let file = plan?.file(in: root) ?? localFile(in: root)
        let size = try file.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? 0
        let title = plan?.url.lastPathComponent
          ?? (try? String(contentsOf: root.appendingPathComponent("title"), encoding: .utf8)) ?? "Local ONNX"
        entries.append(Entry(id: root, label: "\(title) · \(size) bytes · \(suffix)", source: plan?.url))
      } catch {
        entries.append(Entry(id: root, label: "Unreadable model · \(suffix)", source: nil))
      }
    }
    return entries.sorted { $0.label < $1.label }
  }

  static func inspect(_ plan: HubArtifact) async throws -> InstallReport {
    let values = try? URL(fileURLWithPath: NSHomeDirectory()).resourceValues(forKeys: [.volumeAvailableCapacityKey])
    let budget = values?.volumeAvailableCapacity.flatMap { UInt64(exactly: $0) }
    return try plan.inspectInstall(availableBytes: budget)
  }

  static func install(hub: HubArtifact?, localFile: URL?, bundled: Bool = false,
                      companions: [HubArtifact] = [], progress: Progress? = nil) async throws -> URL {
    if bundled, try await entries().contains(where: { self.localFile(in: $0.id).lastPathComponent == example }) {
      throw LabError("ReLU is already installed. Select it from the library.")
    }
    if let hub, try await entries().contains(where: { $0.source == hub.url }) {
      throw LabError("This revision is already installed. Select it from the library.")
    }
    let root = directory.appendingPathComponent(prefix + UUID().uuidString, isDirectory: true)
    let fm = FileManager.default
    let stage = root.deletingLastPathComponent().appendingPathComponent(UUID().uuidString)
    try fm.createDirectory(at: stage, withIntermediateDirectories: true)
    defer { try? fm.removeItem(at: stage) }
    var staging = stage
    var flags = URLResourceValues()
    flags.isExcludedFromBackup = true
    try staging.setResourceValues(flags)
    if let hub {
      var completed: Int64 = 0
      for artifact in [hub] + companions {
        try Task.checkCancellation()
        let report = try await inspect(artifact)
        guard (report.shortfallBytes ?? 0) == 0 else { throw LabError(report.explanation) }
        let base = completed
        let cache = URL.cachesDirectory.appendingPathComponent("HubTransfers")
        try await artifact.download(to: stage, cache: cache) { received, _ in
          progress?.completedUnitCount = base + Int64(received)
        }
        completed += Int64(artifact.bytes)
      }
      try hub.descriptor.write(to: stage.appendingPathComponent(pin))
    } else if bundled {
      guard let file = Bundle.main.url(forResource: "relu.onnx", withExtension: "textproto") else {
        throw LabError("Bundled ReLU model missing. Reinstall Playground.")
      }
      try fm.copyItem(at: file, to: stage.appendingPathComponent(example))
      try Data(example.utf8).write(to: stage.appendingPathComponent("title"))
    } else if let source = localFile {
      let scoped = source.startAccessingSecurityScopedResource()
      defer { if scoped { source.stopAccessingSecurityScopedResource() } }
      guard source.pathExtension.lowercased() == "onnx" else {
        throw LabError("Choose a self-contained binary .onnx file.")
      }
      try Data(source.lastPathComponent.prefix(128).utf8).write(to: stage.appendingPathComponent("title"))
      let input = try FileHandle(forReadingFrom: source)
      defer { try? input.close() }
      let path = stage.appendingPathComponent("local.onnx")
      try Data().write(to: path)
      let output = try FileHandle(forWritingTo: path)
      do {
        var total: UInt64 = 0
        while let data = try input.read(upToCount: 65536), !data.isEmpty {
          try Task.checkCancellation()
          total += UInt64(data.count)
          guard total <= limit else { throw LabError("Choose a file up to 64 MiB.") }
          try output.write(contentsOf: data)
        }
        guard total > 0 else { throw LabError("Empty file. Choose a binary ONNX model.") }
        try output.close()
      } catch {
        try? output.close()
        throw error
      }
    } else { throw LabError("Select a local file or resolve a Hub file first.") }
    try Task.checkCancellation()
    try fm.moveItem(at: stage, to: root)
    return root
  }

  static func storedPlan(in root: URL) throws -> HubArtifact? {
    let descriptor = root.appendingPathComponent(pin)
    if FileManager.default.fileExists(atPath: descriptor.path) {
      return try HubArtifact(descriptor: Data(contentsOf: descriptor), maxBytes: limit)
    }
    return nil
  }
}

private func label(_ port: ModelPort) -> String {
  let type = port.dataType == 1 ? "Float32" : "ONNX type \(port.dataType)"
  let shape = port.shape.map { dims in
    dims.isEmpty ? "scalar" : dims.map { $0 < 0 ? "s\(-$0)" : String($0) }.joined(separator: " × ")
  } ?? "unknown rank"
  return "\(port.name) · \(type) · \(shape)"
}

private func feeds(_ signature: ModelSignature, _ edits: [String: String]) throws -> [String: Tensor] {
  var remaining: Int64 = 1_000_000
  var tensors: [String: Tensor] = [:]
  for port in signature.inputs {
    guard port.dataType == 1, let shape = port.shape, shape.allSatisfy({ $0 >= 0 }) else {
      throw LabError("The editor needs fixed Float32 inputs. Use the SDK for \(port.name).")
    }
    var count: Int64 = 1
    for n in shape {
      guard n == 0 || count <= remaining / n else {
        throw LabError("Choose smaller inputs. The editor accepts one million elements total.")
      }
      count *= n
    }
    guard count <= remaining else { throw LabError("Too many input values. Choose a smaller graph.") }
    remaining -= count
    let text = edits[port.name, default: ""].trimmingCharacters(in: .whitespacesAndNewlines)
    let values: [Float]
    if text.isEmpty {
      values = Array(repeating: 0, count: Int(count))
    } else {
      values = try text.split(separator: ",", omittingEmptySubsequences: false).map {
        guard let f = Float($0.trimmingCharacters(in: .whitespacesAndNewlines)), f.isFinite else {
          throw LabError("Enter finite numbers separated by commas for \(port.name).")
        }
        return f
      }
      guard values.count == count else { throw LabError("Enter \(count) numbers for \(port.name).") }
    }
    tensors[port.name] = Tensor(values, shape: shape)
  }
  return tensors
}

// A fixed-size, explicitly requested comparison. No URL, names, shapes or values.
private struct HostConditions: Encodable {
  let callLimit: UInt32
  let lowPower: Bool
  let thermal: String

  init(_ host: HostAdmission) throws {
    callLimit = try host.snapshot().limit
    lowPower = ProcessInfo.processInfo.isLowPowerModeEnabled
    switch ProcessInfo.processInfo.thermalState {
    case .nominal: thermal = "nominal"
    case .fair: thermal = "fair"
    case .serious: thermal = "serious"
    case .critical: thermal = "critical"
    @unknown default: thermal = "unavailable"
    }
  }

  var summary: String { "\(thermal) · low power \(lowPower ? "on" : "off") · call limit \(callLimit)" }
}

private struct Measurement: Encodable {
  let schema = "nxrt.mobile.run.v2"
  let platform = "iOS"
  let osVersion: String
  let runtime: String
  let samplesNanoseconds: [Int64]
  let session: SessionDiagnostics
  let before, after: HostConditions

  var summary: String {
    func ms(_ ns: Int64) -> String { String(format: "%.3f", Double(ns) / 1e6) }
    let placement = session.mixedPlacement ? "mixed" : session.device
    let route = placement + (session.fallback ? " · fallback" : "")
    let warm = samplesNanoseconds.dropFirst().map(ms).joined(separator: ", ")
    let activation = session.plannedActivationBytes.map { "\($0) bytes" } ?? "unavailable"
    return """
    \(route) · \(session.successfulRuns) runs
    Load \(ms(session.loadNanoseconds)) ms
    First \(ms(samplesNanoseconds[0])) ms
    Next four (ms) \(warm)
    Kernel hits \(session.cacheHits) · misses \(session.cacheMisses) · prebound \(session.prebindHits)
    Activation plan \(activation)
    Process peak unavailable
    Before · \(before.summary)
    After · \(after.summary)
    """
  }
}

private enum DeviceChoice: String, CaseIterable {
  case automatic = "Automatic"
  case cpu = "CPU only"
  case prefer = "Prefer Core ML"
  case require = "Require Core ML"

  var policy: PlacementPolicy {
    switch self {
    case .automatic: .automatic
    case .cpu: .require(.cpu)
    case .prefer: .prefer(.coreML)
    case .require: .require(.coreML)
    }
  }
}

struct Models: View {
  let admission: HostAdmission
  @State private var choice = DeviceChoice.automatic
  @Environment(\.scenePhase) private var phase
  @State private var report: Measurement?
  @State private var source = Source.link
  @State private var query = "onnxmodelzoo/mnist-12"
  @State private var hits: [HubModel]?
  @State private var browser: HubSnapshot?
  @State private var filter = ""
  @State private var link = "https://huggingface.co/onnxmodelzoo/mnist-12/blob/main/mnist-12.onnx"
  @State private var repo = "onnxmodelzoo/mnist-12"
  @State private var revision = "main"
  @State private var filename = "mnist-12.onnx"
  @State private var storage = ""
  @State private var plan: HubArtifact?
  @State private var entries: [Entry]?
  @State private var selected: Entry?
  @State private var showingLibrary = false
  @State private var picker = false
  @State private var transfer: Progress?
  @State private var job: Task<Void, Never>?
  @State private var message: String?
  @State private var declaration: ModelDeclaration?
  @State private var signature: ModelSignature?
  @State private var edits: [String: String] = [:]
  @State private var result: String?

  var body: some View {
    NavigationStack {
      Form {
        Section {
          Text("Offline library · 64 MiB per file")
          Text("Use trusted, self-contained ONNX files. Check the license before downloading. File size does not predict runtime memory.").font(.footnote)
          if let message { Text(message).foregroundStyle(.red).textSelection(.enabled) }
          if job != nil && transfer == nil { Button("Cancel") { job?.cancel() } }
        }
        Group {
          if entries != nil {
            if selected != nil {
              Section { Button("Add model") { select(nil) } }
            }
            if let selected { library(selected) } else { sources }
          }
        }.disabled(job != nil)
      }
      .safeAreaInset(edge: .bottom) {
        if let transfer {
          HStack {
            VStack(alignment: .leading) {
              Text(transfer.isFinished ? "Verifying files…" : "Downloading · retry to resume").font(.caption)
              ProgressView(transfer)
            }
            Button("Pause") { job?.cancel() }
          }.padding().background(.regularMaterial)
        }
      }
      .id(selected?.id)
      .navigationTitle("Models")
      .toolbar {
        if let entries, !entries.isEmpty {
          ToolbarItem(placement: .navigationBarTrailing) {
            Button("Library (\(entries.count))") { showingLibrary = true }.disabled(job != nil)
          }
        }
      }
      .sheet(isPresented: $showingLibrary) {
        NavigationStack {
          List(entries ?? []) { entry in
            Button {
              select(entry)
              showingLibrary = false
            } label: {
              Text(entry.label).multilineTextAlignment(.leading)
            }
          }
          .navigationTitle("Saved models")
          .toolbar { Button("Cancel") { showingLibrary = false } }
        }
      }
      .fileImporter(isPresented: $picker, allowedContentTypes: [.data]) { choice in
        start {
          let root = try await Library.install(hub: nil, localFile: choice.get())
          try await refresh(preferred: root)
        }
      }
      .onDisappear { job?.cancel() }
      .onChange(of: phase) { if $0 == .background { job?.cancel() } }
      .task {
        guard entries == nil else { return }
        do { try await refresh() } catch { message = error.localizedDescription }
      }
    }
  }

  private enum Source { case link, repository, search }

  private func browse(_ id: String, revision: String) {
    start {
      let snapshot = try await HubSnapshot.browse(repository: id, revision: revision)
      try Task.checkCancellation()
      filter = ""
      browser = snapshot
    }
  }

  @ViewBuilder private var discovery: some View {
    if let snapshot = browser {
      Text(snapshot.repository).font(.headline)
      Text("Revision \(snapshot.revision)").font(.caption).textSelection(.enabled)
      Button("Back to results") { browser = nil }
      TextField("Filter ONNX files", text: $filter)
      let files = snapshot.files.filter {
        $0.name.lowercased().hasSuffix(".onnx") && (filter.isEmpty || $0.name.localizedCaseInsensitiveContains(filter))
      }
      if files.isEmpty { Text("No matching ONNX files. Try a different filter or repository.") }
      if files.count > 20 { Text("Showing 20 of \(files.count). Narrow the filter to see more.") }
      ForEach(Array(files.prefix(20).enumerated()), id: \.offset) { _, file in
        let reason = file.bytes > Library.limit ? "Over 64 MiB" : file.bytes == 0 ? "Empty file"
          : file.sha256 == nil ? "Missing SHA-256" : nil
        Button {
          start {
            let pin = try await Task.detached {
              try snapshot.select(filename: file.name, maxBytes: Library.limit)
            }.value
            let report = try await Library.inspect(pin)
            try Task.checkCancellation()
            storage = report.explanation
            plan = pin
          }
        } label: {
          VStack(alignment: .leading) {
            Text(file.name)
            Text(reason ?? "\(file.bytes) bytes").font(.caption)
          }
        }.accessibilityLabel(file.name).accessibilityValue(reason ?? "\(file.bytes) bytes")
          .disabled(reason != nil)
      }
    } else {
      TextField("Model name or owner", text: $query).onChange(of: query) { _ in hits = nil }
      Button("Search Hugging Face") {
        start {
          let models = try await HubSnapshot.search(query)
          try Task.checkCancellation()
          hits = models
        }
      }
      if let hits {
        if hits.isEmpty { Text("No repositories with a published revision found.") }
        ForEach(hits, id: \.repository) { hit in
          Button(hit.repository + (hit.restricted ? " · Access restricted" : "")) {
            browse(hit.repository, revision: hit.revision)
          }.disabled(hit.restricted)
        }
      }
    }
  }

  @ViewBuilder private var sources: some View {
    Section {
      Button("Add bundled ReLU") {
        start {
          let root = try await Library.install(hub: nil, localFile: nil, bundled: true)
          try await refresh(preferred: root)
        }
      }
    }
    Section("Hugging Face") {
      if let plan {
        Text(plan.url.absoluteString).font(.caption).textSelection(.enabled)
        Text(storage)
        Text("Execution unknown. Inspect after installation to check inputs and dependencies.")
        Button("Install model") {
          start {
            try await download(plan)
          }
        }
        Button("Change file") { self.plan = nil }
      } else {
        Group {
          Picker("Source", selection: $source) {
            Text("File link").tag(Source.link)
            Text("Repository").tag(Source.repository)
            Text("Search").tag(Source.search)
          }.pickerStyle(.segmented)
          if source == .search {
            discovery
          } else if source == .link {
            TextField("Hugging Face file URL", text: $link)
              .keyboardType(.URL).privacySensitive()
          } else {
            TextField("Repository", text: $repo)
            TextField("Revision", text: $revision)
            TextField("File path", text: $filename)
          }
        }.textInputAutocapitalization(.never).autocorrectionDisabled()
        if source != .search {
          Button("Check Hub file") {
            start {
              let file = try source == .link ? HubFileLink.parse(link)
                : HubFileLink(repository: repo, revision: revision, filename: filename)
              guard file.filename.lowercased().hasSuffix(".onnx") else { throw LabError("Select a binary .onnx file.") }
              let pin = try await HubArtifact.resolve(repository: file.repository, revision: file.revision,
                                                      filename: file.filename, maxBytes: Library.limit)
              storage = try await Library.inspect(pin).explanation
              plan = pin
            }
          }
        }
      }
    }
    if let pin = PhotoLab.pin {
      Section("Photo classification") {
        Text("onnxmodelzoo/mobilenetv2-12 · 14 MB · Apache-2.0")
        Button("Download MobileNetV2") {
          start {
            try await download(pin)
          }
        }
      }
    }
    if let pin = SpeechLab.pin {
      Section("English transcription") {
        Text("branchkit/nemo-ctc-en-conformer-small-onnx · 27 MB · CC BY 4.0")
        Button("Download NeMo") {
          start {
            try await download(pin)
          }
        }
      }
    }
    if let stories = Stories.pins {
      Section("Story completion") {
        Text("onnx-community/TinyStories-1M-ONNX · 16 MB including tokenizer · License unspecified")
        Link("Review model card", destination: URL(string: "https://huggingface.co/onnx-community/TinyStories-1M-ONNX")!)
        Button("Download TinyStories") {
          start {
            try await download(stories.model, companions: [stories.tokenizer])
          }
        }
      }
    }
    Section { Button("Choose local ONNX") { picker = true } }
  }

  private func download(_ pin: HubArtifact, companions: [HubArtifact] = []) async throws {
    let progress = Progress(totalUnitCount: ([pin] + companions).reduce(0) { $0 + Int64($1.bytes) })
    transfer = progress
    defer { transfer = nil }
    let root = try await Library.install(hub: pin, localFile: nil, companions: companions, progress: progress)
    try await refresh(preferred: root)
  }

  private func select(_ entry: Entry?) {
    selected = entry
    browser = nil
    hits = nil
    declaration = nil
    signature = nil
    edits = [:]
    result = nil
    report = nil
    message = nil
    plan = nil
  }

  private func refresh(preferred: URL? = nil) async throws {
    let items = try await Library.entries()
    entries = items
    select(items.first { $0.id == preferred } ?? items.first)
  }

  @ViewBuilder private func library(_ entry: Entry) -> some View {
    if let stories = Stories.pins, entry.source == stories.model.url {
      StoryLab(stories: stories, root: entry.id, admission: admission, start: start)
    }
    Section("On this device") {
      Text(entry.label)
      if let url = entry.source { Text(url.absoluteString).font(.caption).textSelection(.enabled) }
      Button("Inspect model") { start { try await inspect(run: false) } }
      Button("Delete from Models", role: .destructive) {
        start {
          try await entry.delete()
          try await refresh()
        }
      }
    }
    if let pin = SpeechLab.pin, entry.source == pin.url {
      SpeechLab(pin: pin, root: entry.id, admission: admission, start: start)
    }
    if let pin = PhotoLab.pin, entry.source == pin.url {
      PhotoLab(pin: pin, root: entry.id, admission: admission, start: start)
    }
    if let declaration {
      Section("Source declarations") {
        let opset = declaration.defaultOpset > 0 ? String(declaration.defaultOpset) : "unknown"
        Text("IR \(declaration.irVersion) · opset \(opset)")
        if declaration.externalInitializerTensors > 0 {
          Text("Missing external weights (\(declaration.externalInitializerTensors) tensors). Choose a self-contained ONNX file.")
        } else if result == nil {
          Text("Operator support and runtime memory remain unknown.")
        }
      }
    }
    if let signature {
      Section("Inputs · leave blank for zeros") {
        ForEach(signature.inputs.indices, id: \.self) { i in
          let port = signature.inputs[i]
          Text(label(port) + (port.hasInitializer == true ? " · initializer" : ""))
          if port.hasInitializer != true {
            TextField("Comma-separated floats", text: Binding(
              get: { edits[port.name, default: ""] },
              set: { edits[port.name] = $0; result = nil; report = nil }))
          }
        }
      }
      Section("Outputs") {
        ForEach(signature.outputs.indices, id: \.self) { i in Text(label(signature.outputs[i])) }
        Picker("Placement", selection: $choice) {
          ForEach(DeviceChoice.allCases, id: \.self) { Text($0.rawValue).tag($0) }
        }
        .onChange(of: choice) { _ in result = nil; report = nil; message = nil }
        if choice == .prefer || choice == .require {
          Text("This build has no Core ML provider. Prefer allows CPU fallback. Require rejects the run.")
            .font(.footnote)
        }
        Button("Run locally") { start { try await inspect(run: true) } }
          .disabled((declaration?.externalInitializerTensors ?? 0) > 0)
        Button("Measure 5 runs") { start { try await inspect(run: true, measure: true) } }
          .disabled((declaration?.externalInitializerTensors ?? 0) > 0)
        if let result { Text(result).textSelection(.enabled).accessibilityIdentifier("modelResult") }
      }
      if let report {
        Section("Local measurements") {
          Text(report.summary).monospacedDigit().accessibilityIdentifier("runMeasurements")
          Text("One session, same inputs. Native times exclude transfer to the app. Only the final output is shown.")
            .font(.footnote)
          if let payload = try? JSONEncoder().encode(report) {
            ShareLink("Share diagnostics", item: String(decoding: payload, as: UTF8.self))
          }
        }
      }
    }
  }

  private func inspect(run: Bool, measure: Bool = false) async throws {
    guard let selected else { throw LabError("Select a saved model.") }
    let path = try await selected.open()
    if !run {
      let source = try await Session.inspect(path, maxLoadBytes: Int(Library.limit))
      declaration = source
      signature = source.signature
      return
    }
    let before = measure ? try HostConditions(admission) : nil
    let session = try await Session.load(path, diagnostics: measure, maxLoadBytes: Int(Library.limit), placement: choice.policy, admission: admission)
    do {
      guard let declaration else { throw LabError("Inspect the model before running it.") }
      let ports = try await declaration.usingDefaults(session.signature())
      signature = ports
      let inputs = try feeds(ports, edits)
      let names = ports.outputs.map(\.name)
      var outputs: [String: Tensor] = [:]
      var samples: [Int64] = []
      var last: SessionDiagnostics?
      for _ in 0..<(measure ? 5 : 1) {
        outputs.removeAll()
        outputs = try await session.run(inputs, outputs: names)
        if measure {
          let snapshot = try await session.diagnostics()
          guard let ns = snapshot.lastRunNanoseconds else { throw LabError("No native timing available.") }
          samples.append(ns)
          last = snapshot
        }
      }
      try Task.checkCancellation()
      let previewText = try ports.outputs.map { port in
        guard let tensor = outputs[port.name] else { throw LabError("Missing output \(port.name).") }
        var text = "\(port.name) · \(tensor.shape) · \(tensor.bytes.count) bytes"
        if tensor.dataType == 1 {
          let head = Data(tensor.bytes.prefix(32))
          let preview = Tensor(dataType: 1, shape: [Int64(head.count / 4)], bytes: head)
          text += "\n" + (try preview.floats().map { String($0) }.joined(separator: ", "))
        }
        return text
      }.joined(separator: "\n")
      if let last, let before {
        report = try Measurement(osVersion: UIDevice.current.systemVersion, runtime: Session.runtimeVersion,
                                 samplesNanoseconds: samples, session: last,
                                 before: before, after: HostConditions(admission))
      }
      let plan = try await session.placement()
      let route = plan.mixed ? "Mixed devices" : "Device · \(plan.device):\(plan.deviceIndex)"
      let detail = plan.fallbackReason.map { "\nCPU fallback · \($0)" } ?? ""
      result = "\(route)\(detail)\n\(previewText)"
    } catch {
      await session.close()
      throw error
    }
    await session.close()
  }

  private func start(_ operation: @escaping @MainActor () async throws -> Void) {
    message = nil
    result = nil
    report = nil
    job = Task {
      defer { job = nil }
      do { try await operation() }
      catch is CancellationError { return }
      catch { message = error.localizedDescription }
    }
  }
}
