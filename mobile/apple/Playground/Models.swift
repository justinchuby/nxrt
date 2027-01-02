import CryptoKit
import NXRTWorkflow
import Foundation
import NXRT
import NXRTHub
import NXRTModelSource
import NXRTHuggingFace
import SwiftUI
import PhotosUI
import UniformTypeIdentifiers

struct LabError: LocalizedError {
  let message: String
  var errorDescription: String? { message }
  init(_ message: String) { self.message = message }
}

private struct Entry: Identifiable, Sendable {
  let id: URL
  let label: String
  let identities: [HubArtifact.Identity]
  var source: URL? { identities.first?.url }

  func matches(_ scenario: Scenario) -> Bool {
    guard let files = scenario.files else { return false }
    return identities == files.map(\.identity)
  }
  var assembled = false
  var packaged = false

  func open() async throws -> URL {
    if assembled {
      return try HubGroup.open(descriptor: Data(contentsOf: id.appendingPathComponent(Library.groupRecord)),
                               in: id, maxBytes: HubInstaller.ceiling)
    }
    if let plan = try Library.selection(in: id) { return try plan.open(in: id)[0] }
    return Library.localFile(in: id)
  }

  func delete() async throws { try await ModelStore.shared.remove(id) }
}

private enum Library {
  static let directory = URL.applicationSupportDirectory
  static let prefix = "ModelLab-"
  static let example = "relu.onnx.textproto"
  static let mediaGraphs = [
    (name: "mobilenet_input.onnx.textproto", title: "Add RGB preprocessing"),
    (name: "nemo_features.onnx.textproto", title: "Add speech features"),
  ]

  static let generation = "chat.nxrtpackage"
  static let package = "external.nxrtpackage"

  static func supported(_ name: String) -> Bool {
    let file = name.lowercased()
    return file.hasSuffix(".onnx") || file.hasSuffix(".nxrtpackage")
  }

  static func localFile(in root: URL) -> URL {
    for name in mediaGraphs.map(\.name) + [package, generation, "generation.nxrtpackage", "local.nxrtpackage"] {
      let url = root.appendingPathComponent(name)
      if FileManager.default.fileExists(atPath: url.path) { return url }
    }
    let bundled = root.appendingPathComponent(example)
    return FileManager.default.fileExists(atPath: bundled.path) ? bundled : root.appendingPathComponent("local.onnx")
  }

  // Only committed directories appear here. ModelLab is the original single install.
  // Serialize descriptor reads and pending group recovery with deletion.
  static func entries(_ files: isolated ModelStore = .shared) throws -> [Entry] {
    let fm = FileManager.default
    try fm.createDirectory(at: directory, withIntermediateDirectories: true)
    var entries: [Entry] = []
    for root in try files.roots(in: directory) {
      let name = root.lastPathComponent
      let suffix = name.suffix(6)
      do {
        let selection = try Library.selection(in: root)
        let plan = selection?.files.first
        let file = plan?.file(in: root) ?? localFile(in: root)
        let size: String
        if let selection, selection.files.count > 1 {
          size = "\(selection.files.count) files · \(selection.bytes) bytes"
        } else {
          let bytes = try file.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? 0
          size = "\(bytes) bytes"
        }
        let title = plan?.url.lastPathComponent
          ?? (try? String(contentsOf: root.appendingPathComponent("title"), encoding: .utf8)) ?? "Local ONNX"
        let saved = root.appendingPathComponent(groupRecord)
        let pending = root.appendingPathComponent("pending.json")
        if !fm.fileExists(atPath: saved.path), let data = try? Data(contentsOf: pending),
           (try? HubGroup.open(descriptor: data, in: root, maxBytes: HubInstaller.ceiling)) != nil {
          try fm.moveItem(at: pending, to: saved)
        }
        entries.append(Entry(id: root, label: "\(title) · \(size) · \(suffix)", identities: selection?.identities ?? [],
                             assembled: fm.fileExists(atPath: saved.path),
                             packaged: file.pathExtension.lowercased() == "nxrtpackage"))
      } catch {
        entries.append(Entry(id: root, label: "Unreadable model · \(suffix)", identities: []))
      }
    }
    return entries.sorted { $0.label < $1.label }
  }

  static let groupRecord = "group.json"

  static func availableBytes() -> UInt64? {
    var volume = directory
    volume.removeCachedResourceValue(forKey: .volumeAvailableCapacityKey)
    let values = try? volume.resourceValues(forKeys: [.volumeAvailableCapacityKey])
    return values?.volumeAvailableCapacity.flatMap { UInt64(exactly: $0) }
  }

  // Keep verified blobs across interruption. Publish the library record only
  // once the complete tree exists, including after a crash during publication.
  static func complete(_ entry: Entry, group: HubGroup, progress: Progress) async throws {
    let root = entry.id
    let saved = root.appendingPathComponent(groupRecord)
    guard !FileManager.default.fileExists(atPath: saved.path) else {
      throw LabError("Weights already installed. Reopen the library.")
    }
    let pending = root.appendingPathComponent("pending.json")
    if (try? Data(contentsOf: pending)) == group.descriptor,
       (try? HubGroup.open(descriptor: group.descriptor, in: root, maxBytes: HubInstaller.ceiling)) != nil {
      try FileManager.default.moveItem(at: pending, to: saved)
      return
    }
    try group.descriptor.write(to: pending, options: .atomic)
    var missing: [HubArtifact] = []
    var seen = Set<URL>()
    for file in group.files where seen.insert(file.file(in: root)).inserted {
      try Task.checkCancellation()
      if (try? file.open(in: root)) == nil { missing.append(file) }
    }
    let total = missing.reduce(UInt64(0)) { $0 + $1.bytes }
    let required = group.additionalPeakBytes - group.downloadBytes + total
    if let free = availableBytes(), free < required {
      throw LabError("Free at least \(required - free) more bytes to install weights.")
    }
    try await ModelStore.shared.reserving(root, adding: total) { [missing] in
      progress.totalUnitCount = Int64(total)
      let cache = URL.cachesDirectory.appendingPathComponent("HubTransfers")
      var completed: Int64 = 0
      for file in missing {
        try Task.checkCancellation()
        let base = completed
        let source: any ModelSource = HuggingFaceSource(file)
        _ = try await source.stage(in: root, policy: StagingPolicy(maxBytes: file.bytes, partials: cache)) { received, _ in
          progress.completedUnitCount = base + Int64(received)
        }
        completed += Int64(file.bytes)
      }
      try Task.checkCancellation()
      _ = try group.publish(in: root)
      try FileManager.default.moveItem(at: pending, to: saved)
    }
  }

  // Resolution authorizes metadata only. Installation checks the current budget.
  static func selectionLimit(_ name: String) -> UInt64 {
    name.lowercased().hasSuffix(".nxrtpackage") ? UInt64(Int64.max / 2) : HubInstaller.graphCeiling
  }

  static func install(hub: HubArtifact, companions: [HubArtifact], progress: Progress, budget: UInt64) async throws -> URL {
    let pins = ([hub] + companions).map(\.identity)
    if try await entries().contains(where: { $0.identities == pins }) {
      throw LabError("This file selection is already installed. Select it from the library.")
    }
    return try await playgroundDownloads.install(hub, companions: companions, progress: progress, budget: budget)
  }

  static func install(bundled name: String) async throws -> URL {
    if try await entries().contains(where: { localFile(in: $0.id).lastPathComponent == name }) {
      throw LabError("This example is already installed. Select it from the library.")
    }
    guard let file = Bundle.main.url(forResource: name, withExtension: nil) else {
      throw LabError("Bundled model missing. Reinstall Playground.")
    }
    return try await publish(LocalFileSource(file), as: name, budget: HubInstaller.limit)
  }

  static func install(_ source: any ModelSource, budget: UInt64) async throws -> URL {
    guard supported(source.filename) else {
      throw LabError("Choose a .nxrtpackage or self-contained binary .onnx file.")
    }
    let name = source.filename.lowercased().hasSuffix(".onnx") ? "local.onnx" : "local.nxrtpackage"
    return try await publish(source, as: name, budget: budget)
  }

  private static func publish(_ source: any ModelSource, as name: String, budget: UInt64) async throws -> URL {
    let fm = FileManager.default
    let stage = directory.appendingPathComponent(UUID().uuidString)
    try fm.createDirectory(at: stage, withIntermediateDirectories: true)
    defer { try? fm.removeItem(at: stage) }
    var staging = stage
    var flags = URLResourceValues()
    flags.isExcludedFromBackup = true
    try staging.setResourceValues(flags)
    let cap = min(budget, selectionLimit(name), HubInstaller.ceiling)
    let policy = StagingPolicy(maxBytes: cap, availableBytes: availableBytes())
    let file = try await source.stage(in: stage, policy: policy)
    let staged = try file.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey])
    guard file.isFileURL, staged.isRegularFile == true, staged.isSymbolicLink == false,
          let size = staged.fileSize, size > 0, UInt64(size) <= cap,
          file.deletingLastPathComponent().standardizedFileURL.path == stage.standardizedFileURL.path,
          try fm.contentsOfDirectory(atPath: stage.path) == [file.lastPathComponent] else {
      throw LabError("Expected one complete file in staging. Check the model source and size limit.")
    }
    let target = stage.appendingPathComponent(name)
    if file.path != target.path { try fm.moveItem(at: file, to: target) }
    try Data(source.filename.prefix(128).utf8).write(to: stage.appendingPathComponent("title"))
    try Task.checkCancellation()
    return try await ModelStore.shared.publish(stage)
  }

  static func storedPlan(in root: URL) throws -> HubArtifact? {
    try selection(in: root)?.files.first
  }

  static func selection(in root: URL) throws -> HubSelection? {
    try HubSelection.installed(in: root, maxBytes: HubInstaller.ceiling)
  }
}

private func label(_ port: ModelPort) -> String {
  let type = EditorType(rawValue: port.dataType)?.name ?? "ONNX type \(port.dataType)"
  let shape = port.shape.map { dims in
    dims.isEmpty ? "scalar" : dims.map { $0 < 0 ? "s\(-$0)" : String($0) }.joined(separator: " × ")
  } ?? "unknown rank"
  return "\(port.name) · \(type) · \(shape)"
}

// Only identify the public fixture. Never export a digest of user content.
private struct Replay: Encodable {
  let recipe: String
  let maxLoadBytes: Int

  init?(_ file: URL, limit: Int, inputs: [String: Tensor], names: [String]) {
    guard inputs.count == 1, let (name, tensor) = inputs.first, tensor.dataType == 1 else { return nil }
    struct Fixture: Decodable {
      let recipe, input, output, sha256: String
      let shape: [Int64]
      let bytes: Int
    }
    guard let url = Bundle.main.url(forResource: "replay_cases", withExtension: "json"),
          let data = try? Data(contentsOf: url),
          let fixtures = try? JSONDecoder().decode([Fixture].self, from: data),
          let fixture = fixtures.first(where: { $0.input == name && names == [$0.output] && tensor.shape == $0.shape }),
          tensor.bytes.count == 4 * Int(fixture.shape.reduce(1, *)), tensor.bytes.allSatisfy({ $0 == 0 }),
          let handle = try? FileHandle(forReadingFrom: file) else { return nil }
    defer { try? handle.close() }
    var hash = SHA256()
    var remaining = fixture.bytes
    while remaining > 0 {
      guard let chunk = try? handle.read(upToCount: min(65536, remaining)), !chunk.isEmpty else { return nil }
      hash.update(data: chunk)
      remaining -= chunk.count
    }
    do {
      guard try handle.read(upToCount: 1) == nil else { return nil }
    } catch { return nil }
    guard hash.finalize().map({ String(format: "%02x", $0) }).joined() == fixture.sha256 else { return nil }
    recipe = fixture.recipe
    maxLoadBytes = limit
  }
}

// Keep local history outside the export schema. Hash only after an eligible comparison.
private actor ValidationHistory {
  static let shared = ValidationHistory()
  private var build: String?

  private func buildID() throws -> String? {
    if let build { return build }
    guard let executable = Bundle.main.executableURL else { return nil }
    let debug = executable.appendingPathExtension("debug.dylib")
    var hashes = [String]()
    for file in [executable, debug] where file == executable || FileManager.default.fileExists(atPath: file.path) {
      let handle = try FileHandle(forReadingFrom: file)
      defer { try? handle.close() }
      var hash = SHA256()
      while let data = try handle.read(upToCount: 1 << 20), !data.isEmpty {
        try Task.checkCancellation()
        hash.update(data: data)
      }
      hashes.append(Data(hash.finalize()).base64EncodedString())
    }
    build = hashes.joined(separator: ".")
    return build
  }

  func compare(_ recipe: Replay, report: PreparationReport, stats: SessionDiagnostics,
               before: HostConditions, agrees: Bool) throws -> String {
    var system = utsname()
    guard stats.device == "cpu", uname(&system) == 0, let build = try buildID() else { return "" }
    let process = ProcessInfo.processInfo
    var hardware = withUnsafeBytes(of: system.machine) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
    #if targetEnvironment(simulator)
    guard let simulated = process.environment["SIMULATOR_MODEL_IDENTIFIER"] else { return "" }
    hardware += "/" + simulated
    #endif
    guard let scope = ValidationScope(report, artifact: recipe.recipe, adapter: "none", workflow: "graph",
      workload: recipe.recipe, precision: "as-authored/f32-input", runtimeBuild: build,
      hardware: hardware, osBuild: process.operatingSystemVersionString, driver: "cpu/built-in",
      providerOptions: "default", budget: "\(recipe.maxLoadBytes)/\(before.summary)", check: "cpu-final-5/v1"),
      let record = scope.record(agrees ? .agreed : .differed, diagnostics: stats) else { return "" }
    let file = URL.cachesDirectory.appendingPathComponent("nxrt-last-comparison")
    let previous = (try? Data(contentsOf: file)).flatMap(scope.previous)
    try Task.checkCancellation()
    try record.write(to: file, options: .atomic)
    switch previous {
    case .agreed: return "\nPrevious comparison · final outputs agreed"
    case .differed: return "\nPrevious comparison · final outputs differed"
    case nil: return "\nNo matching previous comparison"
    }
  }
}

private struct Measurement: Encodable {
  let schema = "nxrt.mobile.run.v7"
  let conditionCheck: String
  let requestedPlacement: String
  let cpuReference: CPUReference?
  let replay: Replay?
  let platform = "iOS"
  #if targetEnvironment(simulator)
  let environment = "simulator"
  #else
  let environment = "deviceBuild"
  #endif
  let pageSizeBytes = Int(getpagesize())
  let osVersion: String
  let runtime: String
  let samplesNanoseconds: [Int64]
  let warm: WarmLatency
  let session: SessionDiagnostics
  let before, after: HostConditions
  let memory: RunMemory

  var summary: String {
    func ms(_ ns: Int64) -> String { String(format: "%.3f", Double(ns) / 1e6) }
    let placement = session.mixedPlacement ? "mixed" : session.device
    let route = placement + (session.fallback ? " · fallback" : "")
    func decimal(_ ns: Double) -> String { String(format: "%.3f", ns / 1e6) }
    let tail = warm.p95Nanoseconds.map { " · p95 \(ms($0))" } ?? ""
    let activation = session.plannedActivationBytes.map { "Activation plan · \($0) bytes" }
      ?? "Use Estimate activations for a separate run."
    let check = switch conditionCheck {
    case "matched": "Host samples match"
    case "incomplete": "Thermal data unavailable. Timing conditions are uncertain."
    case "grantChanged": "Call limit changed. Repeat with a stable grant before comparing timings."
    default: "Power or thermal state changed. Repeat before comparing timings."
    }
    let cpu = cpuReference.map { "\nCPU before · " + $0.before.summary + "\nCPU after · " + $0.after.summary } ?? ""
    return """
    \(route) · \(session.successfulRuns) runs
    Environment \(environment) · \(pageSizeBytes) B pages
    Load \(ms(session.loadNanoseconds)) ms
    First \(ms(samplesNanoseconds[0])) ms
    Warm \(warm.count) (ms) · median \(decimal(warm.medianNanoseconds)) · SD \(decimal(warm.populationStdDevNanoseconds))\(tail)
    Kernel hits \(session.cacheHits) · misses \(session.cacheMisses) · prebound \(session.prebindHits)
    \(activation)
    \(memory.summary)
    Before · \(before.summary)
    After · \(after.summary)\(cpu)
    \(check)
    """ + (replay.map { "\nReplay · " + $0.recipe } ?? "") + (cpuReference.map { "\n" + $0.summary } ?? "")
  }
}

private enum DeviceChoice: String, CaseIterable {
  case automatic = "Automatic"
  case cpu = "CPU only"
  case prefer = "Prefer Core ML"
  case require = "Require Core ML"
  case metal = "Require Drift Metal"

  static var available: [Self] {
    let bundled = ["NXRTDrift", "NXRTMetal"].allSatisfy { name in
      Bundle.main.path(forResource: name, ofType: "framework", inDirectory: "Frameworks") != nil
    }
    return allCases.filter { $0 != .metal || bundled }
  }

  var policy: PlacementPolicy {
    switch self {
    case .automatic: .automatic
    case .cpu: .require(.cpu)
    case .prefer: .prefer(.coreML)
    case .require: .require(.coreML)
    case .metal: .requireDriftMetal
    }
  }
}

struct Models: View {
  let admission: ConcurrencyLimiter
  var scenario: Scenario? = nil
  @State private var choice = DeviceChoice.automatic
  @State private var modelLimit = HubInstaller.limit
  private var graphLimit: Int { Int(min(modelLimit, HubInstaller.graphCeiling)) }
  @Environment(\.scenePhase) private var phase
  @State private var report: Measurement?
  @State private var source = Source.link
  @State private var query = "onnxmodelzoo/mnist-12"
  @State private var hits: [HubModel]?
  @State private var browser: HubSnapshot?
  @State private var filter = ""
  @State private var link = UserDefaults.standard.string(forKey: "initialHubLink") ?? "https://huggingface.co/onnxmodelzoo/mnist-12/blob/main/mnist-12.onnx"
  @State private var repo = "onnxmodelzoo/mnist-12"
  @State private var revision = "main"
  @State private var filename = "mnist-12.onnx"
  @State private var preview: (descriptor: Data, text: String)?
  @State private var budget: ModelStore.Budget?
  @State private var budgetRequest = UUID()
  @State private var diskBytes: UInt64?
  @State private var plan: HubArtifact?
  @State private var entries: [Entry]?
  @State private var selected: Entry?
  @State private var ticket = billingTicket
  @State private var storyPrompt = "Once upon a time"
  @State private var showingLibrary = false
  @State private var picker = false
  @State private var pending: [HubInstaller.Item] = []
  @State private var transfer: Progress?
  @State private var job: Task<Void, Never>?
  @State private var capturing = false
  @State private var speechControl: SpeechControl?
  @State private var message: String?
  @State private var weights: HubGroup?
  @State private var dimensions: [Int64: String] = [:]
  @State private var packageCheck: (choices: [Model.GenerationChoice], canGenerate: Bool, details: String, workflows: [Model.Descriptor])?
  @State private var declaration: ModelDeclaration?
  @State private var media: MediaFeed?
  @State private var edits: [String: String] = [:]
  @State private var result: String?

  var body: some View {
    Group {
      Form {
        if let scenario {
          let current = selected.flatMap { item in
            Scenario.allCases.first(where: item.matches)
          } ?? scenario
          Section {
            Label(current.rawValue, systemImage: current.symbol)
              .font(.title2.bold()).foregroundStyle(PlaygroundStyle.ink)
            Text(current.description).foregroundStyle(.secondary)
          }
        }
        Section {
          if scenario == nil {
            storageControls
          } else if selected == nil {
            DisclosureGroup("Storage · \(modelLimit / 1_048_576) MiB model limit") {
              storageControls
            }
          }
          if let message { Text(message).foregroundStyle(.red).textSelection(.enabled) }
          if job != nil && transfer == nil && !capturing && speechControl == nil { Button("Cancel") { job?.cancel() } }
        }
        Group {
          if !pending.isEmpty && scenario == nil {
            Section("Unfinished downloads") {
              ForEach(pending) { item in
                if let selection = item.selection, let pin = selection.files.first {
                  Text(pin.url.absoluteString).font(.caption).textSelection(.enabled)
                  let estimate = HubStorageEstimate(selection, modelLimit: modelLimit, availableBytes: diskBytes, library: budget)
                  Text("\(selection.files.count) files · " + estimate.explanation)
                  Text("Resume rechecks cached bytes before transferring each file.").font(.caption)
                  Button("Resume download") {
                    start { try await download(pin, companions: Array(item.files.dropFirst())) }
                  }
                } else {
                  Text("Unreadable download plan")
                }
                Button("Discard download", role: .destructive) {
                  start { try await playgroundDownloads.discard(item) }
                }
              }
            }
          }
          if entries != nil {
            if selected != nil && scenario == nil {
              Section { Button("Add model") { select(nil) } }
            }
            if let selected {
              library(selected)
            } else if let scenario {
              if scenario.files == nil {
                Text("This model is unavailable in this build.")
              } else {
                catalog
              }
            } else { sources }
          }
        }.disabled(job != nil)
      }
      .safeAreaInset(edge: .bottom) {
        if let speechControl {
          VStack(alignment: .leading, spacing: 8) {
            if case .active(_, _, let captions, let timing) = speechControl {
              if !timing.isEmpty {
                Text(timing).font(.footnote).monospacedDigit()
                  .accessibilityIdentifier("captionTiming")
              }
              if !captions.isEmpty {
                Text(captions).lineLimit(6).truncationMode(.head)
                  .accessibilityIdentifier("captions")
              }
            }
            HStack {
              switch speechControl {
              case .preparing: Text("Preparing audio…")
              case .active(let label, let finish, _, _):
                Button(label) {
                  self.speechControl = .finishing
                  finish()
                }.buttonStyle(.borderedProminent)
              case .finishing: Text("Finalizing…")
              }
              Spacer()
              Button("Cancel") { job?.cancel() }
            }
          }.padding().background(.regularMaterial)
        } else if capturing {
          Button("Stop camera") { job?.cancel() }
            .buttonStyle(.borderedProminent).padding().frame(maxWidth: .infinity).background(.regularMaterial)
        } else if let transfer {
          HStack {
            // Progress is updated by download workers. Sample on the UI clock so SwiftUI
            // never receives a background KVO notification while tearing down the view.
            TimelineView(.periodic(from: .now, by: 0.25)) { _ in
              let total = max(0, transfer.totalUnitCount)
              let done = min(total, max(0, transfer.completedUnitCount))
              VStack(alignment: .leading) {
                Text(done == total ? "Verifying files…" : "Downloading · retry to resume").font(.caption)
                ProgressView(value: Double(done), total: Double(max(1, total)))
                  .accessibilityLabel("Download progress")
                Text("\(done) of \(total) bytes").font(.caption).monospacedDigit()
              }
            }
            Button("Pause") { job?.cancel() }
          }.padding().background(.regularMaterial)
        }
      }
      // A long search list can leave the confirmation above the viewport.
      .id(plan != nil)
      .id(selected?.id)
      .scrollContentBackground(.hidden)
      .background(PlaygroundStyle.paper.ignoresSafeArea())
      .navigationTitle(scenario == nil ? "Models" : "Explore")
      .navigationBarTitleDisplayMode(.inline)
      .toolbar {
        if scenario == nil, let entries, !entries.isEmpty {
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
          let root = try await Library.install(LocalFileSource(choice.get()), budget: modelLimit)
          try await refresh(preferred: root)
        }
      }
      .onDisappear { job?.cancel() }
      .onChange(of: phase) {
        if (capturing || speechControl != nil) && $0 != .active { job?.cancel() }
        if $0 == .background {
          job?.cancel()
          ticket = billingTicket
          storyPrompt = ""
          if media != nil { media = nil; result = nil; report = nil }
        }
      }
      .task(id: phase) {
        if phase == .active && entries != nil { await updateBudget() }
      }
      .task {
        guard job == nil else { return }
        do {
          if entries == nil {
            try await refresh()
          } else {
            // A scenario and the Models tab share the same on-disk store.
            let items = try await Library.entries()
            entries = items
            pending = try await playgroundDownloads.list()
            if let selected, !items.contains(where: { $0.id == selected.id }) {
              select(nil)
            }
            if selected == nil, let scenario {
              select(items.first { $0.matches(scenario) })
            }
          }
          await updateBudget()
        } catch { message = error.localizedDescription }
      }
    }
  }

  @ViewBuilder private var storageControls: some View {
    Picker("Model limit", selection: $modelLimit) {
      ForEach([64, 256, 1024, 4096], id: \.self) { size in
        Text(String(size) + " MiB").tag(UInt64(size) * 1_048_576)
      }
    }
    .accessibilityIdentifier("modelLimit")
    .disabled(job != nil)
    .onChange(of: modelLimit) { _ in
      weights = nil
      declaration = nil
      media = nil
      packageCheck = nil
      report = nil
      result = nil
      message = nil
    }
    if modelLimit > HubInstaller.limit {
      Text("Applies to new installs and tensor graph loading. Binary graphs up to 2 GiB. Larger models may exhaust memory.").font(.caption)
    }
    Menu {
      Button("No limit") { changeQuota(nil) }
      ForEach([64, 128, 256, 512, 1024], id: \.self) { size in
        Button("\(size) MiB") { changeQuota(UInt64(size) * 1_048_576) }
      }
    } label: {
      let used = budget.map { String(format: "%.2f MiB", Double($0.charged) / 1_048_576) } ?? "unknown"
      let cap = budget.map { current in
        current.limit.map { "\($0 / 1_048_576) MiB" } ?? "No limit"
      } ?? "unknown"
      Text("Library quota · \(used) / \(cap)")
    }.disabled(job != nil || entries == nil)
    if scenario == nil {
      Text("Use trusted ONNX models. Local imports must be self-contained. Check the license before downloading. File size does not predict runtime memory.").font(.footnote)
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

  @ViewBuilder private func publisherNotice(_ notice: HubNotice) -> some View {
    let ids = notice.licenses.joined(separator: ", ")
    Text("Declared license · \(ids.isEmpty ? "Unavailable" : ids)").accessibilityIdentifier("hubLicense")
    if notice.restricted == true { Text("Access restricted") }
    if notice.restricted == nil { Text("Access unknown") }
    Link("View model card", destination: notice.cardUrl)
  }

  private func storageSummary(_ candidate: HubStorageCandidate) -> String {
    switch candidate.restriction {
    case .empty: return "Empty file"
    case .missingDigest: return "Missing SHA-256"
    case .formatLimit: return "Exceeds format limit"
    case nil: break
    }
    var parts = ["\(candidate.file.bytes) bytes"]
    if candidate.status == .estimatedFit { parts.append("Estimated storage fit") }
    if candidate.modelShortfall > 0 { parts.append("Over model limit by \(candidate.modelShortfall) B") }
    if let quota = candidate.quotaShortfall {
      if quota > 0 { parts.append("Needs \(quota) B more quota") }
    } else { parts.append("Quota unknown") }
    if let disk = candidate.diskShortfall {
      if disk > 0 { parts.append("Free \(disk) B more for a fresh install") }
    } else { parts.append("Free space unknown") }
    return parts.joined(separator: " · ")
  }

  @ViewBuilder private var discovery: some View {
    if let snapshot = browser {
      Text(snapshot.repository).font(.headline)
      Text("Revision \(snapshot.revision)").font(.caption).textSelection(.enabled)
      publisherNotice(snapshot.notice)
      Button("Back to results") { browser = nil }
      TextField("Filter ONNX files and packages", text: $filter)
      let matches = snapshot.files.filter {
        Library.supported($0.name) && (filter.isEmpty || $0.name.localizedCaseInsensitiveContains(filter))
      }
      let files = HubStorageCandidate.rank(matches, modelLimit: modelLimit, availableBytes: diskBytes, library: budget) {
        Library.selectionLimit($0.name)
      }
      Text("Fresh install estimates · smallest fitting files first. Extra assets and runtime memory unknown.").font(.caption)
      if files.isEmpty { Text("No matching ONNX files or packages. Try a different filter or repository.") }
      if files.count > 20 { Text("Showing 20 of \(files.count). Narrow the filter to see more.") }
      ForEach(Array(files.prefix(20).enumerated()), id: \.offset) { _, candidate in
        let file = candidate.file
        let summary = storageSummary(candidate)
        Button {
          start {
            let pin = try await Task.detached {
              try snapshot.select(filename: file.name, maxBytes: Library.selectionLimit(file.name))
            }.value
            try Task.checkCancellation()
            plan = pin
          }
        } label: {
          VStack(alignment: .leading) {
            Text(file.name)
            Text(summary).font(.caption)
          }
        }.accessibilityLabel(file.name).accessibilityValue(summary)
          .disabled(candidate.restriction != nil)
      }
    } else {
      TextField("Model name or owner", text: $query).onChange(of: query) { _ in hits = nil }
      Button("Search Hugging Face") {
        start {
          let models = try await HuggingFaceCatalog.search(query)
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
          let root = try await Library.install(bundled: Library.example)
          try await refresh(preferred: root)
        }
      }
    }
    Section("Hugging Face") {
      if let plan {
        Text(plan.url.absoluteString).font(.caption).textSelection(.enabled)
        Text(HubStorageEstimate(plan, modelLimit: modelLimit, availableBytes: diskBytes, library: budget).explanation)
          .accessibilityIdentifier("installEstimate")
        if let notice = plan.notice { publisherNotice(notice) }
        Text("Execution unknown. Inspect after installation to check inputs and dependencies.")
        if plan.notice?.restricted != true && plan.url.pathExtension.lowercased() == "nxrtpackage" {
          Button("Preview package · up to \(min(plan.bytes, 262144)) bytes") {
            start {
              preview = nil
              let tail = try await plan.previewTail()
              let info = try await Task.detached {
                try PackagePreview(tail: tail, totalBytes: plan.bytes)
              }.value
              try Task.checkCancellation()
              let manifest = info.hasManifest ? "listed" : "absent"
              preview = (plan.descriptor, """
                Unverified directory · \(info.entries) files · \(info.declaredBytes) bytes unpacked
                Graph manifest: \(manifest) · Workflow documents: \(info.metadataDocuments)
                """)
            }
          }
          if let preview, preview.descriptor == plan.descriptor { Text(preview.text).font(.caption) }
        }
        if plan.notice?.restricted == true {
          Text("Only public files can be installed.")
        } else if plan.bytes <= modelLimit {
          Button("Install model") { start { try await download(plan) } }
        } else {
          Text(plan.bytes <= HubInstaller.ceiling ? "Raise the model limit to install this file." : "Preview only. Installation supports up to 4 GiB.")
        }
        Button("Change file") {
          preview = nil
          self.plan = nil
        }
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
              guard Library.supported(file.filename) else { throw LabError("Select a .nxrtpackage or binary .onnx file.") }
              let pin = try await HubArtifact.resolve(repository: file.repository, revision: file.revision,
                                                      filename: file.filename, maxBytes: Library.selectionLimit(file.filename))
              plan = pin
            }
          }
        }
      }
    }
    catalog
    Section {
      Button("Choose local ONNX or package") { picker = true }
      ForEach(Library.mediaGraphs, id: \.name) { graph in
        Button(graph.title) {
          start {
            let root = try await Library.install(bundled: graph.name)
            try await refresh(preferred: root)
          }
        }
      }
      Button("Add text generation example") {
        start {
          let root = try await Library.install(bundled: Library.generation)
          try await refresh(preferred: root)
        }
      }
      Button("Add bundled .nxrtpackage") {
        start {
          let root = try await Library.install(bundled: Library.package)
          try await refresh(preferred: root)
        }
      }
    }
  }

  private func raiseLimit(_ size: UInt64) -> some View {
    Button("Set model limit to \(size) MiB") { modelLimit = size * 1_048_576 }
      .accessibilityIdentifier("raiseModelLimit")
      .disabled(job != nil)
  }

  @ViewBuilder private var catalog: some View {
    if scenario == nil || scenario == .classify, let pin = PhotoLab.pin {
      Section("Photo classification") {
        Text("onnxmodelzoo/mobilenetv2-12 · 14 MB · Apache-2.0")
        Button("Download MobileNetV2") {
          start {
            try await download(pin)
          }
        }
      }
    }
    if scenario == nil || scenario == .art, let pin = KolamLab.pin {
      Section("Image generation") {
        Text("ai-journey-india/kolam-kala-dcgan · 2.2 MB · MIT")
        Button("Download Kolam Kala") { start { try await download(pin) } }
      }
    }
    if scenario == nil || scenario == .segment, let pin = SegmentLab.pin {
      Section("Foreground segmentation") {
        Text("nfa04/u2netp-onnx · 4.6 MB · Apache-2.0")
        Button("Download U²-Net") { start { try await download(pin) } }
      }
    }
    if scenario == nil || scenario == .audio, let pin = SpeechLab.pin {
      Section("English transcription") {
        Text("branchkit/nemo-ctc-en-conformer-small-onnx · 27 MB · CC BY 4.0")
        Button("Download NeMo") {
          start {
            try await download(pin)
          }
        }
      }
    }
    if scenario == nil || scenario == .captions, let nano = CaptionLab.nano {
      Section("Continuous multilingual captions") {
        Text("Cohere Transcribe 2 Nano · Q4 · 548 MB · 14 languages · Apache 2.0")
        Link("Review Nano model", destination: URL(string: "https://huggingface.co/onnx-community/cohere-transcribe-2.0-nano-ONNX")!)
        if modelLimit < nano.bytes {
          raiseLimit(1024)
        }
        Button("Download Nano") {
          start { try await download(nano.files[0], companions: Array(nano.files.dropFirst())) }
        }.disabled(modelLimit < nano.bytes)
      }
    }
    if scenario == nil, let starling = CaptionLab.pins {
      Section("Streaming with encoder cache") {
        Text("PengChengStarling · 340 MB · 8 languages · License unspecified")
        Link("Review Starling model and samples", destination: URL(string: "https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-ar_en_id_ja_ru_th_vi_zh-2025-02-10")!)
        if modelLimit < starling.bytes {
          raiseLimit(1024)
        }
        Button("Download Starling") {
          start { try await download(starling.files[0], companions: Array(starling.files.dropFirst())) }
        }.disabled(modelLimit < starling.bytes)
      }
    }
    if scenario == nil || scenario == .voice, let files = Scenario.voice.files {
      let bytes = files.reduce(UInt64(0)) { $0 + $1.bytes }
      Section("Text to speech · English") {
        Text("Xenova/mms-tts-eng · 115 MB · Base model CC BY-NC 4.0 · Noncommercial use only")
        Link("Review MMS voice license", destination: URL(string: "https://huggingface.co/facebook/mms-tts-eng")!)
        if modelLimit < bytes {
          raiseLimit(256)
        }
        Button("Download MMS voice") {
          start { try await download(files[0], companions: Array(files.dropFirst())) }
        }.disabled(modelLimit < bytes)
      }
    }
    if scenario == nil || scenario == .decision, let files = Scenario.decision.files {
      Section("Decision · English") {
        Text("Xenova/mobilebert-uncased-mnli · 28 MB including tokenizer · License unspecified")
        Link("Review MobileBERT model card", destination: URL(string: "https://huggingface.co/Xenova/mobilebert-uncased-mnli")!)
        Button("Download MobileBERT") {
          start { try await download(files[0], companions: Array(files.dropFirst())) }
        }
      }
    }
    if scenario == nil || scenario == .story, let files = Scenario.story.files {
      Section("Story completion") {
        Text("onnx-community/TinyStories-1M-ONNX · 16 MB including tokenizer · License unspecified")
        Link("Review model card", destination: URL(string: "https://huggingface.co/onnx-community/TinyStories-1M-ONNX")!)
        Button("Download TinyStories") {
          start {
            try await download(files[0], companions: Array(files.dropFirst()))
          }
        }
      }
    }
  }

  private func download(_ pin: HubArtifact, companions: [HubArtifact] = []) async throws {
    try HubInstaller.check([pin] + companions, budget: modelLimit)
    let progress = Progress(totalUnitCount: ([pin] + companions).reduce(0) { $0 + Int64($1.bytes) })
    transfer = progress
    defer { transfer = nil }
    let root = try await Library.install(hub: pin, companions: companions, progress: progress, budget: modelLimit)
    try await refresh(preferred: root)
  }

  private func select(_ entry: Entry?) {
    selected = entry
    ticket = billingTicket
    storyPrompt = "Once upon a time"
    weights = nil
    dimensions = [:]
    browser = nil
    hits = nil
    declaration = nil
    packageCheck = nil
    edits = [:]
    media = nil
    result = nil
    report = nil
    message = nil
    plan = nil
  }

  private func updateBudget() async {
    let request = UUID()
    budgetRequest = request
    let current = try? await ModelStore.shared.budget(Library.directory)
    guard budgetRequest == request else { return }
    budget = current
    diskBytes = Library.availableBytes()
  }

  private func changeQuota(_ limit: UInt64?) {
    start { try await ModelStore.shared.setLimit(limit, in: Library.directory) }
  }

  private func refresh(preferred: URL? = nil) async throws {
    let items = try await Library.entries()
    pending = try await playgroundDownloads.list()
    entries = items
    if let scenario {
      select(items.first { $0.matches(scenario) })
    } else {
      select(items.first { $0.id == preferred } ?? items.first)
    }
  }

  @ViewBuilder private func dependencies(_ entry: Entry, _ count: Int) -> some View {
    if entry.packaged {
      Text("Package default graph · weights checked at load")
    } else if entry.assembled {
      Text("External weights verified")
    } else if entry.source != nil {
      if count > 0 { Text("External weights required · \(count) tensors") }
      if let weights {
        if weights.files.isEmpty {
          Text("No external tensor files declared.")
        } else {
          Text("Files: \(weights.files.count) · \(weights.downloadBytes) bytes to download · reserve up to \(weights.additionalPeakBytes) bytes")
          ForEach(Array(weights.files.prefix(8).enumerated()), id: \.offset) { _, file in
            Text("\(file.url.lastPathComponent) · \(file.bytes) bytes")
          }
          if weights.files.count > 8 { Text("Plus \(weights.files.count - 8) more files") }
          Button("Install weights") {
            useModel(entry) {
              let progress = Progress(totalUnitCount: Int64(weights.downloadBytes))
              transfer = progress
              defer { transfer = nil }
              try await Library.complete(entry, group: weights, progress: progress)
              try await refresh(preferred: entry.id)
            }
          }
        }
      } else {
        Button("Check Hub weights") {
          useModel(entry) {
            guard let graph = try Library.storedPlan(in: entry.id) else { throw LabError("Reinstall the Hub graph.") }
            let group = try await HubGroup.plan(graph: graph, in: entry.id, maxBytes: modelLimit)
            try Task.checkCancellation()
            weights = group
          }
        }
      }
    } else if count > 0 {
      Text("Local file needs external weights. Import from Hugging Face or choose a self-contained model.")
    }
  }

  private var openTicket: ((String) -> Void)? {
    guard let destination = entries?.first(where: { $0.matches(.decision) }) else { return nil }
    return { text in
      select(destination)
      ticket = text
    }
  }

  private var openStory: ((String) -> Void)? {
    guard let destination = entries?.first(where: { $0.matches(.story) }) else { return nil }
    return { text in
      select(destination)
      storyPrompt = text
    }
  }

  @ViewBuilder private func library(_ entry: Entry) -> some View {
    if let captions = [CaptionLab.nano, CaptionLab.pins].compactMap({ $0 }).first(where: { entry.identities == $0.identities }) {
      if modelLimit < captions.bytes {
        raiseLimit(1024)
      } else {
        let plan: CaptionPlan = entry.matches(.captions)
          ? .nano(captions, entry.id) : .starling(captions, entry.id)
        CaptionLab(plan: plan, admission: admission,
                    start: { useModel(entry, $0) }, control: $speechControl).id(entry.id)
      }
    }
    if let voice = Synthesis.pins, entry.matches(.voice) {
      if modelLimit < voice.model.bytes + voice.vocab.bytes {
        raiseLimit(256)
      } else {
        SynthesisLab(capability: nil, render: { text in
          try await voice.render(root: entry.id, admission: admission, text: text)
        }, start: { useModel(entry, $0) })
          .id(entry.id)
      }
    }
    if let decision = Decision.pins, entry.matches(.decision) {
      DecisionLab(decision: decision, root: entry.id, admission: admission, start: { useModel(entry, $0) }, ticket: $ticket)
        .id(entry.id)
    }
    if let stories = Stories.pins, entry.matches(.story) {
      StoryLab(stories: stories, root: entry.id, admission: admission, start: { useModel(entry, $0) }, prompt: $storyPrompt)
        .id(entry.id)
    }
    if scenario == nil {
      Section("On this device") {
        Text(entry.label)
        if let url = entry.source { Text(url.absoluteString).font(.caption).textSelection(.enabled) }
        if entry.assembled && declaration == nil { Text("External weights installed") }
        Button("Inspect model") { useModel(entry) { try await inspect(entry, .source) } }
        Button("Delete from Models", role: .destructive) {
          start {
            try await entry.delete()
            try await refresh()
          }
        }
      }
    }
    if entry.packaged, let check = packageCheck {
      let details = !check.workflows.isEmpty ? "Package details" : "Text workflow unavailable"
      DisclosureGroup(check.canGenerate ? "Text workflow declared · execution untested" : details) {
        Text(check.details).font(.caption).textSelection(.enabled)
      }
      ForEach(check.workflows.indices, id: \.self) { i in
        let item = check.workflows[i]
        if let speech = item.speech {
          if PackageSpeech.supports(speech) {
            PackageSpeech(name: item.entry, capability: speech, open: entry.open, admission: admission, limit: Int(modelLimit),
                          start: { useModel(entry, $0) }, control: $speechControl).id(entry.id.appendingPathComponent(String(i)))
          } else {
            Text("Package needs \(speech.sampleRate) Hz and \(speech.windowSamples) samples per window. Use 8–192 kHz and windows up to 60 seconds or 960,000 samples, whichever is smaller.")
          }
        }
        if let policy = item.utterances, let name = item.entry {
          DisclosureGroup("Live transcription · " + name) {
            if policy.sampleRate == 16000, let required = policy.requiredSamples(in: check.workflows), required <= 960000 {
              CaptionLab(plan: .segmented({ try await entry.open() }, name, Int(modelLimit)), admission: admission,
                         start: { useModel(entry, $0) }, control: $speechControl)
            } else {
              Text("Live transcription requires a paired 16 kHz recognizer with both clip and recognition windows up to 60 seconds.")
            }
          }.id(entry.id.appendingPathComponent(String(i)))
        }
        if let profile = item.transducer, let name = item.entry {
          DisclosureGroup("Streaming transducer · " + name) {
            if profile.supportsCaptions {
              CaptionLab(plan: .installed({ try await entry.open() }, name, Int(modelLimit)), admission: admission,
                         start: { useModel(entry, $0) }, control: $speechControl)
            } else {
              Text("Playground needs 16 kHz audio and window and flush sizes up to 32000 samples.")
            }
          }.id(entry.id.appendingPathComponent(String(i)))
        }
        if let ctc = item.ctc {
          DisclosureGroup("CTC transcription · " + (item.entry ?? "Default")) {
            if ctc.sampleRate == 16_000 && ctc.maxSamples >= 1600 {
              SpeechLab(source: .package({ try await entry.open() }, item.entry, Int(modelLimit),
                                         Int(min(ctc.maxSamples, 160_000))),
                        admission: admission, openTicket: openTicket, openStory: openStory,
                        start: { useModel(entry, $0) }, control: $speechControl)
            } else {
              Text("This entry declares \(String(ctc.sampleRate)) Hz and \(String(ctc.maxSamples)) samples. Playground needs 16 kHz and at least 1600 samples.")
            }
          }.id(entry.id.appendingPathComponent(String(i)))
        }
        if let sampler = item.seededNormal {
          DisclosureGroup("Seeded sampling · " + (item.entry ?? "Default")) {
            SamplingLab(capability: sampler, sample: { seed in
              return try await Model.withInspected(entry.open(), maxLoadBytes: Int(modelLimit), admission: admission) { owner in
                return try await owner.prepareSeededNormal(entry: item.entry).sample(seed: seed)
              }
            }, start: { useModel(entry, $0) })
          }.id(entry.id.appendingPathComponent(String(i)))
        }
        if let capability = item.entailment {
          DisclosureGroup("Text entailment · " + (item.entry ?? "Default")) {
            ClaimLab(capability: capability, open: entry.open, entry: item.entry, limit: Int(modelLimit),
                     admission: admission, start: { useModel(entry, $0) })
          }.id(entry.id.appendingPathComponent(String(i)))
        }
        if let voice = item.synthesis {
          DisclosureGroup("Speech synthesis · " + (item.entry ?? "Default")) {
            if (8000...192000).contains(voice.sampleRate) {
              SynthesisLab(capability: voice, render: { text in
                try await SynthesisLab.synthesize(text, path: entry.open(), entry: item.entry,
                                                  limit: Int(modelLimit), admission: admission)
              }, start: { useModel(entry, $0) })
            } else {
              Text("Playback requires a sample rate between 8 and 192 kHz.")
            }
          }.id(entry.id.appendingPathComponent(String(i)))
        }
        if let task = item.imageTask {
          let source = VisionSource.package(entry.open, entry: item.entry, limit: Int(modelLimit))
          DisclosureGroup("Photo workflow · " + (item.entry ?? "Default") + " · " + item.contract) {
            switch task {
            case .classification:
              PhotoLab(source: source, admission: admission, openStory: openStory,
                       start: { useModel(entry, $0) }, capturing: $capturing)
            case .foreground:
              SegmentLab(source: source, admission: admission, start: { useModel(entry, $0) })
            }
          }.id(entry.id.appendingPathComponent(String(i)))
        }
        if let ports = item.tensors {
          WorkflowEditor(entry: entry, descriptor: item, form: WorkflowForm(ports: ports),
                         admission: admission, limit: Int(modelLimit), start: { useModel(entry, $0) })
            .id(entry.id.appendingPathComponent(String(i)))
        }
      }
      if check.canGenerate {
        if check.choices.isEmpty {
          PackageGeneration(entry: entry, choice: nil, limit: Int(modelLimit), admission: admission, start: { useModel(entry, $0) })
        } else {
          ForEach(check.choices, id: \.self) { choice in
            PackageGeneration(entry: entry, choice: choice, limit: Int(modelLimit), admission: admission,
                              start: { useModel(entry, $0) })
          }.id(entry.id)
        }
      }
    }
    if let pin = SpeechLab.pin, entry.identities == [pin.identity] {
      SpeechLab(source: .catalog(pin, entry.id), admission: admission, openTicket: openTicket, openStory: openStory,
                start: { useModel(entry, $0) }, control: $speechControl)
    }
    if let pin = KolamLab.pin, entry.identities == [pin.identity] {
      KolamLab(pin: pin, root: entry.id, admission: admission, start: { useModel(entry, $0) })
        .id(entry.id)
    }
    if let pin = SegmentLab.pin, entry.identities == [pin.identity] {
      SegmentLab(source: .catalog(pin, entry.id), admission: admission, start: { useModel(entry, $0) })
        .id(entry.id)
    }
    if let pin = PhotoLab.pin, entry.identities == [pin.identity] {
      PhotoLab(source: .catalog(pin, entry.id), admission: admission, openStory: openStory,
               start: { useModel(entry, $0) }, capturing: $capturing)
    }
    if let declaration {
      Section("Source declarations") {
        let opset = declaration.defaultOpset > 0 ? String(declaration.defaultOpset) : "unknown"
        Text("IR \(declaration.irVersion) · opset \(opset)")
        dependencies(entry, declaration.externalInitializerTensors)
        if declaration.externalInitializerTensors == 0 && result == nil {
          Text("Operator support and runtime memory remain unknown.")
        }
      }
    }
    if let signature = declaration?.signature {
      Section("Inputs · leave blank for zeros") {
        ForEach(editorSymbols(signature), id: \.self) { dim in
          HStack {
            Text("Size s\(-dim)")
            TextField("Size s\(-dim)", text: Binding(
              get: { dimensions[dim] ?? "1" },
              set: { dimensions[dim] = $0; result = nil; report = nil }))
              .keyboardType(.numberPad)
          }
        }
        ForEach(signature.inputs.indices, id: \.self) { i in
          let port = signature.inputs[i]
          Text(label(port) + (port.hasInitializer == true ? " · initializer" : ""))
          if port.hasInitializer != true {
            if let media, media.name == port.name {
              Text("Media attached · \(media.tensor.shape.description)")
              Button("Remove media") { self.media = nil; result = nil; report = nil }
            } else {
              TextField("Comma-separated values", text: Binding(
                get: { edits[port.name, default: ""] },
                set: { edits[port.name] = $0; result = nil; report = nil }))
              if media == nil, let format = MediaFormat(port) {
                MediaPicker(format: format, admission: admission, start: start) { tensor in
                  let feed = try MediaFeed(port, tensor)
                  dimensions.merge(feed.sizes) { _, new in new }
                  media = feed
                }
              }
            }
          }
        }
      }
      Section("Outputs") {
        ForEach(signature.outputs.indices, id: \.self) { i in Text(label(signature.outputs[i])) }
        Picker("Placement", selection: $choice) {
          ForEach(DeviceChoice.available, id: \.self) { Text($0.rawValue).tag($0) }
        }
        .accessibilityIdentifier("placement")
        .onChange(of: choice) { _ in result = nil; report = nil; message = nil }
        if choice == .prefer || choice == .require {
          Text("This build has no Core ML provider. Prefer allows CPU fallback. Require rejects the run.")
            .font(.footnote)
        }
        let payload = EditorPayload(signature, dimensions)
        Text(payload.summary).font(.footnote).accessibilityIdentifier("tensorPayload")
        let missing = !entry.packaged && !entry.assembled && ((declaration?.externalInitializerTensors ?? 0) > 0
          || !(weights?.files.isEmpty ?? true))
        Button("Check placement") { useModel(entry) { try await inspect(entry, .placement) } }
          .disabled(missing)
        Button("Run locally") { useModel(entry) { try await inspect(entry, .run) } }
          .disabled(missing || payload.blocked)
        Button("Measure 5 runs") { useModel(entry) { try await inspect(entry, .measure) } }
          .disabled(missing || payload.blocked)
        Button("Measure 51 runs") { useModel(entry) { try await inspect(entry, .extended) } }
          .disabled(missing || payload.blocked)
        Button("Compare 5 runs with CPU") { useModel(entry) { try await inspect(entry, .compare) } }
          .disabled(missing || payload.blocked)
        Button("Estimate activations · 1 run") { useModel(entry) { try await inspect(entry, .activations) } }
          .disabled(missing || payload.blocked)
        if let result { Text(result).textSelection(.enabled).accessibilityIdentifier("modelResult") }
      }
      if let report {
        Section("Local measurements") {
          Text(report.summary).monospacedDigit().accessibilityIdentifier("runMeasurements")
          Text(report.cpuReference == nil
            ? "One session, same inputs. Native times exclude transfer to the app. Only the final output is shown."
            : "Selected session first, then CPU. Same inputs. Float32 tolerance 1e-5 + 1e-4 × |CPU|. Other outputs must match exactly. Random or stateful results may differ.")
            .font(.footnote)
          if let payload = try? JSONEncoder().encode(report) {
            ShareLink("Share diagnostics", item: String(decoding: payload, as: UTF8.self))
          }
        }
      }
    }
  }

  private enum Inspection { case source, placement, run, measure, extended, compare, activations }

  private func inspect(_ selected: Entry, _ mode: Inspection) async throws {
    let count = mode == .extended ? 51 : (mode == .measure || mode == .compare ? 5 : 1)
    let measure = count > 1
    let path = try await selected.open()
    if mode == .source {
      let graph: ModelDeclaration?
      var details: [String] = []
      do {
        graph = try await Session.inspect(path, maxLoadBytes: graphLimit)
      } catch {
        guard selected.packaged else { throw error }
        graph = nil
        details.append("Default graph: \(error.localizedDescription)")
      }
      if selected.packaged {
        try Task.checkCancellation()
        var choices: [Model.GenerationChoice] = []
        var workflows: [Model.Descriptor] = []
        do {
          try await Model.withInspected(path, maxLoadBytes: Int(modelLimit), admission: admission) { inspected in
            choices = inspected.generationChoices
            workflows = inspected.descriptors.filter { $0.tensors != nil || $0.imageTask != nil || $0.synthesis != nil || $0.entailment != nil || $0.seededNormal != nil || $0.ctc != nil || $0.transducer != nil || $0.speech != nil || $0.utterances != nil }
            for item in inspected.descriptors {
              for (name, view) in item.generation where view.reason != nil {
                details.append("\(name) · \(view.reason ?? view.status)")
              }
              let status = item.availability.reason ?? "Ready to prepare"
              details.append("\(item.entry ?? "Default") · \(item.contract) v\(item.version) · \(status)")
            }
          }
        } catch {
          details.append("Workflow inspection failed. " + error.localizedDescription)
        }
        try Task.checkCancellation()
        var available = !choices.isEmpty
        if choices.isEmpty {
          do {
            try await Model.checkTextGeneration(path)
            available = true
          } catch { details.append(error.localizedDescription) }
        }
        try Task.checkCancellation()
        packageCheck = (choices, available, details.joined(separator: "\n"), workflows)
      }
      media = nil
      declaration = graph
      return
    }
    let choice = self.choice
    let graphLimit = self.graphLimit
    let before = measure ? try HostConditions(admission) : nil
    let sampleLoad = measure || mode == .placement || mode == .activations
    let baseline = sampleLoad ? ProcessMemory.read() : nil
    let session = try await Session.load(path, diagnostics: sampleLoad, maxLoadBytes: graphLimit, placement: choice.policy, admission: admission)
    do {
      let loaded = sampleLoad ? ProcessMemory.read() : nil
      var memorySamples: [ProcessMemory] = []
      guard let declaration else { throw LabError("Inspect the model before running it.") }
      let evidence = try await session.preparationReport()
      if mode == .placement {
        await session.close()
        try Task.checkCancellation()
        var summary = evidence.summary
        if let baseline, let loaded {
          summary += "\n" + RunMemory(beforeLoad: baseline, afterLoad: loaded, afterRuns: []).loadSummary
        }
        result = summary
        return
      }
      let planning = mode == .activations ? try await session.enableActivationMemoryPlan() : false
      let ports = declaration.usingDefaults(evidence.signature)
      let inputs = try feeds(declaration.signature, ports, edits, dimensions, media: media)
      let defaults = edits.isEmpty && dimensions.isEmpty && media == nil
      let names = ports.outputs.map(\.name)
      var outputs: [String: Tensor] = [:]
      var samples: [Int64] = []
      var last: SessionDiagnostics?
      for _ in 0..<count {
        try Task.checkCancellation()
        outputs.removeAll()
        outputs = try await session.run(inputs, outputs: names)
        if measure || mode == .activations { memorySamples.append(.read()) }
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
        if let type = EditorType(rawValue: tensor.dataType) {
          text += "\n" + type.preview(tensor.bytes)
        }
        return text
      }.joined(separator: "\n")
      var history = ""
      if let last, let before, let baseline, let loaded {
        let after = try HostConditions(admission)
        let reference: CPUReference?
        if mode == .compare {
          await session.close()
          reference = try await CPUReference.measure(path: path, limit: graphLimit, host: admission,
                                                     inputs: inputs, names: names, candidate: outputs, count: count)
        } else { reference = nil }
        try Task.checkCancellation()
        let check = before.assessment(against: [after] + (reference.map { [$0.before, $0.after] } ?? []))
        let replay = check != "grantChanged" && reference != nil && defaults && (choice == .automatic || choice == .cpu)
          ? Replay(path, limit: graphLimit, inputs: inputs, names: names) : nil
        if let replay, let reference, check == "matched" {
          history = (try? await ValidationHistory.shared.compare(replay, report: evidence, stats: last,
                                                               before: before, agrees: reference.agrees)) ?? ""
        }
        try Task.checkCancellation()
        report = Measurement(
          conditionCheck: check, requestedPlacement: choice.rawValue, cpuReference: reference, replay: replay,
          osVersion: UIDevice.current.systemVersion, runtime: Session.runtimeVersion,
          samplesNanoseconds: samples, warm: WarmLatency(samples: samples), session: last,
          before: before, after: after,
          memory: RunMemory(beforeLoad: baseline, afterLoad: loaded, afterRuns: memorySamples))
      }
      var summary = evidence.routeSummary + history
      if mode == .activations, let baseline, let loaded {
        let stats = try await session.diagnostics()
        let memory = RunMemory(beforeLoad: baseline, afterLoad: loaded, afterRuns: memorySamples)
        summary += "\n" + memory.activationSummary(stats.plannedActivationBytes, planning: planning)
      }
      try Task.checkCancellation()
      result = "\(summary)\n\(previewText)"
    } catch {
      await session.close()
      throw error
    }
    await session.close()
  }

  private func useModel(_ entry: Entry, _ operation: @escaping @MainActor () async throws -> Void) {
    let root = entry.id
    start {
      guard root == selected?.id else { throw LabError("Select a saved model.") }
      try await ModelStore.shared.withLease(root, operation)
    }
  }

  private func start(_ operation: @escaping @MainActor () async throws -> Void) {
    message = nil
    result = nil
    report = nil
    job = Task {
      defer { job = nil }
      do { try await operation() }
      catch is CancellationError {}
      catch { message = error.localizedDescription }
      if let items = try? await playgroundDownloads.list() { pending = items }
      await updateBudget()
    }
  }
}

private struct MediaPicker: View {
  let format: MediaFormat
  let admission: ConcurrencyLimiter
  let start: (@escaping @MainActor () async throws -> Void) -> Void
  let attach: (Tensor) throws -> Void
  @State private var item: PhotosPickerItem?
  @State private var pickAudio = false

  var body: some View {
    DisclosureGroup("Use media input") {
      Text(format.description).font(.caption)
      Text("Overrides typed values while attached and sets shared sizes. Check the model’s preprocessing requirements.").font(.caption)
      if format == .waveform {
        Button("Attach sample WAV") { audio(nil) }
        Button("Attach WAV") { pickAudio = true }
          .fileImporter(isPresented: $pickAudio, allowedContentTypes: [.wav]) { audio($0) }
      } else {
        Button("Attach sample photo") { photo(nil) }
        PhotosPicker("Attach photo", selection: $item, matching: .images)
          .onChange(of: item) { selected in
            if let selected { item = nil; photo(selected) }
          }
      }
    }
  }

  private func audio(_ selection: Result<URL, Error>?) {
    start {
      let url = try selection?.get() ?? Speech.resource("brother.wav")
      let tensor = try await Task.detached { try Speech.waveform(url) }.value
      try Task.checkCancellation()
      try attach(tensor)
    }
  }

  private func photo(_ item: PhotosPickerItem?) {
    start {
      let tensor: Tensor
      switch format {
      case .rgb(let w, let h): tensor = try await Photo.load(item, width: w, height: h).rgb
      case .imageNet: tensor = try await Photo.load(item).normalized(admission: admission)
      case .waveform: return
      }
      try Task.checkCancellation()
      try attach(tensor)
    }
  }
}

private struct PackageGeneration: View {
  let entry: Entry
  let choice: Model.GenerationChoice?
  let limit: Int
  let admission: ConcurrencyLimiter
  let start: (@escaping @MainActor () async throws -> Void) -> Void
  @State private var requested = 128
  private var outputLimit: Int { min(requested, choice?.maxRows ?? 128) }
  @State private var expanded = false
  @State private var chat = false
  @State private var history: [ChatMessage] = []
  @State private var prompt = ""
  @State private var response = ""
  @State private var status = ""
  @State private var timing: StreamTiming?
  @Environment(\.scenePhase) private var phase

  var body: some View {
    Section(choice.map { "Text generation · " + $0.name } ?? "Text generation") {
      if expanded {
        if choice?.chat != false {
          Toggle("Use chat template", isOn: Binding(get: { chat }, set: { value in
            chat = value
            clearConversation()
          }))
        }
        Text(chat ? "Each turn sends the full conversation. Switching modes or leaving the foreground clears it."
          : "Enter a formatted prompt for this decoder.").font(.footnote)
        if !history.isEmpty {
          Button("Clear conversation") { clearConversation() }
          ForEach(Array(history.enumerated()), id: \.offset) { index, message in
            VStack(alignment: .leading) {
              Text(message.role == .user ? "You" : "Assistant").font(.caption.bold())
              Text(message.content).textSelection(.enabled).accessibilityIdentifier("turn-\(index)")
            }
          }
        }
        TextField(chat ? "Message" : "Raw prompt", text: Binding(get: { prompt }, set: {
          prompt = $0; response = ""; status = ""; timing = nil
        }))
          .textInputAutocapitalization(.never).autocorrectionDisabled().accessibilityIdentifier("generationInput")
        if let choice {
          Menu("Output limit · \(outputLimit) tokens") {
            ForEach([1, 2, 4, 8, 16, 32, 64, 128].filter { $0 <= choice.maxRows }, id: \.self) { count in
              Button(String(count)) { requested = count }
            }
          }
          Text("Prompt and output share \(choice.maxRows) rows. Reduce the limit for longer prompts.").font(.caption)
        }
        Button("Generate up to \(outputLimit) tokens") { start { try await generate() } }
          .disabled(prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
        if !response.isEmpty { Text(response).textSelection(.enabled) }
        if !status.isEmpty { Text(status).font(.caption) }
        if let timing { Text(timing.summary).font(.caption).accessibilityIdentifier("packageTiming") }
      } else {
        Button("Try text generation") { expanded = true }
      }
    }.onChange(of: phase) {
      if $0 == .background { clearConversation() }
    }.onAppear {
      if let choice, !expanded {
        expanded = true
        chat = choice.chat
      }
    }
  }

  private func clearConversation() {
    history = []
    prompt = ""
    response = ""
    status = ""
    timing = nil
  }

  @MainActor private func consume(_ events: StreamEvents<TokenEvent>, started: ContinuousClock.Instant) async throws -> StreamTiming {
    let result = try await StreamTiming.consume(events, started: started, admission: admission) { text in
      if !Task.isCancelled { response = text }
    }
    status = result.stopped ? "Finished · EOS" : "Finished · token limit"
    return result
  }

  @MainActor private func run(_ choice: Model.GenerationChoice, url: URL, started: ContinuousClock.Instant) async throws -> StreamTiming {
    return try await Model.withInspected(url, maxLoadBytes: limit, admission: admission) { owner in
      let program = try await owner.prepareTensors(entry: choice.program)
      try checkAdmission()
      status = "Generating…"
      let result: StreamTiming
      if chat {
        let options = ChatOptions(maxRenderedBytes: 65536, maxOperations: 1000000)
        result = try await program.withChat(history + [.init(.user, prompt)], interface: choice.name,
          options: options, maxPromptTokens: 8192, maxNewTokens: outputLimit, outputBytes: 1 << 20) { events in
          try await consume(events, started: started)
        }
      } else {
        result = try await program.withTokens(prompt, interface: choice.name, maxPromptTokens: 8192,
          maxNewTokens: outputLimit, outputBytes: 1 << 20, rendering: .generated) { events in
          try await consume(events, started: started)
        }
      }
      return result
    }
  }

  private func checkAdmission() throws {
    try Task.checkCancellation()
    guard try admission.snapshot().limit > 0 else {
      throw LabError("Generation paused. Return to the foreground and retry.")
    }
  }

  @MainActor private func generate() async throws {
    response = ""
    timing = nil
    let started = ContinuousClock.now
    var measured = StreamTiming()
    status = "Loading decoder…"
    do {
      let url = try await entry.open()
      try checkAdmission()
      if let choice {
        measured = try await run(choice, url: url, started: started)
      } else {
        try await Model.withDecoder(url) { model in
          try checkAdmission()
          status = "Generating…"
          let stream = chat ? model.chat(history + [.init(.user, prompt)], maxNewTokens: 128)
            : model.generate(prompt, maxNewTokens: 128)
          for try await event in stream {
            try checkAdmission()
            switch event {
            case .token(_, let text):
              measured.record(at: (ContinuousClock.now - started) / .seconds(1), hasText: !text.isEmpty)
              response += text
            case .finished(let reason): status = "Finished · " + (reason == .eos ? "EOS" : String(describing: reason))
            }
          }
        }
      }
      try Task.checkCancellation()
      if chat {
        history.append(contentsOf: [.init(.user, prompt), .init(.assistant, response)])
        prompt = ""
        response = ""
      }
      timing = measured
    } catch {
      status = Task.isCancelled ? "Stopped" : error.localizedDescription
    }
  }
}

private struct WorkflowEditor: View {
  let entry: Entry
  let descriptor: Model.Descriptor
  let form: WorkflowForm
  let admission: ConcurrencyLimiter
  let limit: Int
  let start: (@escaping @MainActor () async throws -> Void) -> Void
  @Environment(\.scenePhase) private var phase
  @State private var media: [String: Tensor] = [:]
  @State private var sizes: [WorkflowForm.Axis: String] = [:]
  @State private var edits: [String: String] = [:]
  @State private var result = ""

  var body: some View {
    DisclosureGroup("Tensor workflow · \(descriptor.entry ?? "Default") · \(descriptor.contract)") {
      Text("Enter comma-separated values. Blank required inputs use zeros. Blank optional inputs use package defaults.")
        .font(.footnote)
      ForEach(form.axes, id: \.self) { axis in
        HStack {
          Text("Size \(axis.label)")
          TextField("Size \(axis.label)", text: Binding(
            get: { sizes[axis] ?? "1" }, set: { sizes[axis] = $0; result = "" }))
            .keyboardType(.numberPad)
        }
      }
      ForEach(form.ports.inputs.keys.sorted(), id: \.self) { name in
        let port = form.ports.inputs[name]!
        Text(form.label(name, port))
        if let tensor = media[name] {
          Text("Media attached · \(tensor.shape.description)")
          Button("Remove media") { media[name] = nil; result = "" }
        } else {
          TextField("Values for \(name)", text: Binding(
            get: { edits[name] ?? "" }, set: { edits[name] = $0; result = "" }))
          if let format = MediaFormat(port) {
            MediaPicker(format: format, admission: admission, start: start) { tensor in
              var next = media
              next[name] = tensor
              sizes.merge(try form.bindings(next)) { _, new in new }
              media = next
              result = ""
            }
          }
        }
      }
      ForEach(form.ports.outputs.keys.sorted(), id: \.self) { name in
        Text("Output · " + form.label(name, form.ports.outputs[name]!)).font(.caption)
      }
      Button("Run tensor workflow") { start { try await run() } }
        .disabled(form.ports.outputs.isEmpty)
      if !result.isEmpty {
        Text(result).font(.system(.footnote, design: .monospaced))
          .textSelection(.enabled).accessibilityIdentifier("workflowResult")
      }
    }
    .onChange(of: phase) { value in
      if value == .background && !media.isEmpty { media = [:]; result = "" }
    }
  }

  @MainActor private func run() async throws {
    result = ""
    let inputs = try form.feeds(edits, sizes, media: media)
    let names = form.ports.outputs.keys.sorted()
    try await Model.withInspected(entry.open(), maxLoadBytes: limit, admission: admission) { owner in
      let model = try await owner.prepareTensors(entry: descriptor.entry, contract: descriptor.contract,
                                                 version: descriptor.version)
      let outputs = try await model.run(inputs, outputs: names)
      try Task.checkCancellation()
      result = try names.map { name in
        guard let value = outputs[name] else { throw LabError("Missing workflow output \(name). Inspect the package again.") }
        let preview = EditorType(rawValue: value.dataType)?.preview(value.bytes) ?? "\(value.bytes.count) bytes"
        return "\(name) \(value.shape) · \(preview)"
      }.joined(separator: "\n")
    }
  }
}
