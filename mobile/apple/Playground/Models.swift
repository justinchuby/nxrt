import Foundation
import NXRT
import NXRTHub
import SwiftUI
import UniformTypeIdentifiers

private struct LabError: LocalizedError {
  let message: String
  var errorDescription: String? { message }
  init(_ message: String) { self.message = message }
}

// A single user-managed slot. Publish the payload and its origin together.
private enum Slot {
  static let root = URL.applicationSupportDirectory.appendingPathComponent("ModelLab")
  static let limit: UInt64 = 64 * 1024 * 1024
  static let pin = "hub.json"
  static let local = "local.onnx"
  static var exists: Bool { FileManager.default.fileExists(atPath: root.path) }

  static func inspect(_ plan: HubArtifact) async throws -> InstallReport {
    let values = try? URL(fileURLWithPath: NSHomeDirectory()).resourceValues(forKeys: [.volumeAvailableCapacityKey])
    let budget = values?.volumeAvailableCapacity.flatMap { UInt64(exactly: $0) }
    return try plan.inspectInstall(availableBytes: budget)
  }

  static func install(hub: HubArtifact?, localFile: URL?) async throws {
    let fm = FileManager.default
    let stage = root.deletingLastPathComponent().appendingPathComponent(UUID().uuidString)
    try fm.createDirectory(at: stage, withIntermediateDirectories: true)
    defer { try? fm.removeItem(at: stage) }
    var staging = stage
    var flags = URLResourceValues()
    flags.isExcludedFromBackup = true
    try staging.setResourceValues(flags)
    if let hub {
      let report = try await inspect(hub)
      guard (report.shortfallBytes ?? 0) == 0 else { throw LabError(report.explanation) }
      try await hub.download(to: stage)
      try hub.descriptor.write(to: stage.appendingPathComponent(pin))
    } else if let source = localFile {
      let scoped = source.startAccessingSecurityScopedResource()
      defer { if scoped { source.stopAccessingSecurityScopedResource() } }
      guard source.pathExtension.lowercased() == "onnx" else {
        throw LabError("Choose a self-contained binary .onnx file.")
      }
      let input = try FileHandle(forReadingFrom: source)
      defer { try? input.close() }
      let path = stage.appendingPathComponent(local)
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
  }

  static func storedPlan() async throws -> HubArtifact? {
    let descriptor = root.appendingPathComponent(pin)
    if FileManager.default.fileExists(atPath: descriptor.path) {
      return try HubArtifact(descriptor: Data(contentsOf: descriptor), maxBytes: limit)
    }
    return nil
  }

  static func open() async throws -> URL {
    if let plan = try await storedPlan() { return try plan.open(in: root) }
    return root.appendingPathComponent(local)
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
private struct Measurement: Encodable {
  let schema = "nxrt.mobile.run.v1"
  let platform = "iOS"
  let osVersion: String
  let runtime: String
  let samplesNanoseconds: [Int64]
  let session: SessionDiagnostics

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
  @State private var choice = DeviceChoice.automatic
  @Environment(\.scenePhase) private var phase
  @State private var report: Measurement?
  @State private var repo = "onnxmodelzoo/mnist-12"
  @State private var revision = "main"
  @State private var filename = "mnist-12.onnx"
  @State private var storage = ""
  @State private var plan: HubArtifact?
  @State private var installed = Slot.exists
  @State private var picker = false
  @State private var source = ""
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
          Text("One offline model · 64 MiB file limit")
          Text("Use trusted, self-contained ONNX files. Check the license before downloading. File size does not predict runtime memory.").font(.footnote)
          if let message { Text(message).foregroundStyle(.red).textSelection(.enabled) }
          if job != nil { Button("Cancel") { job?.cancel() } }
        }
        Group {
          if installed { library } else { sources }
        }.disabled(job != nil)
      }
      .navigationTitle("Models")
      .fileImporter(isPresented: $picker, allowedContentTypes: [.data]) { choice in
        start {
          try await Slot.install(hub: nil, localFile: choice.get())
          installed = true
        }
      }
      .onDisappear { job?.cancel() }
      .onChange(of: phase) { if $0 == .background { job?.cancel() } }
      .onAppear { installed = Slot.exists }
    }
  }

  @ViewBuilder private var sources: some View {
    Section("Hugging Face") {
      if let plan {
        Text(plan.url.absoluteString).font(.caption).textSelection(.enabled)
        Text(storage)
        Text("Execution unknown. Inspect after installation to check inputs and dependencies.")
        Button("Install model") {
          start {
            try await Slot.install(hub: plan, localFile: nil)
            installed = true
            self.plan = nil
          }
        }
        Button("Change file") { self.plan = nil }
      } else {
        Group {
          TextField("Repository", text: $repo)
          TextField("Revision", text: $revision)
          TextField("File path", text: $filename)
        }.textInputAutocapitalization(.never).autocorrectionDisabled()
        Button("Check Hub file") {
          start {
            guard filename.lowercased().hasSuffix(".onnx") else { throw LabError("Select a binary .onnx file.") }
            let pin = try await HubArtifact.resolve(repository: repo, revision: revision, filename: filename, maxBytes: Slot.limit)
            storage = try await Slot.inspect(pin).explanation
            plan = pin
          }
        }
      }
    }
    Section { Button("Choose local ONNX") { picker = true } }
  }

  @ViewBuilder private var library: some View {
    Section("On this device") {
      Text(source).font(.caption).textSelection(.enabled)
        .task {
          do { source = try await Slot.storedPlan()?.url.absoluteString ?? "Local ONNX file" }
          catch { source = "Cannot read the saved source. Inspect for details." }
        }
      Button("Inspect model") { start { try await inspect(run: false) } }
      Button("Delete from Models", role: .destructive) {
        start {
          try FileManager.default.removeItem(at: Slot.root)
          installed = false
          declaration = nil
          signature = nil
          edits = [:]
          plan = nil
        }
      }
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
    let path = try await Slot.open()
    if !run {
      let source = try await Session.inspect(path, maxLoadBytes: Int(Slot.limit))
      declaration = source
      signature = source.signature
      return
    }
    let session = try await Session.load(path, diagnostics: measure, maxLoadBytes: Int(Slot.limit), placement: choice.policy)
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
      if let last {
        report = Measurement(osVersion: UIDevice.current.systemVersion, runtime: Session.runtimeVersion, samplesNanoseconds: samples, session: last)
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
