import NXRT
import SwiftUI

private enum Graph: String, CaseIterable {
  case sum = "Accumulator"
  case attention = "KV attention"

  var file: String { self == .sum ? "accumulator.onnx" : "history.onnx" }
  var port: String { self == .sum ? "prior" : "history" }
  var output: String { self == .sum ? "sum" : "y" }
  var instructions: String {
    switch self {
    case .sum: "Start at 3. Each step feeds the previous total back into the graph."
    case .attention: "Append [2, 4], then [0, 0]. The zero query returns the mean of all rows. Limit 8 rows."
    }
  }

  func inputs(_ first: Bool) -> [String: Tensor] {
    switch self {
    case .sum: ["delta": Tensor([first ? 2 : -1], shape: [1])]
    case .attention: ["x": Tensor(first ? [2, 4] : [0, 0], shape: [1, 1, 1, 2])]
    }
  }
}

private struct Version {
  let pin: StateValue
  let step: Int
  let value: String
  var summary: String { "Step \(step) · \(value)" }
}

struct StateLab: View {
  let admission: ConcurrencyLimiter
  let accepting: Bool
  @Environment(\.scenePhase) private var phase
  @State private var graph = Graph.sum
  @State private var visible = false

  var body: some View {
    NavigationStack {
      ScrollView {
        VStack(alignment: .leading, spacing: 18) {
          Picker("Model", selection: $graph) {
            ForEach(Graph.allCases, id: \.self) { Text($0.rawValue).tag($0) }
          }.pickerStyle(.segmented)
          Text(graph.instructions)
          if visible && accepting && phase != .background {
            StateRun(graph: graph, admission: admission).id(graph)
          }
          #if DEBUG
          if ProcessInfo.processInfo.arguments.contains("-testMemoryWarning") {
            Button("Simulate memory warning") {
              NotificationCenter.default.post(name: UIApplication.didReceiveMemoryWarningNotification, object: nil)
            }
          }
          #endif
          Divider()
          Text("Offline · Native CPU").font(.subheadline.bold())
          Text("Switching models, leaving this tab or backgrounding the app clears both versions.")
            .font(.footnote).foregroundStyle(.secondary)
        }.padding()
      }
      .navigationTitle("State Lab")
      .onAppear { visible = true }
      .onDisappear { visible = false }
    }
  }
}

private struct StateRun: View {
  let graph: Graph
  let admission: ConcurrencyLimiter
  @State private var session: InvocationSession?
  @State private var current: Version?
  @State private var saved: Version?
  @State private var failure: String?
  @State private var job: Task<Void, Never>?
  @State private var revision = 0

  var body: some View {
    VStack(alignment: .leading, spacing: 14) {
      if let current {
        Text(current.summary).font(.title2.bold().monospacedDigit())
        if let saved { Text("Saved · " + saved.summary).foregroundStyle(.secondary) }
        if graph == .attention && current.step == 8 {
          Text("History full. Restore a shorter prefix or reset.")
        } else {
          HStack {
            Button(graph == .sum ? "Add 2" : "Append [2, 4]") { advance(true) }
            Button(graph == .sum ? "Subtract 1" : "Append [0, 0]") { advance(false) }
          }.buttonStyle(.borderedProminent).disabled(job != nil)
        }
      } else if failure == nil { ProgressView("Opening graph") }
      if let failure { Text(failure).foregroundStyle(.red) }
    }
    .frame(maxWidth: .infinity, alignment: .leading)
    .padding()
    .background(.thinMaterial, in: RoundedRectangle(cornerRadius: 16))
    VStack(alignment: .leading, spacing: 14) {
      HStack {
        Button("Save branch") { saved = current }
          .disabled(current == nil || job != nil)
        Button("Restore branch") { current = saved; failure = nil }
          .disabled(saved == nil || job != nil)
      }.buttonStyle(.bordered)
      Button("Reset state") { release(); revision += 1 }
      Text("Save keeps one immutable version. Restore it to try another input from that point.")
        .font(.footnote).foregroundStyle(.secondary)
    }
    .task(id: revision) { await open() }
    .onDisappear { release() }
  }

  private func open() async {
    do {
      guard let file = Bundle.main.url(forResource: graph.file, withExtension: "textproto") else {
        throw CocoaError(.fileNoSuchFile)
      }
      let owner = try StateOwner(graph == .sum ? .tensorBundle : .kvCache(capacity: 8))
      let run = try await InvocationSession.load(file, owners: [graph.port: owner], admission: admission)
      let pin: StateValue
      if graph == .sum {
        pin = try await run.initial(graph.port, fields: ["total": Tensor([3], shape: [1])])
      } else {
        pin = try await run.empty(graph.port)
      }
      try Task.checkCancellation()
      session = run
      current = Version(pin: pin, step: 0, value: graph == .sum ? "3" : "Empty")
    } catch is CancellationError {
    } catch {
      if !Task.isCancelled { failure = error.localizedDescription }
    }
  }

  private func advance(_ first: Bool) {
    guard let current, let session, job == nil else { return }
    failure = nil
    job = Task {
      defer { if !Task.isCancelled { job = nil } }
      do {
        let result = try await session.invoke(graph.inputs(first), states: [graph.port: current.pin],
                                              outputs: [graph.output], successors: ["next"])
        guard let pin = result.states["next"], let tensor = result.tensors[graph.output] else {
          throw CocoaError(.fileReadCorruptFile)
        }
        let text = try tensor.floats().map { String(format: "%.3g", $0) }.joined(separator: ", ")
        try Task.checkCancellation()
        self.current = Version(pin: pin, step: current.step + 1, value: text)
      } catch {
        if !Task.isCancelled { failure = error.localizedDescription }
      }
    }
  }

  private func release() {
    job?.cancel()
    job = nil
    current = nil
    saved = nil
    failure = nil
    if let session { Task { await session.close() } }
    session = nil
  }
}
