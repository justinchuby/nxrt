import NXRT
import SwiftUI

enum PlaygroundStyle {
  static let ink = Color(uiColor: UIColor { traits in
    traits.userInterfaceStyle == .dark
      ? UIColor(red: 0.65, green: 0.70, blue: 1, alpha: 1)
      : UIColor(red: 0.23, green: 0.29, blue: 0.84, alpha: 1)
  })
  static let paper = Color(uiColor: UIColor { traits in
    traits.userInterfaceStyle == .dark ? .systemGroupedBackground
      : UIColor(red: 0.973, green: 0.972, blue: 0.961, alpha: 1)
  })
}

@main
struct PlaygroundApp: App {
  var body: some Scene {
    WindowGroup { PlaygroundRoot().tint(PlaygroundStyle.ink) }
  }
}

/// Each scene controls only its own sessions. A warning retires this grant
/// permanently so work from the old view tree cannot resume with the new one.
private struct PlaygroundRoot: View {
  @Environment(\.scenePhase) private var phase
  @State private var admission: ConcurrencyLimiter?
  @State private var accepting = false
  @State private var warning: String?
  @StateObject private var handoff = TextHandoff()
  @State private var recovery: Task<Void, Never>?

  var body: some View {
    VStack(spacing: 0) {
      if handoff.text != nil {
        HStack {
          Text("Text ready. Choose a text input before leaving the app.").font(.footnote)
          Spacer()
          Button("Discard text") { handoff.text = nil }
        }.padding(.horizontal).padding(.vertical, 8).background(.regularMaterial)
      }
      if let warning {
        ScrollView {
          VStack(spacing: 16) {
            Text("Inference paused").font(.title.bold())
            Text(warning)
            Button("Start fresh") { open() }.buttonStyle(.borderedProminent).disabled(phase != .active)
          }.padding()
        }
      } else if let admission {
        TabView {
          Explore(admission: admission).tabItem { Label("Explore", systemImage: "square.grid.2x2.fill") }
          NavigationStack { Models(admission: admission) }.tabItem { Label("Models", systemImage: "shippingbox") }
          StateLab(admission: admission, accepting: accepting).tabItem { Label("State Lab", systemImage: "arrow.triangle.branch") }
          TensorLab(admission: admission).tabItem { Label("Tensor Lab", systemImage: "waveform.path.ecg") }
        }
      } else {
        ProgressView().onAppear { open() }
      }
    }
    .environmentObject(handoff)
    .onChange(of: phase) {
      if $0 == .background { handoff.text = nil }
      refresh()
    }
    .onReceive(NotificationCenter.default.publisher(for: UIApplication.didReceiveMemoryWarningNotification)) { _ in
      handoff.text = nil
      recovery?.cancel()
      do {
        try admission?.setLimit(0)
        warning = "Memory pressure stopped new work. Temporary inputs and State Lab branches were cleared. Installed models are still available."
      } catch { warning = error.localizedDescription }
      accepting = false
      admission = nil
    }
    .onReceive(NotificationCenter.default.publisher(for: ProcessInfo.thermalStateDidChangeNotification)) { _ in refresh() }
    .onReceive(NotificationCenter.default.publisher(for: .NSProcessInfoPowerStateDidChange)) { _ in refresh() }
    .onDisappear { recovery?.cancel() }
  }

  private func open() {
    do {
      admission = try ConcurrencyLimiter(limit: 0)
      warning = nil
      refresh()
    } catch { warning = error.localizedDescription }
  }

  private var constrained: Bool {
    let info = ProcessInfo.processInfo
    return info.isLowPowerModeEnabled || info.thermalState == .serious || info.thermalState == .critical
  }

  private func refresh() {
    recovery?.cancel()
    guard let admission else { return }
    do {
      if phase == .background {
        accepting = false
        try admission.setLimit(0)
      } else if constrained {
        try admission.setLimit(1)
      } else if try admission.snapshot().limit < 2 {
        try admission.setLimit(1)
        recovery = Task {
          do {
            try await Task.sleep(for: .seconds(10))
            try Task.checkCancellation()
            guard phase != .background, !constrained else { return }
            try admission.setLimit(2)
          } catch is CancellationError {
          } catch { warning = error.localizedDescription }
        }
      }
      // SwiftUI can mount the child before this scene's phase callback.
      // Publish readiness only after the native grant has been restored.
      accepting = phase != .background
    } catch { warning = error.localizedDescription }
  }
}

private struct TensorLab: View {
  let admission: ConcurrencyLimiter
  @Environment(\.scenePhase) private var phase
  @Environment(\.dynamicTypeSize) private var typeSize
  private var controls: AnyLayout {
    typeSize.isAccessibilitySize ? AnyLayout(VStackLayout(alignment: .leading)) : AnyLayout(HStackLayout())
  }
  @State private var input: [Float] = [-1, 0, 2, 3]
  @State private var output: [Float]?
  @State private var failure: String?
  @State private var running = true

  var body: some View {
    NavigationStack {
      Form {
        Section {
          Label("ReLU", systemImage: "waveform.path.ecg")
            .font(.title2.bold())
          Text(
            "This ONNX graph runs on your CPU. Try changing a negative number to see which values pass through."
          )
          Text("Float32  ·  1 × 4  ·  Offline")
            .foregroundStyle(.secondary)
        }
        Section("Input X") {
          ForEach(input.indices, id: \.self) { i in
            controls {
              Text("x\(i + 1)").foregroundStyle(.secondary).accessibilityHidden(true)
              Slider(value: $input[i], in: -10...10, step: 1)
                .accessibilityLabel("Input \(i + 1)")
                .accessibilityValue(input[i].formatted())
              Text(input[i], format: .number)
                .monospacedDigit()
                .accessibilityHidden(true)
                .frame(minWidth: 32, alignment: .trailing)
            }
          }
        }
        .disabled(running)
        .onChange(of: input) { _ in output = nil }
        Button {
          running = true
        } label: {
          HStack {
            Spacer()
            if running { ProgressView() } else { Label("Run on device", systemImage: "play.fill") }
            Spacer()
          }
        }
        .disabled(running)
        if let output {
          Section("Output Y") {
            if typeSize.isAccessibilitySize {
              ForEach(output.indices, id: \.self) { i in
                Text("Y\(i + 1) = \(output[i].formatted())").monospacedDigit()
              }
            } else {
              Text(output.map { $0.formatted() }.joined(separator: "     "))
                .font(.title2.monospaced())
                .accessibilityLabel(output.enumerated().map { "Y\($0.offset + 1) equals \($0.element.formatted())" }
                  .joined(separator: ", "))
                .accessibilityIdentifier("tensorResult")
            }
          }
        }
        if let failure {
          Section("Inference failed") {
            Text(failure).textSelection(.enabled)
          }
        }
      }
      .navigationTitle("NXRT Playground")
      .onChange(of: phase) { if $0 == .background { running = false } }
      .task(id: running) {
        guard running else { return }
        defer { running = false }
        output = nil
        failure = nil
        guard let model = Bundle.main.url(forResource: "relu.onnx", withExtension: "textproto")
        else {
          failure = "Add relu.onnx.textproto to Copy Bundle Resources and rebuild the app."
          return
        }
        do {
          let session = try await Session.load(model, admission: admission)
          let result = try await session.run(["X": Tensor(input, shape: [1, 4])], outputs: ["Y"])
          await session.close()
          output = try result["Y"]?.floats()
        } catch is CancellationError {
          return
        } catch {
          failure = error.localizedDescription
        }
      }
    }
  }
}

/// One explicit transfer per scene, independent of model ownership and the system clipboard.
private final class TextHandoff: ObservableObject {
  @Published var text: String?
}

struct KeepText: View {
  @EnvironmentObject private var handoff: TextHandoff
  let text: String

  var body: some View {
    if text.utf8.count > 65536 {
      Text("Result exceeds the 64 KiB text transfer limit.").font(.footnote)
    } else if handoff.text != text && !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
      Button(handoff.text == nil ? "Keep text for another tool" : "Replace kept text") {
        handoff.text = text
      }
    }
  }
}

struct InsertText: View {
  @EnvironmentObject private var handoff: TextHandoff
  let field: String
  @Binding var value: String

  var body: some View {
    if handoff.text != nil {
      Button(value.isEmpty ? "Use kept text as " + field : "Replace " + field + " with kept text") {
        guard let text = handoff.text else { return }
        value = text
        handoff.text = nil
      }
    }
  }
}
