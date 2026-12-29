import NXRT
import SwiftUI

@main
struct PlaygroundApp: App {
  var body: some Scene {
    WindowGroup {
      TabView {
        Handwriting().tabItem { Label("Digits", systemImage: "pencil.tip") }
        Models().tabItem { Label("Models", systemImage: "shippingbox") }
        StateLab().tabItem { Label("State Lab", systemImage: "arrow.triangle.branch") }
        TensorLab().tabItem { Label("Tensor Lab", systemImage: "waveform.path.ecg") }
      }
    }
  }
}

private struct TensorLab: View {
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
            HStack {
              Text("x\(i + 1)").foregroundStyle(.secondary)
              Slider(value: $input[i], in: -10...10, step: 1)
                .accessibilityLabel("Input \(i + 1)")
              Text(input[i], format: .number)
                .monospacedDigit()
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
            Text(output.map { $0.formatted() }.joined(separator: "     "))
              .font(.title2.monospaced())
          }
        }
        if let failure {
          Section("Inference failed") {
            Text(failure).textSelection(.enabled)
          }
        }
      }
      .navigationTitle("NXRT Playground")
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
          let session = try await Session.load(model)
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
