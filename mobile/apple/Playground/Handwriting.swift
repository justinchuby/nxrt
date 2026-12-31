import NXRT
import Foundation
import PlaygroundKit
import SwiftUI

struct Handwriting: View {
  let admission: ConcurrencyLimiter
  @Environment(\.scenePhase) private var phase
  @Environment(\.dynamicTypeSize) private var typeSize
  private var actions: AnyLayout {
    typeSize.isAccessibilitySize ? AnyLayout(VStackLayout(alignment: .leading)) : AnyLayout(HStackLayout())
  }
  @State private var model: DigitModel?
  @State private var ready = false
  @State private var message: String?
  @State private var prediction: Int?
  @State private var task: Task<Void, Never>?
  @State private var pixels = [Float](repeating: 0, count: 784)
  @State private var last: CGPoint?
  private let directory = URL.applicationSupportDirectory.appendingPathComponent("Digits")

  var body: some View {
    NavigationStack {
      ScrollView {
        VStack(alignment: .leading, spacing: 16) {
          Text("Handwritten digits").font(.title.bold())
          if let model {
            Label(ready ? "Installed · Runs offline" : "Hugging Face · \(model.bytes) bytes",
                  systemImage: ready ? "checkmark.circle.fill" : "arrow.down.circle")
              .foregroundStyle(.secondary)
            Text("\(model.repository) · \(model.license) · \(model.revision.prefix(8))")
              .font(.footnote).textSelection(.enabled)
            Text("Draw one digit in the middle. Leave a little space around it.")
            board.disabled(task != nil)
            if ready {
              Button("Use sample 1") {
                reset()
                for row in 4...23 {
                  for col in 13...15 { pixels[row * 28 + col] = 1 }
                }
              }.disabled(task != nil || pixels.contains(1))
                .accessibilityHint("Fills the empty drawing with a vertical stroke. Choose Recognize next.")
              if let prediction {
                Text("Prediction  \(prediction)").font(.title.bold()).accessibilityAddTraits(.isHeader)
                  .accessibilityIdentifier("prediction")
                  .onAppear { UIAccessibility.post(notification: .announcement, argument: "Prediction \(prediction)") }
              }
              actions {
                Button("Clear") { reset() }.buttonStyle(.bordered)
                Button("Recognize") {
                  start { prediction = try await model.classify(pixels, in: directory, admission: admission) }
                }
                .buttonStyle(.borderedProminent).disabled(!pixels.contains(1))
              }.disabled(task != nil)
            } else if task == nil {
              Text("Download the model once. Your drawing stays on this device.")
              actions {
                Button("Clear") { reset() }.buttonStyle(.bordered)
                Button("Download from Hugging Face") {
                  start {
                    try await model.download(to: directory)
                    ready = true
                  }
                }.buttonStyle(.borderedProminent)
              }
            }
            if let task {
              HStack {
                ProgressView()
                Button("Cancel") { task.cancel() }
              }
            }
            if task == nil && FileManager.default.fileExists(atPath: model.file(in: directory).path) {
              Button("Delete model", role: .destructive) {
                do {
                  try FileManager.default.removeItem(at: model.file(in: directory))
                  reset()
                  ready = false
                } catch { message = error.localizedDescription }
              }
            }
          }
          if let message { Text(message).foregroundStyle(.red).textSelection(.enabled) }
        }.frame(maxWidth: 490, alignment: .leading).padding()
      }
      .navigationTitle("NXRT Playground").navigationBarTitleDisplayMode(.inline)
      .onDisappear { task?.cancel() }
      .onChange(of: phase) { if $0 == .background { task?.cancel() } }
      .task {
        do {
          guard let url = Bundle.main.url(forResource: "mnist", withExtension: "json") else {
            message = "Add mnist.json to the app resources and rebuild."
            return
          }
          let entry = try JSONDecoder().decode(DigitModel.self, from: Data(contentsOf: url))
          model = entry
          ready = false
          if FileManager.default.fileExists(atPath: entry.file(in: directory).path) {
            try entry.checkLocal(in: directory)
            ready = true
          }
        } catch { message = error.localizedDescription }
      }
    }
  }

  private func start(_ operation: @escaping @MainActor () async throws -> Void) {
    guard task == nil else { return }
    message = nil
    task = Task {
      defer { task = nil }
      do { try await operation() }
      catch { if !Task.isCancelled { message = error.localizedDescription } }
    }
  }

  private func reset() {
    pixels = Array(repeating: 0, count: 784)
    last = nil
    prediction = nil
    message = nil
  }

  private var board: some View {
    GeometryReader { proxy in
      Canvas { context, size in
        let step = size.width / 28
        for i in pixels.indices where pixels[i] > 0 {
          let cell = CGRect(x: CGFloat(i % 28) * step, y: CGFloat(i / 28) * step,
                            width: step + 0.5, height: step + 0.5)
          context.fill(Path(cell), with: .color(.white))
        }
      }
      .background(.black, in: RoundedRectangle(cornerRadius: 14))
      .contentShape(Rectangle())
      .accessibilityElement(children: .ignore)
      .accessibilityLabel("Handwriting area")
      .accessibilityValue(pixels.contains(1) ? "Drawing present" : "Empty")
      .accessibilityIdentifier("digitCanvas")
      .gesture(DragGesture(minimumDistance: 0).onChanged { value in
        let scale = 28 / max(proxy.size.width, 1)
        let point = CGPoint(x: value.location.x * scale, y: value.location.y * scale)
        let previous = last ?? point
        let dx = point.x - previous.x
        let dy = point.y - previous.y
        let steps = max(1, Int(ceil(hypot(dx, dy))))
        for step in 0...steps {
          let t = CGFloat(step) / CGFloat(steps)
          let x = Int(floor(previous.x + dx * t))
          let y = Int(floor(previous.y + dy * t))
          for row in (y-1)...(y+1) where (0..<28).contains(row) {
            for col in (x-1)...(x+1) where (0..<28).contains(col) {
              pixels[row * 28 + col] = 1
            }
          }
        }
        last = point
        prediction = nil
      }.onEnded { _ in last = nil })
    }.aspectRatio(1, contentMode: .fit)
  }
}
