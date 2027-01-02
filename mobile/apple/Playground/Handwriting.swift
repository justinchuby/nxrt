import NXRT
import NXRTWorkflow
import NXRTHub
import NXRTModelSource
import Foundation
import PlaygroundKit
import SwiftUI

struct Handwriting: View {
  let admission: ConcurrencyLimiter
  @Environment(\.scenePhase) private var phase
  @State private var model: DigitModel?
  @State private var installation: URL?
  private var ready: Bool { installation != nil }
  @State private var message: String?
  @State private var prediction: Classification?
  @State private var task: Task<Void, Never>?
  @State private var pixels = [Float](repeating: 0, count: 784)
  @State private var last: CGPoint?

  @Environment(\.colorScheme) private var scheme
  @State private var details = false
  @State private var confirmDelete = false
  private var hasInk: Bool { pixels.contains(1) }

  var body: some View {
    Group {
      ScrollView {
        VStack(alignment: .leading, spacing: 18) {
          if let model {
            VStack(alignment: .leading, spacing: 6) {
              Text("Draw a digit").font(.largeTitle.bold()).accessibilityAddTraits(.isHeader)
              Text("Write a number from 0 to 9 inside the guides.")
                .foregroundStyle(.secondary)
            }
            VStack(spacing: 0) {
              board.disabled(task != nil)
              Divider()
              HStack {
                Button { sample() } label: { Label("Use sample 1", systemImage: "wand.and.stars") }
                  .disabled(hasInk)
                  .accessibilityHint("Fills the empty drawing with a vertical stroke.")
                Spacer()
                Button { reset() } label: { Label("Clear", systemImage: "eraser") }
                  .disabled(!hasInk)
              }
              .font(.subheadline.weight(.medium)).padding(.horizontal, 16)
              .frame(minHeight: 52).disabled(task != nil)
            }
            .background(Color(uiColor: .secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 24))
            .clipShape(RoundedRectangle(cornerRadius: 24))
            .overlay(RoundedRectangle(cornerRadius: 24).stroke(.primary.opacity(0.08)))
            .shadow(color: .black.opacity(0.045), radius: 12, y: 5)

            if let prediction, let winner = prediction.indices.first {
              VStack(alignment: .leading, spacing: 6) {
                HStack {
                  Text("Prediction").font(.headline)
                  Spacer()
                  Text(String(winner)).font(.largeTitle.bold().monospacedDigit()).foregroundStyle(.tint)
                }
                .accessibilityElement(children: .ignore).accessibilityLabel("Prediction  \(winner)")
                .accessibilityIdentifier("prediction").accessibilityAddTraits(.isStaticText)
                .onAppear { UIAccessibility.post(notification: .announcement, argument: "Prediction \(winner)") }
                Text("Top predictions").font(.caption)
                ForEach(0..<3, id: \.self) { rank in
                  let probability = prediction.probabilities[rank]
                  let label = probability.formatted(.percent.precision(.fractionLength(1)))
                  HStack {
                    Text(String(prediction.indices[rank])).bold()
                    ProgressView(value: probability).accessibilityHidden(true)
                    Text(label).monospacedDigit()
                  }
                  .accessibilityElement(children: .combine)
                }
              }
              .padding(.horizontal, 18).padding(.vertical, 8)
              .background(.tint.opacity(0.09), in: RoundedRectangle(cornerRadius: 16))
            }
            if let task {
              HStack(spacing: 12) {
                ProgressView()
                Text(ready ? "Recognizing…" : "Downloading…")
                Spacer()
                Button("Cancel") { task.cancel() }
              }.frame(minHeight: 50)
            } else {
              Button {
                if let root = installation {
                  let input = pixels
                  start {
                    prediction = try await ModelStore.shared.withLease(root) {
                      try await model.classify(input, in: root, admission: admission)
                    }
                  }
                } else {
                  start { installation = try await playgroundDownloads.install(model.artifact) }
                }
              } label: {
                Label(ready ? "Recognize" : "Download from Hugging Face",
                      systemImage: ready ? "sparkles" : "arrow.down.circle")
                  .font(.headline).frame(maxWidth: .infinity, minHeight: 34)
              }
              .buttonStyle(.borderedProminent).controlSize(.large)
              .disabled(ready && !hasInk)
            }
            if let message { Text(message).foregroundStyle(.red).textSelection(.enabled) }
            Button { details = true } label: {
              HStack(spacing: 12) {
                Image(systemName: "cpu").font(.title3)
                  .frame(width: 42, height: 42).background(.tint.opacity(0.10), in: RoundedRectangle(cornerRadius: 12))
                VStack(alignment: .leading, spacing: 3) {
                  Text("MNIST · \(ByteCountFormatter.string(fromByteCount: Int64(model.bytes), countStyle: .file))")
                    .font(.subheadline.bold()).foregroundStyle(.primary)
                  Text(ready ? "Installed · Runs offline" : "Your drawing stays on this device.")
                    .font(.footnote).foregroundStyle(.secondary)
                }
                Spacer()
                Image(systemName: "info.circle")
              }.contentShape(Rectangle())
            }.buttonStyle(.plain).accessibilityIdentifier("digitDetails").accessibilityLabel("Model details, MNIST, \(ready ? "installed" : "download required")")
            .sheet(isPresented: $details) { modelDetails(model) }
          } else if let message {
            Text(message).foregroundStyle(.red)
          } else { ProgressView() }
        }.frame(maxWidth: 440, alignment: .leading).padding(.horizontal, 22).padding(.vertical, 12)
      }
      .background(PlaygroundStyle.paper.ignoresSafeArea())
      .navigationTitle("Recognize digits").navigationBarTitleDisplayMode(.inline)
      .onDisappear { task?.cancel() }
      .onChange(of: phase) { if $0 == .background { task?.cancel() } }
      .task {
        do {
          guard let url = Bundle.main.url(forResource: "mnist", withExtension: "json") else {
            message = "Add mnist.json to the app resources and rebuild."
            return
          }
          let entry = try JSONDecoder().decode(DigitModel.self, from: Data(contentsOf: url))
          let selection = try HubSelection(entry.artifact, maxBytes: UInt64(entry.bytes))
          installation = try await selection.findInstallation(in: .applicationSupportDirectory)
          model = entry
        } catch { message = error.localizedDescription }
      }
    }
  }

  private func sample() {
    reset()
    for row in 4...23 {
      for col in 13...15 { pixels[row * 28 + col] = 1 }
    }
  }

  private func modelDetails(_ model: DigitModel) -> some View {
    NavigationStack {
      List {
        Section("Hugging Face") {
          Text(model.repository).textSelection(.enabled)
          LabeledContent("License", value: model.license)
          LabeledContent("Revision", value: String(model.revision.prefix(8)))
          LabeledContent("Input", value: "28 × 28 pixels")
        }
        if let root = installation {
          Button("Delete model", role: .destructive) { confirmDelete = true }
            .disabled(task != nil)
            .confirmationDialog("Remove MNIST from Models and handwriting?", isPresented: $confirmDelete, titleVisibility: .visible) {
              Button("Remove download", role: .destructive) {
                start {
                  try await ModelStore.shared.remove(root)
                  reset()
                  installation = nil
                }
                details = false
              }
            }
        }
      }.navigationTitle("Model details").navigationBarTitleDisplayMode(.inline)
        .toolbar { Button("Done") { details = false } }
    }.presentationDetents([.medium, .large])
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
        // The registration marks and example never enter the model input.
        var dots = Path()
        for row in 0..<28 {
          for column in 0..<28 {
            let center = CGPoint(x: (CGFloat(column) + 0.5) * step, y: (CGFloat(row) + 0.5) * step)
            dots.addEllipse(in: CGRect(x: center.x - 1, y: center.y - 1, width: 2, height: 2))
          }
        }
        context.fill(dots, with: .color(.primary.opacity(0.15)))
        var corners = Path()
        for x in [CGFloat(1), -1] {
          for y in [CGFloat(1), -1] {
            let a = x > 0 ? 3 * step : size.width - 3 * step
            let b = y > 0 ? 3 * step : size.height - 3 * step
            corners.move(to: CGPoint(x: a + 2 * step * x, y: b))
            corners.addLine(to: CGPoint(x: a, y: b))
            corners.addLine(to: CGPoint(x: a, y: b + 2 * step * y))
          }
        }
        context.stroke(corners, with: .color(PlaygroundStyle.ink.opacity(0.55)), style: StrokeStyle(lineWidth: 2, lineCap: .round, lineJoin: .round))
        if !hasInk {
          var guide = Path()
          guide.move(to: CGPoint(x: 9 * step, y: 8 * step))
          guide.addQuadCurve(to: CGPoint(x: 19 * step, y: 7 * step), control: CGPoint(x: 14 * step, y: 6.5 * step))
          guide.addQuadCurve(to: CGPoint(x: 12 * step, y: 21 * step), control: CGPoint(x: 14 * step, y: 14 * step))
          context.stroke(guide, with: .color(PlaygroundStyle.ink.opacity(0.18)), style: StrokeStyle(lineWidth: step * 2.4, lineCap: .round, lineJoin: .round))
        }
        for i in pixels.indices where pixels[i] > 0 {
          let cell = CGRect(x: CGFloat(i % 28) * step, y: CGFloat(i / 28) * step,
                            width: step + 0.5, height: step + 0.5)
          context.fill(Path(cell), with: .color(PlaygroundStyle.ink))
        }
      }
      .background(PlaygroundStyle.ink.opacity(scheme == .dark ? 0.08 : 0.025))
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
