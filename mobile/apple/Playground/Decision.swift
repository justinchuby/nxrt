import PlaygroundKit
import Foundation
import NXRT
import NXRTHub
import NXRTText
import SwiftUI

let billingTicket = "I was charged twice. Please refund my money today."
private let technical = "My computer crashes when I open the app."
private let refund = "The customer wants a refund."

struct Decision: Sendable {
  let model: HubArtifact
  let tokenizer: HubArtifact

  static let pins: Decision? = {
    func pin(_ name: String) throws -> HubArtifact {
      guard let url = Bundle.main.url(forResource: name, withExtension: "json") else {
        throw LabError("Missing MobileBERT descriptor. Reinstall Playground.")
      }
      return try HubArtifact(descriptor: Data(contentsOf: url), maxBytes: 32_000_000)
    }
    return try? Decision(model: pin("mnli"), tokenizer: pin("mnli_tokenizer"))
  }()

  private func softmax(_ values: [Double]) -> [Double] {
    let peak = values.max() ?? 0
    let weights = values.map { exp($0 - peak) }
    let sum = weights.reduce(0, +)
    return weights.map { $0 / sum }
  }

  func analyze(root: URL, admission: HostAdmission, ticket: String, claim: String) async throws -> [String] {
    guard [ticket, claim].allSatisfy({ $0.utf8.count <= 1024 && !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty })
    else { throw LabError("Enter a ticket and a claim, each up to 1024 bytes.") }
    let codec = try Tokenizer(json: Data(contentsOf: tokenizer.open(in: root)))
    let first = [Int64(101)] + (try codec.encode(ticket)) + [102]
    let hypotheses = ["This is about a payment.", "This is about a software problem.", "This is about sales.", claim]
    var pairs: [[String: Tensor]] = []
    for text in hypotheses {
      let second = try codec.encode(text) + [102]
      let size = first.count + second.count
      guard size <= 128 else { throw LabError("Shorten the ticket or claim to fit 128 tokens including separators.") }
      func ids(_ values: [Int64]) throws -> Tensor { try Tensor(int64: values, shape: [1, Int64(size)]) }
      pairs.append(try [
        "input_ids": ids(first + second),
        "attention_mask": ids(Array(repeating: 1, count: size)),
        "token_type_ids": ids(Array(repeating: 0, count: first.count) + Array(repeating: 1, count: second.count)),
      ])
    }
    try Task.checkCancellation()
    var rows: [[Double]] = []
    let session = try await Stage.load("mnli", model.open(in: root), maxLoadBytes: 32_000_000, admission: admission)
    do {
      for pair in pairs {
        try Task.checkCancellation()
        let outputs = try await session.run(pair, outputs: ["logits"])
        guard let output = outputs["logits"], output.shape == [1, 3], let row = try? output.floats(),
              row.count == 3, row.allSatisfy(\.isFinite) else {
          throw LabError("Expected three finite MobileBERT logits. Reinstall the catalog model.")
        }
        rows.append(row.map(Double.init))
      }
    } catch {
      await session.close()
      throw error
    }
    await session.close()
    try Task.checkCancellation()
    let names = ["Billing", "Technical", "Sales"]
    let routes = softmax(rows.prefix(3).map { $0[0] })
    let winner = routes.indices.max { routes[$0] < routes[$1] } ?? 0
    let support = softmax(rows[3]) // Entailment, neutral, contradiction.
    func pct(_ p: Double) -> String { String(format: "%.1f%%", p * 100) }
    return [
      "Suggested team · " + names[winner],
      names.indices.map { names[$0] + " " + pct(routes[$0]) }.joined(separator: " · "),
      "Claim support · " + String(format: "%+.2f", support[0] - support[2]),
      "Supports \(pct(support[0])) · Neutral \(pct(support[1])) · Contradicts \(pct(support[2]))",
    ]
  }
}

struct DecisionLab: View {
  let decision: Decision
  let root: URL
  let admission: HostAdmission
  let start: (@escaping @MainActor () async throws -> Void) -> Void
  @Environment(\.scenePhase) private var phase
  @Binding var ticket: String
  @State private var claim = refund
  @State private var results: [String] = []

  var body: some View {
    Section("Decision · MobileBERT · CPU") {
      TextField("English ticket", text: $ticket, axis: .vertical).accessibilityIdentifier("ticket")
      Button("Switch example") { ticket = ticket == billingTicket ? technical : billingTicket }
      TextField("Claim to check", text: $claim, axis: .vertical)
      Button("Analyze ticket") {
        let input = ticket, statement = claim
        start {
          results = []
          let answer = try await decision.analyze(root: root, admission: admission, ticket: input, claim: statement)
          try Task.checkCancellation()
          if phase != .background && ticket == input && claim == statement { results = answer }
        }
      }
      ForEach(results.indices, id: \.self) { index in
        Text(results[index]).accessibilityIdentifier("decision\(index)")
      }
      Text("Relative team scores always pick a winner. Claim support ranges from −1 to +1. Scores are uncalibrated. No ticket is sent.")
        .font(.footnote)
    }
    .onChange(of: ticket) { _ in results = [] }
    .onChange(of: claim) { _ in results = [] }
    .onChange(of: phase) {
      if $0 == .background { claim = refund; results = [] }
    }
  }
}
