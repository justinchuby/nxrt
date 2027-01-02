import PlaygroundKit
import Foundation
import NXRT
import NXRTHub
import NXRTWorkflow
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

  func analyze(root: URL, admission: ConcurrencyLimiter, ticket: String, claim: String) async throws -> [String] {
    guard [ticket, claim].allSatisfy({ $0.utf8.count <= 1024 && !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty })
    else { throw LabError("Enter a ticket and a claim, each up to 1024 bytes.") }
    let hypotheses = ["This is about a payment.", "This is about a software problem.", "This is about sales."]
    let (routes, support) = try await Stage.withModel("mnli", model.open(in: root), maxLoadBytes: 32_000_000,
                                         admission: admission, sidecar: (tokenizer.open(in: root), "pair.json")) { package in
      let scorer = try await package.prepareEntailment()
      let routes = try await scorer.rank(premise: ticket, hypotheses: hypotheses)
      try Task.checkCancellation()
      let support = try await scorer.compare(premise: ticket, hypothesis: claim)
      return (routes, support)
    }
    try Task.checkCancellation()
    let names = ["Billing", "Technical", "Sales"]
    let teams = routes.indices.map { names[Int($0)] }
    func pct(_ p: Double) -> String { String(format: "%.1f%%", p * 100) }
    return [
      "Suggested team · " + teams[0],
      zip(teams, routes.probabilities).map { $0 + " " + pct(Double($1)) }.joined(separator: " · "),
      "Claim support · " + String(format: "%+.2f", Double(support.entailment - support.contradiction)),
      "Supports \(pct(Double(support.entailment))) · Neutral \(pct(Double(support.neutral))) · Contradicts \(pct(Double(support.contradiction)))",
    ]
  }
}

struct DecisionLab: View {
  let decision: Decision
  let root: URL
  let admission: ConcurrencyLimiter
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
