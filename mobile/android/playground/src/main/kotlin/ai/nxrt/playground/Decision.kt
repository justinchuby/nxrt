package ai.nxrt.playground

import ai.nxrt.ConcurrencyLimiter
import ai.nxrt.HubArtifact
import ai.nxrt.Model
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import android.content.Context
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import java.io.File
import java.util.Locale
import kotlinx.coroutines.*

internal const val billingTicket = "I was charged twice. Please refund my money today."
private const val technical = "My computer crashes when I open the app."
private const val refund = "The customer wants a refund."

internal class Decision(context: Context) {
    private fun Context.pin(name: String) =
        HubArtifact(assets.open(name).bufferedReader().use { it.readText() }, 32_000_000)
    val model = context.pin("mnli.json")
    val tokenizer = context.pin("mnli_tokenizer.json")

    suspend fun analyze(root: File, host: ConcurrencyLimiter, ticket: String, claim: String): List<String> =
        withContext(Dispatchers.IO) {
            require(listOf(ticket, claim).all { it.isNotBlank() }) {
                "Enter a ticket and a claim."
            }
            val hypotheses = listOf("This is about a payment.", "This is about a software problem.",
                "This is about sales.")
            Stage.withModel("mnli", model.open(root), 32_000_000, host, tokenizer.open(root) to "pair.json") { packageModel ->
                val scorer = packageModel.prepareEntailment()
                val routes = scorer.rank(ticket, hypotheses)
                ensureActive()
                val support = scorer.compare(ticket, claim)
                ensureActive()
                val names = listOf("Billing", "Technical", "Sales")
                val teams = routes.indices.map { names[it.toInt()] }
                fun pct(p: Double) = String.format(Locale.ROOT, "%.1f%%", p * 100)
                val score = String.format(Locale.ROOT, "%+.2f", support.entailment - support.contradiction)
                listOf("Suggested team · " + teams.first(),
                    teams.indices.joinToString(" · ") { teams[it] + " " + pct(routes.probabilities[it].toDouble()) },
                    "Claim support · $score",
                    "Supports ${pct(support.entailment.toDouble())} · Neutral ${pct(support.neutral.toDouble())} · Contradicts ${pct(support.contradiction.toDouble())}")
            }
        }
}

@Composable
internal fun DecisionLab(decision: Decision, root: File, lifecycle: Lifecycle, idle: Boolean,
                         ticket: String, editTicket: (String) -> Unit,
                         start: (suspend () -> Unit) -> Unit) {
    val host = LocalAdmission.current
    val currentTicket by rememberUpdatedState(ticket)
    var claim by remember { mutableStateOf(refund) }
    var results by remember { mutableStateOf(emptyList<String>()) }
    DisposableEffect(lifecycle) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_STOP) {
                claim = refund
                results = emptyList()
            }
        }
        lifecycle.addObserver(observer)
        onDispose { lifecycle.removeObserver(observer) }
    }
    Text("Decision · MobileBERT · CPU", style = MaterialTheme.typography.titleMedium)
    OutlinedTextField(ticket, { editTicket(it); results = emptyList() }, enabled = idle, label = { Text("English ticket") })
    TextButton({ editTicket(if (ticket == billingTicket) technical else billingTicket); results = emptyList() }, enabled = idle) {
        Text("Switch example")
    }
    OutlinedTextField(claim, { claim = it; results = emptyList() }, enabled = idle, label = { Text("Claim to check") })
    Button({
        val input = ticket
        val statement = claim
        start {
            results = emptyList()
            val answer = decision.analyze(root, host, input, statement)
            if (currentTicket == input && claim == statement && lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)) results = answer
        }
    }, enabled = idle) { Text("Analyze ticket") }
    results.forEach { Text(it) }
    Text("Relative team scores always pick a winner. Claim support ranges from −1 to +1. Scores are uncalibrated. No ticket is sent.",
        style = MaterialTheme.typography.bodySmall)
}

@Composable
internal fun ClaimLab(capability: Model.EntailmentCapability, open: () -> File, entry: String?, limit: Long,
                      lifecycle: Lifecycle, idle: Boolean, start: (suspend () -> Unit) -> Unit) {
    val host = LocalAdmission.current
    var premise by remember { mutableStateOf("") }
    var candidates by remember { mutableStateOf("") }
    var result by remember { mutableStateOf("") }
    DisposableEffect(lifecycle) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_STOP) {
                premise = ""
                candidates = ""
                result = ""
            }
        }
        lifecycle.addObserver(observer)
        onDispose { lifecycle.removeObserver(observer) }
    }
    val claims = candidates.lines().filter { it.isNotBlank() }
    OutlinedTextField(premise, { premise = it; result = "" }, Modifier.testTag("claimPremise"),
        enabled = idle, label = { Text("Premise") })
    OutlinedTextField(candidates, { candidates = it; result = "" }, Modifier.testTag("claimCandidates"),
        enabled = idle, label = { Text("Claims, one per line") })
    Text("Up to 16 claims · ${capability.maxUtf8Bytes} UTF-8 bytes per text · ${capability.maxTokens} tokens per pair",
        style = MaterialTheme.typography.bodySmall)
    val valid = premise.isNotBlank() && claims.size in 1..16 &&
        (claims + premise).all { it.toByteArray().size <= capability.maxUtf8Bytes }
    Button({
        val input = premise
        val original = candidates
        start {
            result = ""
            val file = withContext(Dispatchers.IO) { open() }
            val answer = Model.withInspected(file.absolutePath, limit, host) { owner ->
                val scorer = owner.prepareEntailment(entry)
                fun pct(p: Float) = String.format(Locale.ROOT, "%.1f%%", p * 100)
                if (claims.size == 1) {
                    val scores = scorer.compare(input, claims.single())
                    "Supports ${pct(scores.entailment)} · Neutral ${pct(scores.neutral)} · Contradicts ${pct(scores.contradiction)}"
                } else {
                    val ranked = scorer.rank(input, claims)
                    ranked.probabilities.indices.joinToString("\n") { i ->
                        pct(ranked.probabilities[i]) + " · " + claims[ranked.indices[i].toInt()]
                    }
                }
            }
            if (lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED) &&
                input == premise && original == candidates) result = answer
        }
    }, enabled = idle && valid) { Text(if (claims.size > 1) "Rank claims" else "Check claim") }
    if (result.isNotEmpty()) Text(result, Modifier.testTag("claimResult"))
    Text(if (claims.size > 1) "Relative scores only compare these alternatives." else "Scores are uncalibrated.",
        style = MaterialTheme.typography.bodySmall)
}
