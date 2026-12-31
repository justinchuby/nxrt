package ai.nxrt.playground

import ai.nxrt.ConcurrencyLimiter
import ai.nxrt.HubArtifact
import android.content.Context
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import java.io.File
import java.util.Locale
import kotlin.math.exp
import kotlinx.coroutines.*

internal const val billingTicket = "I was charged twice. Please refund my money today."
private const val technical = "My computer crashes when I open the app."
private const val refund = "The customer wants a refund."

internal class Decision(context: Context) {
    private fun Context.pin(name: String) =
        HubArtifact(assets.open(name).bufferedReader().use { it.readText() }, 32_000_000)
    val model = context.pin("mnli.json")
    val tokenizer = context.pin("mnli_tokenizer.json")

    private fun softmax(values: List<Double>): List<Double> {
        val max = values.max()
        val weights = values.map { exp(it - max) }
        val sum = weights.sum()
        return weights.map { it / sum }
    }

    suspend fun analyze(root: File, host: ConcurrencyLimiter, ticket: String, claim: String): List<String> =
        withContext(Dispatchers.IO) {
            require(listOf(ticket, claim).all { it.isNotBlank() && it.toByteArray().size <= 1024 }) {
                "Enter a ticket and a claim, each up to 1024 bytes."
            }
            val hypotheses = listOf("This is about a payment.", "This is about a software problem.",
                "This is about sales.", claim)
            Stage.withModel("mnli", model.open(root), 32_000_000, host, tokenizer.open(root) to "pair.json") { packageModel ->
                val scorer = packageModel.prepareEntailment()
                val rows = hypotheses.map { text ->
                    ensureActive()
                    scorer.compare(ticket, text)
                }
                ensureActive()
                val names = listOf("Billing", "Technical", "Sales")
                val routes = softmax(rows.take(3).map { it.entailmentLogit.toDouble() })
                val support = rows.last()
                fun pct(p: Double) = String.format(Locale.ROOT, "%.1f%%", p * 100)
                val score = String.format(Locale.ROOT, "%+.2f", support.entailment - support.contradiction)
                listOf("Suggested team · " + names[routes.indices.maxBy { routes[it] }],
                    names.indices.joinToString(" · ") { names[it] + " " + pct(routes[it]) },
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
