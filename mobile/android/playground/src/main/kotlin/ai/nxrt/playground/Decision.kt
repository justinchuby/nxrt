package ai.nxrt.playground

import ai.nxrt.HostAdmission
import ai.nxrt.HubArtifact
import ai.nxrt.Session
import ai.nxrt.Tensor
import ai.nxrt.Tokenizer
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

    suspend fun analyze(root: File, host: HostAdmission, ticket: String, claim: String): List<String> =
        withContext(Dispatchers.IO) {
            require(listOf(ticket, claim).all { it.isNotBlank() && it.toByteArray().size <= 1024 }) {
                "Enter a ticket and a claim, each up to 1024 bytes."
            }
            Tokenizer(tokenizer.open(root).readBytes()).use { codec ->
                val first = longArrayOf(101) + codec.encode(ticket) + 102L
                val hypotheses = listOf("This is about a payment.", "This is about a software problem.",
                    "This is about sales.", claim)
                val pairs = hypotheses.map { text ->
                    val second = codec.encode(text) + 102L
                    val size = first.size + second.size
                    require(size <= 128) { "Shorten the ticket or claim to fit 128 tokens including separators." }
                    fun ids(values: LongArray) = Tensor.longs(longArrayOf(1, size.toLong()), values)
                    mapOf("input_ids" to ids(first + second), "attention_mask" to ids(LongArray(size) { 1L }),
                        "token_type_ids" to ids(LongArray(first.size) + LongArray(second.size) { 1L }))
                }
                ensureActive()
                val rows = Session.open(model.open(root).absolutePath, maxLoadBytes = 32_000_000, admission = host).use { session ->
                    pairs.map { inputs ->
                        ensureActive()
                        val output = session.run(inputs, listOf("logits")).getValue("logits")
                        val row = output.toFloatArray()
                        require(output.shape.contentEquals(longArrayOf(1, 3)) && row.size == 3 && row.all { it.isFinite() }) {
                            "Expected three finite MobileBERT logits. Reinstall the catalog model."
                        }
                        row.map { it.toDouble() }
                    }
                }
                ensureActive()
                val names = listOf("Billing", "Technical", "Sales")
                val routes = softmax(rows.take(3).map { it.first() })
                val support = softmax(rows.last()) // Entailment, neutral, contradiction.
                fun pct(p: Double) = String.format(Locale.ROOT, "%.1f%%", p * 100)
                val score = String.format(Locale.ROOT, "%+.2f", support[0] - support[2])
                listOf("Suggested team · " + names[routes.indices.maxBy { routes[it] }],
                    names.indices.joinToString(" · ") { names[it] + " " + pct(routes[it]) },
                    "Claim support · $score",
                    "Supports ${pct(support[0])} · Neutral ${pct(support[1])} · Contradicts ${pct(support[2])}")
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
