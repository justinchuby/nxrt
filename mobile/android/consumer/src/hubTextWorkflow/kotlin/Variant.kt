package ai.nxrt.consumer

import ai.nxrt.ChatMessage
import ai.nxrt.ChatOptions
import ai.nxrt.GenerationModel
import ai.nxrt.Model
import android.content.Context
import java.io.File
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.withTimeout

fun checkVariant(context: Context) {
    checkInspectedTensors(context)
    checkHub(context)
    checkText(context)
    checkDecoders(context)
}

suspend fun checkInstalled(file: File) = withTimeout(30_000L) {
    val choices = Model.withInspected(file.absolutePath) { it.generationChoices }
    check(choices.isNotEmpty() && choices.distinctBy { it.chat }.size == choices.size) {
        "Expected at most one of each generation interface"
    }
    for (choice in choices) {
        // Preparation consumes one inspection. Rebind each detached choice under the same lease.
        Model.withInspected(file.absolutePath) { owner ->
            val generator = owner.prepareGeneration(choice)
            val input = if (choice.chat) GenerationModel.Input.Chat(
                listOf(ChatMessage(ChatMessage.Role.USER, "hello")), ChatOptions(65536, 1000000)
            ) else GenerationModel.Input.Text("user hello hello assistant")
            val events = generator.generate(input, maxNewTokens = 3, queueItems = 1).toList()
            val ids = if (choice.chat) listOf(4L, 5L) else listOf(4L, 4L, 5L)
            val rows = if (choice.chat) listOf(3L, 4L) else listOf(4L, 5L, 6L)
            check(events.map { it.token } == ids && events.last().stopped &&
                events.last().text == (if (choice.chat) "reply" else "reply reply") &&
                events.map { it.consumed } == rows && events.map { it.feedbackBytes } == rows.map { it * 4 }) {
                "Unexpected installed generation response for ${choice.name}"
            }
        }
    }
    when {
        choices.size == 2 -> "dual"
        choices.single().chat -> "chat"
        else -> "completion"
    }
}
