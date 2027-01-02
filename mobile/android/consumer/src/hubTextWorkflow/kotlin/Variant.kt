package ai.nxrt.consumer

import ai.nxrt.ChatMessage
import ai.nxrt.ChatOptions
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
    Model.withInspected(file.absolutePath) { owner ->
        val choices = owner.generationChoices
        if (choices.none { it.chat }) {
            check(choices.size == 1) { "Expected a usable raw completion interface" }
            return@withInspected "completion"
        }
        val choice = choices.single { it.chat }
        val program = owner.prepareTensors(entry = choice.program)
        val events = program.chat(listOf(ChatMessage(ChatMessage.Role.USER, "hello")), choice.name,
            ChatOptions(65536, 1000000), 8192, 3, queueItems = 1).toList()
        check(events.map { it.token } == listOf(4L, 5L) && events.last().stopped &&
            events.last().text == "reply") { "Unexpected installed chat response: $events" }
        "chat"
    }
}
