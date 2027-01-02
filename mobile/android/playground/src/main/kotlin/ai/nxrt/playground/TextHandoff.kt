package ai.nxrt.playground

import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver

// One explicit transfer per foreground activity. Never put user text in saved state or the clipboard.
private class TextHandoff {
    var text by mutableStateOf<String?>(null)
}

private val LocalHandoff = staticCompositionLocalOf<TextHandoff> { error("Missing Playground host") }

@Composable
internal fun WithTextHandoff(lifecycle: Lifecycle, content: @Composable () -> Unit) {
    val handoff = remember(lifecycle) { TextHandoff() }
    DisposableEffect(lifecycle) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_STOP) handoff.text = null
        }
        lifecycle.addObserver(observer)
        onDispose { lifecycle.removeObserver(observer); handoff.text = null }
    }
    CompositionLocalProvider(LocalHandoff provides handoff, content = content)
}

@Composable
internal fun HandoffNotice() {
    val handoff = LocalHandoff.current
    if (handoff.text != null) {
        Surface(color = MaterialTheme.colorScheme.secondaryContainer) {
            Row(Modifier.fillMaxWidth().padding(horizontal = 16.dp), verticalAlignment = Alignment.CenterVertically) {
                Text("Text ready. Choose a text input before leaving the app.", Modifier.weight(1f),
                    style = MaterialTheme.typography.bodySmall)
                TextButton({ handoff.text = null }) { Text("Discard text") }
            }
        }
    }
}

@Composable
internal fun KeepText(text: String, idle: Boolean) {
    if (text.isBlank()) return
    val handoff = LocalHandoff.current
    if (text.length > 65536 || text.toByteArray().size > 65536) {
        Text("Result exceeds the 64 KiB text transfer limit.", style = MaterialTheme.typography.bodySmall)
    } else if (handoff.text != text) {
        TextButton({ handoff.text = text }, enabled = idle) {
            Text(if (handoff.text == null) "Keep text for another tool" else "Replace kept text")
        }
    }
}

@Composable
internal fun InsertText(field: String, current: String, idle: Boolean, edit: (String) -> Unit) {
    val handoff = LocalHandoff.current
    if (handoff.text == null) return
    TextButton({
        handoff.text?.let(edit)
        handoff.text = null
    }, enabled = idle) {
        Text(if (current.isEmpty()) "Use kept text as $field" else "Replace $field with kept text")
    }
}
