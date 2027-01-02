package ai.nxrt.playground

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.rotate
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import ai.nxrt.Model
import androidx.lifecycle.Lifecycle
import kotlin.math.abs
import kotlin.math.sin

internal enum class Scene(val title: String, val subtitle: String, val tint: Color) {
    Captions("Live captions", "Transcribe speech in 14 languages or load a video caption package", Color(0xFF4344CB)),
    Art("Generate art", "Kolam patterns", Color(0xFFC25122)),
    Voice("Text to speech", "Read English aloud", Color(0xFF5043BA)),
    Segment("Segment a photo", "Highlight subjects or label regions", Color(0xFF047771)),
    Photo("Classify a photo", "Identify objects", Color(0xFF215A9D)),
    Story("Write a story", "Continue a prompt", Color(0xFFAF3F72)),
    Decision("Make a decision", "Test a statement", Color(0xFF0D7362)),
    Transcribe("Transcribe audio", "English speech", Color(0xFFAC4D33)),
    Digits("Recognize digits", "Try handwriting", Color(0xFF8040B2))
}

// Pick controls from SDK declarations. Keep the full report for cross-entry references.
internal fun Scene.presents(item: Model.Descriptor) = when (this) {
    Scene.Photo -> item.imageTask == Model.ImageTask.CLASSIFICATION
    Scene.Segment -> item.imageTask == Model.ImageTask.FOREGROUND || item.imageTask == Model.ImageTask.SEMANTIC_SEGMENTATION || item.imageTask == Model.ImageTask.PROMPTABLE_SEGMENTATION
    Scene.Voice -> item.synthesis != null
    Scene.Decision -> item.entailment != null
    Scene.Art -> item.seededNormal != null
    Scene.Transcribe -> item.ctc != null || item.speech != null
    Scene.Captions -> item.videoCaption != null || item.transducer != null || item.utterances != null || item.speech != null
    Scene.Story, Scene.Digits -> false
}

@Composable
internal fun Explore(lifecycle: Lifecycle) {
    var selection by rememberSaveable { mutableStateOf<Scene?>(null) }
    val scroll = rememberScrollState()
    val scene = selection
    if (scene != null) {
        BackHandler { selection = null }
        Column(Modifier.fillMaxSize(), horizontalAlignment = Alignment.CenterHorizontally) {
            Row(Modifier.widthIn(max = 760.dp).fillMaxWidth().padding(horizontal = 10.dp),
                verticalAlignment = Alignment.CenterVertically) {
                TextButton({ selection = null }) { Text("‹ Back") }
                Text(scene.title, Modifier.weight(1f), style = MaterialTheme.typography.titleLarge,
                    fontWeight = FontWeight.Bold)
            }
            if (scene == Scene.Digits) Handwriting(lifecycle) else Models(lifecycle, scene)
        }
        return
    }
    val scale = LocalDensity.current.fontScale
    BoxWithConstraints(Modifier.fillMaxSize(), contentAlignment = Alignment.TopCenter) {
        val columns = (maxWidth.value.coerceAtMost(760f) / (182f * scale.coerceAtLeast(1f))).toInt().coerceIn(1, 3)
        Column(Modifier.widthIn(max = 760.dp).fillMaxWidth().verticalScroll(scroll).padding(20.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)) {
            PlaygroundHeading("Explore")
            Text("Pick a task to run on your device.", color = MaterialTheme.colorScheme.onSurfaceVariant)
            Surface({ selection = Scene.Captions }, shape = RoundedCornerShape(24.dp),
                color = Scene.Captions.tint, contentColor = Color.White) {
                Column(Modifier.fillMaxWidth().padding(20.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    Canvas(Modifier.fillMaxWidth().height(50.dp)) {
                        for (i in 0..48) {
                            val x = i / 48f
                            val y = 0.08f + (abs(sin(x*13)) * (0.35f + 0.65f*abs(sin(x*47)))) * sin(x*3.14f)
                            drawLine(Color.White.copy(alpha = 0.5f + 0.5f*y),
                                Offset(size.width*x, center.y*(1-y)), Offset(size.width*x, center.y*(1+y)),
                                3.dp.toPx(), StrokeCap.Round)
                        }
                    }
                    Spacer(Modifier.height(4.dp))
                    Text(Scene.Captions.title, style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.Bold)
                    Text(Scene.Captions.subtitle, style = MaterialTheme.typography.bodyMedium)
                }
            }
            Scene.entries.drop(1).chunked(columns).forEach { group ->
                Row(Modifier.height(IntrinsicSize.Min), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                    group.forEach { item ->
                        Surface({ selection = item }, Modifier.weight(1f).fillMaxHeight(),
                            shape = RoundedCornerShape(20.dp), color = MaterialTheme.colorScheme.surface) {
                            Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                                TaskMark(item)
                                Spacer(Modifier.height(4.dp))
                                Text(item.title, style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
                                Text(item.subtitle, style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant)
                            }
                        }
                    }
                }
            }
        }
    }
}

@Composable
internal fun TaskMark(scene: Scene) {
    val ink = if (androidx.compose.foundation.isSystemInDarkTheme())
        androidx.compose.ui.graphics.lerp(scene.tint, Color.White, 0.55f) else scene.tint
    Canvas(Modifier.size(44.dp)) {
        val u = size.width / 44f
        drawRoundRect(ink.copy(alpha = 0.11f), cornerRadius = CornerRadius(14*u))
        val pen = Stroke(2*u, cap = StrokeCap.Round)
        fun line(a: Int, b: Int, c: Int, d: Int) =
            drawLine(ink, Offset(a*u,b*u), Offset(c*u,d*u), 2*u, StrokeCap.Round)
        when (scene) {
            Scene.Art -> repeat(4) { rotate(45f*it) {
                drawOval(ink, Offset(10*u, 17*u), Size(24*u, 10*u), style = pen)
            } }
            Scene.Segment -> {
                for (angle in 0..3) rotate(90f*angle) { line(11, 16, 11, 11); line(11, 11, 16, 11) }
                drawCircle(ink, 6*u)
            }
            Scene.Voice, Scene.Captions, Scene.Transcribe -> listOf(3,7,11,6,3).forEachIndexed { i, h ->
                line(12+5*i,22-h,12+5*i,22+h)
            }
            Scene.Story -> {
                drawRoundRect(ink, Offset(13*u,10*u), Size(18*u,24*u), CornerRadius(3*u), pen)
                repeat(3) { line(17, 16+5*it, if (it==2) 22 else 27, 16+5*it) }
            }
            Scene.Photo -> {
                drawRoundRect(ink, Offset(10*u,12*u), Size(24*u,20*u), CornerRadius(3*u), pen)
                drawCircle(ink, 2*u, Offset(17*u,18*u))
                line(11, 29, 18, 23); line(18,23,22,26); line(22,26,28,20); line(28,20,33,25)
            }
            Scene.Decision -> {
                drawCircle(ink, 11*u, style = pen)
                line(16,22,20,26); line(20,26,28,18)
            }
            Scene.Digits -> {
                line(12,26,26,12); line(26,12,32,18); line(32,18,18,32)
                line(18,32,11,33); line(11,33,12,26); line(23,15,29,21)
            }
        }
    }
}
