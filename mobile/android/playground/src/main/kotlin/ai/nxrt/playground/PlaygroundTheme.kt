package ai.nxrt.playground

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.*
import androidx.compose.material3.*
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

private val Paper = lightColorScheme(
    background = Color(0xFFFAF9F6), surface = Color.White,
    onBackground = Color(0xFF191C31), onSurface = Color(0xFF191C31),
    onSurfaceVariant = Color(0xFF55596D), outlineVariant = Color(0xFFE1E1E8),
    primary = Color(0xFF4648CC), primaryContainer = Color(0xFFE9E9FF),
    onPrimaryContainer = Color(0xFF32329C), secondaryContainer = Color(0xFFE9E9FF),
    onSecondaryContainer = Color(0xFF393BAE)
)
private val Night = darkColorScheme(
    background = Color(0xFF101119), surface = Color(0xFF1B1D29),
    onBackground = Color(0xFFF4F4FF), onSurface = Color(0xFFF4F4FF),
    onSurfaceVariant = Color(0xFFC2C4D8), outlineVariant = Color(0xFF37394B),
    primary = Color(0xFFB9BCFF), onPrimary = Color(0xFF171974),
    primaryContainer = Color(0xFF303374), onPrimaryContainer = Color(0xFFE8E9FF),
    secondaryContainer = Color(0xFF303374), onSecondaryContainer = Color(0xFFE8E9FF)
)

@Composable
internal fun PlaygroundTheme(content: @Composable () -> Unit) {
    MaterialTheme(colorScheme = if (isSystemInDarkTheme()) Night else Paper) {
        Surface(Modifier.fillMaxSize(), color = MaterialTheme.colorScheme.background, content = content)
    }
}

@Composable
internal fun PlaygroundHeading(title: String) {
    val accent = MaterialTheme.colorScheme.primary
    Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Canvas(Modifier.size(18.dp)) {
                val unit = size.width / 18
                fun line(x: Float, y: Float, endX: Float, endY: Float) =
                    drawLine(accent, Offset(x, y) * unit, Offset(endX, endY) * unit, 3 * unit, StrokeCap.Round)
                line(2f, 15f, 2f, 3f)
                line(2f, 3f, 16f, 15f)
                line(16f, 15f, 16f, 3f)
            }
            Text("NXRT PLAYGROUND", style = MaterialTheme.typography.labelMedium,
                fontWeight = FontWeight.Bold, letterSpacing = 1.5.sp, color = accent)
        }
        Text(title, Modifier.semantics { heading() }, style = MaterialTheme.typography.headlineMedium,
            fontWeight = FontWeight.Bold)
    }
}

internal enum class PlaygroundTab(val label: String) {
    Explore("Explore"), Models("Models"), State("State Lab"), Tensor("Tensor Lab")
}

@Composable
internal fun TabIcon(tab: PlaygroundTab) {
    val color = LocalContentColor.current
    Canvas(Modifier.size(24.dp)) {
        val u = size.width / 24
        fun line(x: Int, y: Int, x2: Int, y2: Int, width: Float = 2f) =
            drawLine(color, Offset(x*u, y*u), Offset(x2*u, y2*u), width*u, StrokeCap.Round)
        when (tab) {
            PlaygroundTab.Explore -> {
                drawCircle(color, 9*u, style = Stroke(2*u))
                line(16, 8, 14, 14); line(14, 14, 8, 16)
                line(8, 16, 10, 10); line(10, 10, 16, 8)
            }
            PlaygroundTab.Models -> for (x in listOf(3, 14)) for (y in listOf(3, 14)) {
                drawRoundRect(color, Offset(x*u, y*u), Size(7*u, 7*u), CornerRadius(1.5f*u), Stroke(2*u))
            }
            PlaygroundTab.State -> {
                line(6, 7, 6, 17); line(6, 14, 18, 8); line(18, 8, 18, 7)
                for ((x, y) in listOf(6 to 5, 18 to 5, 6 to 19)) {
                    drawCircle(color, 2.4f*u, Offset(x*u, y*u), style = Stroke(2*u))
                }
            }
            PlaygroundTab.Tensor -> for ((x, h) in listOf(3 to 2, 8 to 6, 13 to 9, 18 to 4, 22 to 1)) {
                line(x, 12 - h, x, 12 + h)
            }
        }
    }
}
