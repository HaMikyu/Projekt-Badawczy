package pl.projekt.detektorai.ui

import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxScope
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.rotate
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp

/** Tlo: atrament + dwie miekkie poswiaty (fiolet u gory, cyjan na dole). */
@Composable
fun GlowBackground(content: @Composable BoxScope.() -> Unit) {
    Box(
        Modifier
            .fillMaxSize()
            .background(Palette.Ink)
            .drawBehind {
                drawCircle(
                    Brush.radialGradient(listOf(Palette.Violet.copy(alpha = 0.28f), Color.Transparent),
                        center = Offset(size.width * 0.1f, size.height * 0.02f), radius = size.width * 0.9f),
                    radius = size.width * 0.9f, center = Offset(size.width * 0.1f, size.height * 0.02f)
                )
                drawCircle(
                    Brush.radialGradient(listOf(Palette.Cyan.copy(alpha = 0.13f), Color.Transparent),
                        center = Offset(size.width * 1.0f, size.height * 0.95f), radius = size.width * 0.85f),
                    radius = size.width * 0.85f, center = Offset(size.width * 1.0f, size.height * 0.95f)
                )
            },
        content = content
    )
}

@Composable
fun GlassCard(modifier: Modifier = Modifier, padding: Dp = 18.dp, content: @Composable ColumnScope.() -> Unit) {
    Column(
        modifier
            .clip(RoundedCornerShape(24.dp))
            .background(Brush.verticalGradient(listOf(Palette.SurfaceHi.copy(alpha = 0.92f), Palette.Surface.copy(alpha = 0.92f))))
            .border(BorderStroke(1.dp, Palette.Stroke), RoundedCornerShape(24.dp))
            .padding(padding),
        content = content
    )
}

@Composable
fun GradientButton(text: String, icon: ImageVector?, enabled: Boolean = true, modifier: Modifier = Modifier, onClick: () -> Unit) {
    Box(
        modifier
            .height(58.dp)
            .clip(RoundedCornerShape(18.dp))
            .background(if (enabled) Palette.Accent else Brush.linearGradient(listOf(Palette.SurfaceHi, Palette.SurfaceHi)))
            .clickable(enabled = enabled, onClick = onClick),
        contentAlignment = Alignment.Center
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            if (icon != null) {
                Icon(icon, null, tint = if (enabled) Color.White else Palette.Muted, modifier = Modifier.size(22.dp))
                Spacer(Modifier.width(10.dp))
            }
            Text(text, style = MaterialTheme.typography.labelLarge, color = if (enabled) Color.White else Palette.Muted)
        }
    }
}

@Composable
fun OutlineButton(text: String, icon: ImageVector?, modifier: Modifier = Modifier, onClick: () -> Unit) {
    Row(
        modifier
            .height(58.dp)
            .clip(RoundedCornerShape(18.dp))
            .border(BorderStroke(1.dp, Palette.Stroke), RoundedCornerShape(18.dp))
            .background(Palette.Surface.copy(alpha = 0.6f))
            .clickable(onClick = onClick)
            .padding(horizontal = 18.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.Center
    ) {
        if (icon != null) {
            Icon(icon, null, tint = Palette.Text, modifier = Modifier.size(20.dp))
            Spacer(Modifier.width(8.dp))
        }
        Text(text, style = MaterialTheme.typography.labelLarge, color = Palette.Text)
    }
}

@Composable
fun Chip(text: String, icon: ImageVector, onClick: () -> Unit) {
    Row(
        Modifier
            .clip(RoundedCornerShape(50))
            .background(Palette.SurfaceHi)
            .border(BorderStroke(1.dp, Palette.Stroke), RoundedCornerShape(50))
            .clickable(onClick = onClick)
            .padding(horizontal = 14.dp, vertical = 9.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Icon(icon, null, tint = Palette.Cyan, modifier = Modifier.size(16.dp))
        Spacer(Modifier.width(6.dp))
        Text(text, style = MaterialTheme.typography.labelMedium, color = Palette.Text)
    }
}

@Composable
fun Pill(text: String, color: Color, modifier: Modifier = Modifier) {
    Box(
        modifier
            .clip(RoundedCornerShape(50))
            .background(color.copy(alpha = 0.16f))
            .border(BorderStroke(1.dp, color.copy(alpha = 0.45f)), RoundedCornerShape(50))
            .padding(horizontal = 10.dp, vertical = 4.dp)
    ) {
        Text(text, style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.Bold), color = color)
    }
}

/** Logo: pierscien skanu z gradientem i kropka. */
@Composable
fun LogoMark(size: Dp = 34.dp) {
    Canvas(Modifier.size(size)) {
        val s = this.size.minDimension
        val stroke = s * 0.13f
        drawArc(
            Brush.sweepGradient(listOf(Palette.Violet, Palette.Cyan, Palette.Violet)), -90f, 300f, false,
            topLeft = Offset(stroke / 2, stroke / 2), size = Size(s - stroke, s - stroke),
            style = Stroke(stroke, cap = StrokeCap.Round)
        )
        drawCircle(Palette.Cyan, radius = stroke * 0.75f, center = Offset(s * 0.5f, s * 0.5f))
    }
}

/** Wskaznik wyniku: luk 270 stopni, wypelniony do p, kolor wg werdyktu. */
@Composable
fun ScoreGauge(p: Float, color: Color, modifier: Modifier = Modifier, center: @Composable () -> Unit) {
    Box(modifier, contentAlignment = Alignment.Center) {
        Canvas(Modifier.fillMaxSize()) {
            val stroke = size.minDimension * 0.075f
            val inset = stroke / 2 + 6.dp.toPx()
            val arcSize = Size(size.width - 2 * inset, size.height - 2 * inset)
            val tl = Offset(inset, inset)
            drawArc(Color.White.copy(alpha = 0.07f), 135f, 270f, false, tl, arcSize, style = Stroke(stroke, cap = StrokeCap.Round))
            // poswiata pod lukiem
            drawArc(color.copy(alpha = 0.18f), 135f, 270f * p, false, tl, arcSize,
                style = Stroke(stroke * 2.2f, cap = StrokeCap.Round))
            drawArc(
                Brush.sweepGradient(listOf(color.copy(alpha = 0.55f), color, color.copy(alpha = 0.55f))),
                135f, 270f * p, false, tl, arcSize, style = Stroke(stroke, cap = StrokeCap.Round)
            )
        }
        center()
    }
}

/** Animowany pierscien "skanowania" na czas analizy. */
@Composable
fun ScanningRing(modifier: Modifier = Modifier, content: @Composable () -> Unit) {
    val tr = rememberInfiniteTransition(label = "scan")
    val angle by tr.animateFloat(0f, 360f, infiniteRepeatable(tween(1400, easing = LinearEasing)), label = "a")
    val pulse by tr.animateFloat(0.55f, 1f, infiniteRepeatable(tween(900), RepeatMode.Reverse), label = "p")
    Box(modifier, contentAlignment = Alignment.Center) {
        Canvas(Modifier.fillMaxSize()) {
            val stroke = size.minDimension * 0.06f
            val inset = stroke / 2 + 4.dp.toPx()
            val arcSize = Size(size.width - 2 * inset, size.height - 2 * inset)
            drawArc(Color.White.copy(alpha = 0.06f), 0f, 360f, false, Offset(inset, inset), arcSize, style = Stroke(stroke))
            rotate(angle) {
                drawArc(
                    Brush.sweepGradient(listOf(Color.Transparent, Palette.Violet, Palette.Cyan)), 0f, 300f, false,
                    Offset(inset, inset), arcSize, style = Stroke(stroke, cap = StrokeCap.Round)
                )
            }
        }
        Box(Modifier.alpha(pulse)) { content() }
    }
}

/** Skala progow: czlowiek < 30% | niepewne | AI >= 60%, ze znacznikiem p. */
@Composable
fun ThresholdScale(p: Float, modifier: Modifier = Modifier) {
    Column(modifier) {
        Box(Modifier.fillMaxWidth().height(14.dp)) {
            Canvas(Modifier.fillMaxSize()) {
                val h = 8.dp.toPx()
                val y = (size.height - h) / 2
                val w = size.width
                val r = androidx.compose.ui.geometry.CornerRadius(h / 2)
                drawRoundRect(Palette.Human.copy(alpha = 0.75f), Offset(0f, y), Size(w * 0.3f - 2, h), r)
                drawRoundRect(Palette.Unsure.copy(alpha = 0.75f), Offset(w * 0.3f + 2, y), Size(w * 0.3f - 4, h), r)
                drawRoundRect(Palette.Ai.copy(alpha = 0.75f), Offset(w * 0.6f + 2, y), Size(w * 0.4f - 2, h), r)
                val x = (w * p).coerceIn(7f, w - 7f)
                drawCircle(Color.White, radius = 7.dp.toPx(), center = Offset(x, size.height / 2))
                drawCircle(Palette.Ink, radius = 3.dp.toPx(), center = Offset(x, size.height / 2))
            }
        }
        Spacer(Modifier.height(6.dp))
        Row(Modifier.fillMaxWidth()) {
            Text("Człowiek", style = MaterialTheme.typography.labelMedium, color = Palette.Human, modifier = Modifier.weight(0.3f))
            Text("Niepewne", style = MaterialTheme.typography.labelMedium, color = Palette.Unsure, modifier = Modifier.weight(0.3f))
            Text("AI", style = MaterialTheme.typography.labelMedium, color = Palette.Ai, modifier = Modifier.weight(0.4f))
        }
    }
}

@Composable
fun Bar(p: Float, color: Color, modifier: Modifier = Modifier) {
    Box(modifier.height(6.dp).clip(CircleShape).background(Color.White.copy(alpha = 0.07f))) {
        Box(Modifier.fillMaxWidth(p.coerceIn(0.02f, 1f)).height(6.dp).clip(CircleShape).background(color))
    }
}

@Composable
fun SectionTitle(text: String, modifier: Modifier = Modifier) {
    Text(text.uppercase(), style = MaterialTheme.typography.labelMedium, color = Palette.Muted, modifier = modifier.padding(start = 4.dp))
}
