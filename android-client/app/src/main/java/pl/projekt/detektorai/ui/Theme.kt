package pl.projekt.detektorai.ui

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp
import pl.projekt.detektorai.kev.Verdict

object Palette {
    val Ink = Color(0xFF0B0E14)
    val Surface = Color(0xFF141922)
    val SurfaceHi = Color(0xFF1B2230)
    val Stroke = Color(0x22FFFFFF)
    val Text = Color(0xFFEDEFF5)
    val Muted = Color(0xFF8C93A6)
    val Violet = Color(0xFF7C6CFF)
    val Cyan = Color(0xFF3FD0FF)
    val Ai = Color(0xFFFF5D73)
    val Human = Color(0xFF2EE6A6)
    val Unsure = Color(0xFFFFC24B)

    val Accent = Brush.linearGradient(listOf(Violet, Cyan))

    fun of(v: Verdict) = when (v) {
        Verdict.AI -> Ai
        Verdict.HUMAN -> Human
        Verdict.UNSURE -> Unsure
    }

    /** Kolor dla p(AI) na skali: zielony < 30% < zolty < 60% < czerwony. */
    fun forP(p: Double) = when {
        p >= 0.6 -> Ai
        p < 0.3 -> Human
        else -> Unsure
    }
}

private val Scheme = darkColorScheme(
    primary = Palette.Violet,
    onPrimary = Color.White,
    secondary = Palette.Cyan,
    background = Palette.Ink,
    onBackground = Palette.Text,
    surface = Palette.Surface,
    onSurface = Palette.Text,
    surfaceVariant = Palette.SurfaceHi,
    onSurfaceVariant = Palette.Muted,
    outline = Palette.Stroke,
    error = Palette.Ai,
)

private val Type = Typography(
    displayLarge = TextStyle(fontSize = 56.sp, fontWeight = FontWeight.Black, letterSpacing = (-2).sp),
    headlineMedium = TextStyle(fontSize = 26.sp, fontWeight = FontWeight.Bold, letterSpacing = (-0.5).sp),
    titleLarge = TextStyle(fontSize = 20.sp, fontWeight = FontWeight.SemiBold),
    titleMedium = TextStyle(fontSize = 16.sp, fontWeight = FontWeight.SemiBold),
    bodyLarge = TextStyle(fontSize = 16.sp, lineHeight = 24.sp),
    bodyMedium = TextStyle(fontSize = 14.sp, lineHeight = 20.sp),
    labelLarge = TextStyle(fontSize = 15.sp, fontWeight = FontWeight.SemiBold, letterSpacing = 0.2.sp),
    labelMedium = TextStyle(fontSize = 12.sp, fontWeight = FontWeight.Medium, letterSpacing = 0.4.sp),
)

@Composable
fun DetektorTheme(content: @Composable () -> Unit) = MaterialTheme(colorScheme = Scheme, typography = Type, content = content)
