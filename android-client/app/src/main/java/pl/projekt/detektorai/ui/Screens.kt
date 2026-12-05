package pl.projekt.detektorai.ui

import android.content.Intent
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowBack
import androidx.compose.material.icons.rounded.AutoAwesome
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.ContentPaste
import androidx.compose.material.icons.rounded.DeleteOutline
import androidx.compose.material.icons.rounded.Description
import androidx.compose.material.icons.rounded.History
import androidx.compose.material.icons.rounded.Info
import androidx.compose.material.icons.rounded.Lock
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.Share
import androidx.compose.material.icons.rounded.WarningAmber
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.delay
import pl.projekt.detektorai.DetectorViewModel
import pl.projekt.detektorai.ModelState
import pl.projekt.detektorai.Screen
import pl.projekt.detektorai.kev.Analysis
import pl.projekt.detektorai.kev.EssayText
import pl.projekt.detektorai.kev.Verdict
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.roundToInt

@Composable
fun App(vm: DetectorViewModel) {
    val screen by vm.screen.collectAsState()
    val model by vm.model.collectAsState()
    DetektorTheme {
        GlowBackground {
            Column(Modifier.fillMaxSize().statusBarsPadding().navigationBarsPadding().imePadding()) {
                TopBar(screen, onBack = { vm.go(Screen.Editor) }, onHistory = { vm.go(Screen.History) }, onAbout = { vm.go(Screen.About) })
                AnimatedContent(
                    targetState = screen,
                    contentKey = { it::class },
                    transitionSpec = {
                        (fadeIn(tween(260)) + slideInVertically(tween(320)) { it / 14 }) togetherWith fadeOut(tween(160))
                    },
                    label = "screen",
                    modifier = Modifier.weight(1f)
                ) { s ->
                    when (s) {
                        Screen.Editor -> EditorScreen(vm, model)
                        is Screen.Running -> RunningScreen(s)
                        is Screen.Result -> ResultScreen(s.analysis, onNew = { vm.newAnalysis() },
                            onBack = { vm.go(if (s.fromHistory) Screen.History else Screen.Editor) })
                        Screen.History -> HistoryScreen(vm)
                        Screen.About -> AboutScreen(model)
                    }
                }
            }
            if (screen !is Screen.Editor && screen !is Screen.Running) BackHandler { vm.go(Screen.Editor) }
        }
    }
}

@Composable
private fun TopBar(screen: Screen, onBack: () -> Unit, onHistory: () -> Unit, onAbout: () -> Unit) {
    Row(Modifier.fillMaxWidth().padding(start = 16.dp, end = 8.dp, top = 10.dp, bottom = 6.dp), verticalAlignment = Alignment.CenterVertically) {
        val sub = screen is Screen.History || screen is Screen.About
        if (sub) {
            IconButton(onClick = onBack) { Icon(Icons.AutoMirrored.Rounded.ArrowBack, "Wstecz", tint = Palette.Text) }
        } else {
            LogoMark(32.dp)
            Spacer(Modifier.width(12.dp))
        }
        Column(Modifier.weight(1f)) {
            Text(
                when (screen) { Screen.History -> "Historia"; Screen.About -> "O detektorze"; else -> "Detektor AI" },
                style = MaterialTheme.typography.titleLarge, color = Palette.Text
            )
            if (!sub) Text("Kev-0.8B v5 · offline", style = MaterialTheme.typography.labelMedium, color = Palette.Muted)
        }
        if (!sub) {
            IconButton(onClick = onHistory) { Icon(Icons.Rounded.History, "Historia", tint = Palette.Text) }
            IconButton(onClick = onAbout) { Icon(Icons.Rounded.Info, "O detektorze", tint = Palette.Text) }
        }
    }
}

// ============================================================================ edytor

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun EditorScreen(vm: DetectorViewModel, model: ModelState) {
    val text by vm.text.collectAsState()
    val ctx = LocalContext.current
    val clipboard = LocalClipboardManager.current
    val words = remember(text) { EssayText.wordCount(text) }
    val pick = rememberLauncherForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) runCatching {
            ctx.contentResolver.openInputStream(uri)?.bufferedReader()?.use { it.readText() }
        }.getOrNull()?.let { vm.setText(it) }
    }
    Column(Modifier.fillMaxSize()) {
    Column(Modifier.weight(1f).verticalScroll(rememberScrollState()).padding(horizontal = 18.dp)) {
        Spacer(Modifier.height(14.dp))
        Text("Czy ten esej\nnapisała AI?", style = MaterialTheme.typography.headlineMedium.copy(fontSize = 32.sp, lineHeight = 36.sp),
            color = Palette.Text)
        Spacer(Modifier.height(10.dp))
        Row(verticalAlignment = Alignment.CenterVertically) {
            Icon(Icons.Rounded.Lock, null, tint = Palette.Human, modifier = Modifier.size(15.dp))
            Spacer(Modifier.width(6.dp))
            Text("Analiza w całości na telefonie — tekst nigdzie nie wychodzi.", style = MaterialTheme.typography.bodyMedium,
                color = Palette.Muted)
        }
        Spacer(Modifier.height(18.dp))

        AnimatedVisibility(model !is ModelState.Ready) { ModelBanner(model) }

        GlassCard(Modifier.fillMaxWidth(), padding = 0.dp) {
            Box(Modifier.fillMaxWidth().heightIn(min = 250.dp, max = 400.dp).padding(18.dp)) {
                if (text.isEmpty()) Text(
                    "Wklej tu esej po angielsku (najlepiej 150+ słów)…",
                    style = MaterialTheme.typography.bodyLarge, color = Palette.Muted.copy(alpha = 0.7f)
                )
                BasicTextField(
                    value = text, onValueChange = vm::setText,
                    textStyle = MaterialTheme.typography.bodyLarge.copy(color = Palette.Text),
                    cursorBrush = SolidColor(Palette.Cyan),
                    modifier = Modifier.fillMaxWidth().heightIn(min = 214.dp, max = 364.dp)
                )
            }
            Row(
                Modifier.fillMaxWidth().background(Color.White.copy(alpha = 0.03f)).padding(horizontal = 18.dp, vertical = 12.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                val frags = remember(text) { if (words == 0) 0 else EssayText.windowsForApp(text).size }
                Text(
                    if (words == 0) "Pusto" else "$words ${plural(words, "słowo", "słowa", "słów")} · $frags ${plural(frags, "fragment", "fragmenty", "fragmentów")}",
                    style = MaterialTheme.typography.labelMedium, color = if (words in 1 until 150) Palette.Unsure else Palette.Muted,
                    modifier = Modifier.weight(1f)
                )
                if (text.isNotEmpty()) Icon(Icons.Rounded.Close, "Wyczyść", tint = Palette.Muted,
                    modifier = Modifier.size(20.dp).clickable { vm.setText("") })
            }
        }
        Spacer(Modifier.height(14.dp))
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Chip("Wklej", Icons.Rounded.ContentPaste) { clipboard.getText()?.text?.let { vm.setText(it) } }
            Chip("Plik .txt", Icons.Rounded.Description) { pick.launch("text/*") }
            Chip("Przykład", Icons.Rounded.AutoAwesome) {
                vm.setText(ctx.assets.open("przyklad.txt").bufferedReader().use { it.readText() })
            }
        }
        Spacer(Modifier.height(16.dp))
        Text(
            "Model rozpoznaje eseje akademickie po angielsku. Wynik to prawdopodobieństwo, nie dowód.",
            style = MaterialTheme.typography.labelMedium, color = Palette.Muted, textAlign = TextAlign.Center,
            modifier = Modifier.fillMaxWidth().padding(horizontal = 12.dp)
        )
        Spacer(Modifier.height(16.dp))
    }
    Box(Modifier.fillMaxWidth().background(Brush.verticalGradient(listOf(Color.Transparent, Palette.Ink.copy(alpha = 0.9f))))
        .padding(horizontal = 18.dp, vertical = 12.dp)) {
        val ready = model is ModelState.Ready
        GradientButton(
            text = when {
                text.isBlank() -> "Wklej tekst, aby zacząć"
                !ready -> "Czekam na model…"
                else -> "Analizuj"
            },
            icon = Icons.Rounded.AutoAwesome,
            enabled = ready && words > 0,
            modifier = Modifier.fillMaxWidth()
        ) { vm.analyze() }
    }
    }
}

@Composable
private fun ModelBanner(model: ModelState) {
    Column {
        GlassCard(Modifier.fillMaxWidth(), padding = 16.dp) {
            when (model) {
                is ModelState.Loading -> {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        LogoMark(22.dp)
                        Spacer(Modifier.width(10.dp))
                        Text(model.step + "…", style = MaterialTheme.typography.titleMedium, color = Palette.Text,
                            modifier = Modifier.weight(1f))
                    }
                    Spacer(Modifier.height(12.dp))
                    LinearProgressIndicator(
                        modifier = Modifier.fillMaxWidth().height(6.dp).clip(CircleShape),
                        color = Palette.Cyan, trackColor = Color.White.copy(alpha = 0.07f)
                    )
                    Spacer(Modifier.height(10.dp))
                    Text("Pierwsze uruchomienie trwa dłużej — sieć ma 0,8 mld parametrów. Możesz już wkleić tekst.",
                        style = MaterialTheme.typography.labelMedium, color = Palette.Muted)
                }
                is ModelState.Failed -> {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Icon(Icons.Rounded.WarningAmber, null, tint = Palette.Ai)
                        Spacer(Modifier.width(10.dp))
                        Text("Nie udało się wczytać modelu", style = MaterialTheme.typography.titleMedium, color = Palette.Text)
                    }
                    Spacer(Modifier.height(6.dp))
                    Text(model.message, style = MaterialTheme.typography.labelMedium, color = Palette.Muted)
                }
                ModelState.Ready -> {}
            }
        }
        Spacer(Modifier.height(14.dp))
    }
}

// ============================================================================ analiza w toku

@Composable
private fun RunningScreen(s: Screen.Running) {
    var now by remember { mutableLongStateOf(System.currentTimeMillis()) }
    LaunchedEffect(Unit) { while (true) { now = System.currentTimeMillis(); delay(200) } }
    Column(Modifier.fillMaxSize().padding(24.dp), horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.Center) {
        ScanningRing(Modifier.size(220.dp)) {
            Column(horizontalAlignment = Alignment.CenterHorizontally) {
                Text("${((now - s.startedAt) / 100) / 10.0}".replace('.', ',') + " s",
                    style = MaterialTheme.typography.headlineMedium, color = Palette.Text)
                Text("analiza", style = MaterialTheme.typography.labelMedium, color = Palette.Muted)
            }
        }
        Spacer(Modifier.height(32.dp))
        Text(
            if (s.total > 0) "Fragment ${minOf(s.done + 1, s.total)} z ${s.total}" else "Przygotowuję tekst",
            style = MaterialTheme.typography.titleLarge, color = Palette.Text
        )
        Spacer(Modifier.height(8.dp))
        Text("Kev czyta tekst token po tokenie i ocenia, czy styl pasuje do modeli językowych.",
            style = MaterialTheme.typography.bodyMedium, color = Palette.Muted, textAlign = TextAlign.Center)
        Spacer(Modifier.height(20.dp))
        if (s.total > 1) Bar(s.done.toFloat() / s.total, Palette.Cyan, Modifier.width(200.dp))
    }
}

// ============================================================================ wynik

private fun verdictTitle(v: Verdict) = when (v) {
    Verdict.AI -> "Prawdopodobnie AI"
    Verdict.HUMAN -> "Prawdopodobnie człowiek"
    Verdict.UNSURE -> "Wynik niepewny"
}

private fun verdictDesc(a: Analysis) = when (a.verdict) {
    Verdict.AI -> "Styl tekstu mocno przypomina eseje generowane przez modele językowe."
    Verdict.HUMAN -> "Nie widać typowych śladów generowania przez AI."
    Verdict.UNSURE -> "Sygnały są mieszane — tekst mógł być edytowany albo częściowo wygenerowany."
}

private fun pct(p: Double) = "${(p * 100).roundToInt()}%"

@Composable
private fun ResultScreen(a: Analysis, onNew: () -> Unit, onBack: () -> Unit) {
    val ctx = LocalContext.current
    val color = Palette.of(a.verdict)
    val anim = remember(a.timestamp) { Animatable(0f) }
    LaunchedEffect(a.timestamp) { anim.animateTo(a.pAi.toFloat(), tween(1200, easing = FastOutSlowInEasing)) }
    BackHandler(onBack = onBack)
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(horizontal = 18.dp),
        horizontalAlignment = Alignment.CenterHorizontally) {
        Spacer(Modifier.height(8.dp))
        ScoreGauge(anim.value, color, Modifier.size(250.dp)) {
            Column(horizontalAlignment = Alignment.CenterHorizontally) {
                Text("${(anim.value * 100).roundToInt()}%", style = MaterialTheme.typography.displayLarge, color = Palette.Text)
                Text("szansa, że AI", style = MaterialTheme.typography.labelMedium, color = Palette.Muted)
            }
        }
        Pill(verdictTitle(a.verdict).uppercase(), color)
        Spacer(Modifier.height(10.dp))
        Text(verdictDesc(a), style = MaterialTheme.typography.bodyMedium, color = Palette.Muted, textAlign = TextAlign.Center,
            modifier = Modifier.padding(horizontal = 16.dp))
        Spacer(Modifier.height(20.dp))
        GlassCard(Modifier.fillMaxWidth()) {
            ThresholdScale(a.pAi.toFloat())
        }
        a.warnings.forEach { w ->
            Spacer(Modifier.height(10.dp))
            Row(
                Modifier.fillMaxWidth().clip(RoundedCornerShape(16.dp)).background(Palette.Unsure.copy(alpha = 0.1f))
                    .border(BorderStroke(1.dp, Palette.Unsure.copy(alpha = 0.35f)), RoundedCornerShape(16.dp)).padding(14.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Icon(Icons.Rounded.WarningAmber, null, tint = Palette.Unsure, modifier = Modifier.size(20.dp))
                Spacer(Modifier.width(10.dp))
                Text(w, style = MaterialTheme.typography.bodyMedium, color = Palette.Text)
            }
        }
        Spacer(Modifier.height(22.dp))
        SectionTitle("Fragmenty (${a.windows.size})", Modifier.fillMaxWidth())
        Spacer(Modifier.height(8.dp))
        a.windows.forEach { w ->
            var open by remember { mutableStateOf(false) }
            GlassCard(Modifier.fillMaxWidth().padding(bottom = 10.dp).clickable { open = !open }, padding = 16.dp) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text("#${w.index + 1}", style = MaterialTheme.typography.titleMedium, color = Palette.Text)
                    Spacer(Modifier.width(10.dp))
                    Text("${w.words} słów", style = MaterialTheme.typography.labelMedium, color = Palette.Muted, modifier = Modifier.weight(1f))
                    Pill(pct(w.pAi) + " AI", Palette.forP(w.pAi))
                }
                Spacer(Modifier.height(10.dp))
                Bar(w.pAi.toFloat(), Palette.forP(w.pAi), Modifier.fillMaxWidth())
                Spacer(Modifier.height(10.dp))
                Text(w.text, style = MaterialTheme.typography.bodyMedium, color = Palette.Muted,
                    maxLines = if (open) Int.MAX_VALUE else 3, overflow = TextOverflow.Ellipsis)
            }
        }
        Spacer(Modifier.height(12.dp))
        SectionTitle("Tekst", Modifier.fillMaxWidth())
        Spacer(Modifier.height(8.dp))
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            Stat("Słowa", "${a.stats.words}", Modifier.weight(1f))
            Stat("Unikalne", "${a.stats.uniqueWords}", Modifier.weight(1f))
        }
        Spacer(Modifier.height(10.dp))
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            Stat("Zdania", "${a.stats.sentences}", Modifier.weight(1f))
            Stat("Czas analizy", "${"%.1f".format(Locale("pl"), a.millis / 1000.0)} s", Modifier.weight(1f))
        }
        Spacer(Modifier.height(22.dp))
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            OutlineButton("Udostępnij", Icons.Rounded.Share, Modifier.weight(1f)) {
                val msg = "Detektor AI (Kev-0.8B v5): ${verdictTitle(a.verdict)} — ${pct(a.pAi)} szansy, że tekst napisała AI " +
                    "(${a.windows.size} ${plural(a.windows.size, "fragment", "fragmenty", "fragmentów")}, ${a.stats.words} słów)."
                ctx.startActivity(Intent.createChooser(Intent(Intent.ACTION_SEND).setType("text/plain")
                    .putExtra(Intent.EXTRA_TEXT, msg), "Udostępnij wynik"))
            }
            GradientButton("Nowa analiza", Icons.Rounded.Refresh, modifier = Modifier.weight(1.3f), onClick = onNew)
        }
        Spacer(Modifier.height(14.dp))
        Text("Detektor może się mylić — zwłaszcza na krótkich, prostych tekstach. Nie traktuj wyniku jako jedynego dowodu.",
            style = MaterialTheme.typography.labelMedium, color = Palette.Muted, textAlign = TextAlign.Center)
        Spacer(Modifier.height(24.dp))
    }
}

@Composable
private fun Stat(label: String, value: String, modifier: Modifier) {
    GlassCard(modifier, padding = 16.dp) {
        Text(label, style = MaterialTheme.typography.labelMedium, color = Palette.Muted)
        Spacer(Modifier.height(4.dp))
        Text(value, style = MaterialTheme.typography.titleLarge.copy(fontWeight = FontWeight.Bold), color = Palette.Text)
    }
}

// ============================================================================ historia

@Composable
private fun HistoryScreen(vm: DetectorViewModel) {
    val items by vm.history.collectAsState()
    val fmt = remember { SimpleDateFormat("d MMM, HH:mm", Locale("pl")) }
    if (items.isEmpty()) {
        Column(Modifier.fillMaxSize().padding(32.dp), horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.Center) {
            Icon(Icons.Rounded.History, null, tint = Palette.Muted, modifier = Modifier.size(48.dp))
            Spacer(Modifier.height(12.dp))
            Text("Brak analiz", style = MaterialTheme.typography.titleLarge, color = Palette.Text)
            Text("Wyniki zapisują się tylko na tym telefonie.", style = MaterialTheme.typography.bodyMedium, color = Palette.Muted)
        }
        return
    }
    LazyColumn(Modifier.fillMaxSize().padding(horizontal = 18.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
        items(items, key = { it.timestamp }) { a ->
            val c = Palette.of(a.verdict)
            GlassCard(Modifier.fillMaxWidth().clickable { vm.go(Screen.Result(a, fromHistory = true)) }, padding = 16.dp) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Box(Modifier.size(52.dp).clip(CircleShape).background(c.copy(alpha = 0.14f))
                        .border(BorderStroke(1.5.dp, c.copy(alpha = 0.6f)), CircleShape), contentAlignment = Alignment.Center) {
                        Text(pct(a.pAi), style = MaterialTheme.typography.labelLarge, color = c)
                    }
                    Spacer(Modifier.width(14.dp))
                    Column(Modifier.weight(1f)) {
                        Text(verdictTitle(a.verdict), style = MaterialTheme.typography.titleMedium, color = Palette.Text)
                        Text("${fmt.format(Date(a.timestamp))} · ${a.stats.words} słów", style = MaterialTheme.typography.labelMedium,
                            color = Palette.Muted)
                        Spacer(Modifier.height(4.dp))
                        Text(a.preview, style = MaterialTheme.typography.bodyMedium, color = Palette.Muted, maxLines = 2,
                            overflow = TextOverflow.Ellipsis)
                    }
                }
            }
        }
        item {
            Row(Modifier.fillMaxWidth().padding(vertical = 8.dp), horizontalArrangement = Arrangement.Center) {
                Chip("Wyczyść historię", Icons.Rounded.DeleteOutline) { vm.clearHistory() }
            }
            Spacer(Modifier.height(16.dp))
        }
    }
}

// ============================================================================ o detektorze

@Composable
private fun AboutScreen(model: ModelState) {
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(horizontal = 18.dp)) {
        GlassCard(Modifier.fillMaxWidth()) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                LogoMark(40.dp)
                Spacer(Modifier.width(14.dp))
                Column {
                    Text("Kev-0.8B v5", style = MaterialTheme.typography.titleLarge, color = Palette.Text)
                    Text(if (model is ModelState.Ready) "Model wczytany · działa offline" else "Model się wczytuje…",
                        style = MaterialTheme.typography.labelMedium, color = if (model is ModelState.Ready) Palette.Human else Palette.Muted)
                }
            }
            Spacer(Modifier.height(12.dp))
            Text("Qwen3.5-0.8B douczony (LoRA) na ~20 tys. esejów ludzi i tysiącach esejów z kilkunastu modeli AI " +
                "(GPT, Claude, Gemini, Grok, Kimi, Llama…), w tym „eleganckich” esejach pisanych tak, by zmylić detektory. " +
                "Na telefonie działa wersja z wagami 8-bitowymi (ONNX Runtime) — wyniki jak na komputerze z GPU.",
                style = MaterialTheme.typography.bodyMedium, color = Palette.Muted)
        }
        Spacer(Modifier.height(18.dp))
        SectionTitle("Skuteczność (testy)")
        Spacer(Modifier.height(8.dp))
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            Stat("AUC test", "0,997", Modifier.weight(1f))
            Stat("Fałszywe alarmy", "~0,2%", Modifier.weight(1f))
        }
        Spacer(Modifier.height(10.dp))
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            Stat("Trudne eseje AI", "66/66", Modifier.weight(1f))
            Stat("Wykrywanie AI", "~97%", Modifier.weight(1f))
        }
        Spacer(Modifier.height(18.dp))
        SectionTitle("Jak to działa")
        Spacer(Modifier.height(8.dp))
        GlassCard(Modifier.fillMaxWidth()) {
            Bullet("Tekst jest czyszczony (nagłówki, bibliografia, typografia) i dzielony na fragmenty do 330 słów z pełnych zdań.")
            Bullet("Każdy fragment dostaje prawdopodobieństwo, że napisała go AI; wynik to średnia.")
            Bullet("AI ≥ 60%, człowiek < 30%, pomiędzy — wynik niepewny.")
            Bullet("Wszystko liczy się na telefonie. Tekst ani wynik nie są nigdzie wysyłane.")
        }
        Spacer(Modifier.height(18.dp))
        SectionTitle("Ograniczenia")
        Spacer(Modifier.height(8.dp))
        GlassCard(Modifier.fillMaxWidth()) {
            Bullet("Tylko angielskie eseje akademickie — inne teksty dają niewiarygodne wyniki.")
            Bullet("Krótkie, proste teksty osobiste bywają mylone z AI.")
            Bullet("Wynik to wskazówka, nie dowód. Nie używaj go jako jedynej podstawy oceny.")
        }
        Spacer(Modifier.height(24.dp))
    }
}

@Composable
private fun Bullet(text: String) {
    Row(Modifier.padding(vertical = 5.dp)) {
        Box(Modifier.padding(top = 7.dp).size(6.dp).clip(CircleShape).background(Palette.Accent))
        Spacer(Modifier.width(12.dp))
        Text(text, style = MaterialTheme.typography.bodyMedium, color = Palette.Text)
    }
}

private fun plural(n: Int, one: String, few: String, many: String): String = when {
    n == 1 -> one
    n % 10 in 2..4 && n % 100 !in 12..14 -> few
    else -> many
}
