package pl.projekt.detektorai.kev

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import java.io.File
import java.io.FileInputStream
import java.nio.LongBuffer
import java.nio.channels.FileChannel

enum class Verdict { AI, HUMAN, UNSURE }

data class WindowScore(val index: Int, val words: Int, val pAi: Double, val text: String)

data class TextStats(val words: Int, val uniqueWords: Int, val sentences: Int, val paragraphs: Int, val characters: Int)

data class Analysis(
    val pAi: Double,
    val verdict: Verdict,
    val windows: List<WindowScore>,
    val stats: TextStats,
    val warnings: List<String>,
    val millis: Long,
    val timestamp: Long = System.currentTimeMillis(),
    val preview: String = "",
)

/**
 * Kev-0.8B v5 na telefonie: ONNX z wagami 8 bit (onnxruntime, CPU), bez sieci. Ten sam potok co aplikacja webowa:
 * clean_essay -> okna <= 330 slow z pelnych zdan -> p(AI) z kazdego okna -> srednia -> progi 60% / 30%.
 */
class KevDetector private constructor(
    private val env: OrtEnvironment,
    private val session: OrtSession,
    private val encoder: KevEncoder,
    val meta: KevMeta,
    private val mapped: Any?,          // zmapowany model trzymamy przy zyciu razem z sesja
) : AutoCloseable {

    companion object {
        private const val MODEL = "kev_v5.onnx"
        private val WORD = Regex("[A-Za-z0-9']+")

        fun load(ctx: Context, progress: (String, Float) -> Unit): KevDetector {
            val am = ctx.assets
            progress("Wczytuję słownik", 0.05f)
            val meta = KevMeta(am.open("kev_meta.json").bufferedReader().use { it.readText() })
            val tok = ByteBpeTokenizer(am.open("vocab.txt").bufferedReader(), am.open("merges.txt").bufferedReader(),
                meta.addedTokens)
            progress("Ładuję sieć neuronową (0,8 GB)", 0.2f)
            val env = OrtEnvironment.getEnvironment()
            val opts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(Runtime.getRuntime().availableProcessors().coerceIn(2, 4))
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.EXTENDED_OPT)
            }
            var mapped: java.nio.MappedByteBuffer? = null
            val session = try {
                // APK trzyma model bez kompresji -> mapujemy go prosto z pliku APK (bez kopii na dysku)
                am.openFd(MODEL).use { fd ->
                    FileInputStream(fd.fileDescriptor).channel.use { ch ->
                        val buf = ch.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
                        mapped = buf
                        env.createSession(buf, opts)
                    }
                }
            } catch (e: Exception) {
                mapped = null
                val f = File(ctx.filesDir, MODEL)
                if (!f.exists()) {
                    progress("Rozpakowuję model", 0.3f)
                    am.open(MODEL).use { i -> f.outputStream().use { o -> i.copyTo(o, 1 shl 20) } }
                }
                env.createSession(f.absolutePath, opts)
            }
            progress("Gotowe", 1f)
            return KevDetector(env, session, KevEncoder(tok, meta), meta, mapped)
        }

        fun stats(text: String): TextStats {
            val clean = text.trim()
            val words = WORD.findAll(clean.lowercase()).map { it.value }.toList()
            return TextStats(
                words = EssayText.wordCount(clean),           // jak licznik w edytorze i we fragmentach
                uniqueWords = words.toSet().size,
                sentences = clean.split(Regex("[.!?]+")).count { it.isNotBlank() },
                paragraphs = clean.lines().count { it.isNotBlank() },
                characters = clean.length,
            )
        }

        fun windowCount(text: String): Int = if (text.isBlank()) 0 else EssayText.windowsForApp(text).size
    }

    fun verdict(p: Double) = when {
        p >= meta.aiThreshold -> Verdict.AI
        p < meta.humanThreshold -> Verdict.HUMAN
        else -> Verdict.UNSURE
    }

    /** Jedno okno -> p(AI). */
    fun score(window: String): Double {
        val x = encoder.encode(window)
        OnnxTensor.createTensor(env, LongBuffer.wrap(x.ids), longArrayOf(1, x.ids.size.toLong())).use { ids ->
            OnnxTensor.createTensor(env, LongBuffer.wrap(x.readout), longArrayOf(x.readout.size.toLong())).use { ro ->
                session.run(mapOf("input_ids" to ids, "readout" to ro)).use { out ->
                    @Suppress("UNCHECKED_CAST")
                    val probs = out[0].value as FloatArray
                    return probs[1].toDouble()
                }
            }
        }
    }

    fun analyze(text: String, onWindow: (done: Int, total: Int) -> Unit = { _, _ -> }): Analysis {
        val t0 = System.currentTimeMillis()
        val clean = text.trim()
        val stats = stats(clean)
        val warnings = ArrayList<String>()
        if (stats.words < meta.minWords) warnings += "Tekst ma mniej niż ${meta.minWords} słów — wynik będzie mniej pewny."
        val wins = EssayText.windowsForApp(clean)
        val scores = ArrayList<WindowScore>()
        onWindow(0, wins.size)
        for ((i, w) in wins.withIndex()) {
            scores += WindowScore(i, EssayText.wordCount(w), score(w), w)
            onWindow(i + 1, wins.size)
        }
        val p = scores.sumOf { it.pAi } / scores.size
        val v = verdict(p)
        if (v == Verdict.UNSURE && scores.size > 1 && scores.any { it.pAi >= meta.aiThreshold })
            warnings += "Część fragmentów wygląda na AI, część na człowieka — możliwy tekst mieszany."
        return Analysis(p, v, scores, stats, warnings, System.currentTimeMillis() - t0,
            preview = clean.replace(Regex("\\s+"), " ").take(160))
    }

    override fun close() {
        session.close()
    }
}
