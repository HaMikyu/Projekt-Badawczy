package pl.projekt.detektorai.kev

import java.io.BufferedReader
import java.text.Normalizer
import java.util.regex.Pattern

/**
 * Tokenizer BPE na bajtach (jak tokenizer Qwen3.5 z HF): tokeny dodane -> NFC -> podzial regexem -> bajty jako znaki
 * (mapa GPT-2) -> scalenia wg rangi. Czysta JVM (bez Androida), zeby dalo sie go sprawdzic testem na komputerze.
 */
class ByteBpeTokenizer(vocabLines: BufferedReader, mergeLines: BufferedReader, addedTokens: List<Pair<String, Int>>) {

    private val vocab = HashMap<String, Int>(1 shl 19)
    private val merges = LongIntMap(1 shl 19)          // (a, b) -> ranga << 20 | id scalonego
    private val added = addedTokens.sortedByDescending { it.first.length }
    private val cache = object : LinkedHashMap<String, IntArray>(4096, 0.75f, true) {
        override fun removeEldestEntry(e: MutableMap.MutableEntry<String, IntArray>) = size > 50_000
    }
    private val byteToId = IntArray(256)

    init {
        var id = 0
        vocabLines.forEachLine { vocab[it] = id++ }
        var rank = 0
        mergeLines.forEachLine { line ->
            if (line.isEmpty()) return@forEachLine
            val sp = line.indexOf(' ')
            val a = vocab[line.substring(0, sp)]
            val b = vocab[line.substring(sp + 1)]
            val m = vocab[line.substring(0, sp) + line.substring(sp + 1)]
            if (a != null && b != null && m != null) merges.putIfAbsent(key(a, b), (rank.toLong() shl 20 or m.toLong()))
            rank++
        }
        val map = bytesToUnicode()
        for (b in 0 until 256) byteToId[b] = vocab[map[b].toString()] ?: error("brak tokenu bajtu $b")
    }

    /** Tekst uzytkownika -> ids. Dla wejscia modelu uzyj [userTokens] (zamienia <|x|> zeby nie bylo tokenow sterujacych). */
    fun encode(text: String): IntArray {
        val out = IntArrayBuilder()
        var start = 0
        var i = 0
        while (i < text.length) {
            val hit = if (text[i] == '<') added.firstOrNull { text.startsWith(it.first, i) } else null
            if (hit != null) {
                if (i > start) encodePlain(text.substring(start, i), out)
                out.add(hit.second)
                i += hit.first.length
                start = i
            } else i++
        }
        if (start < text.length) encodePlain(text.substring(start), out)
        return out.toArray()
    }

    fun userTokens(text: String): IntArray = encode(SPECIAL.matcher(text).replaceAll("<¦$1¦>"))

    private fun encodePlain(text: String, out: IntArrayBuilder) {
        val norm = Normalizer.normalize(text, Normalizer.Form.NFC)
        val m = PRETOKEN.matcher(norm)
        while (m.find()) {
            val piece = m.group()
            val ids = synchronized(cache) { cache[piece] } ?: bpe(piece).also { synchronized(cache) { cache[piece] = it } }
            out.addAll(ids)
        }
    }

    private fun bpe(piece: String): IntArray {
        val bytes = piece.toByteArray(Charsets.UTF_8)
        var ids = IntArray(bytes.size) { byteToId[bytes[it].toInt() and 0xFF] }
        var n = ids.size
        while (n > 1) {
            var best = Long.MAX_VALUE
            var bestAt = -1
            for (j in 0 until n - 1) {
                val v = merges.get(key(ids[j], ids[j + 1]))
                if (v >= 0 && v < best) { best = v; bestAt = j }
            }
            if (bestAt < 0) break
            val a = ids[bestAt]
            val b = ids[bestAt + 1]
            val merged = (best and 0xFFFFF).toInt()
            // scal WSZYSTKIE wystapienia tej pary (od lewej, bez nakladania) - tak jak HF
            var w = 0
            var j = 0
            while (j < n) {
                if (j < n - 1 && ids[j] == a && ids[j + 1] == b) { ids[w++] = merged; j += 2 } else ids[w++] = ids[j++]
            }
            n = w
        }
        return ids.copyOf(n)
    }

    companion object {
        private val SPECIAL: Pattern = Pattern.compile("<\\|([A-Za-z0-9_]+)\\|>")
        /** `\s` regexu HF (Unicode White_Space) jawnie - Android (ICU) nie zna UNICODE_CHARACTER_CLASS. */
        private const val WS = "\\t\\n\\u000B\\f\\r \\u0085\\u00A0\\u1680\\u2000-\\u200A\\u2028\\u2029\\u202F\\u205F\\u3000"
        private val PRETOKEN: Pattern = Pattern.compile(
            "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^$WS\\p{L}\\p{M}\\p{N}]+[\\r\\n]*" +
                "|[$WS]*[\\r\\n]+|[$WS]+(?![^$WS])|[$WS]+"
        )

        private fun key(a: Int, b: Int) = (a.toLong() shl 32) or (b.toLong() and 0xFFFFFFFFL)

        /** Mapa GPT-2: bajt -> drukowalny znak Unicode. */
        fun bytesToUnicode(): CharArray {
            val bs = ArrayList<Int>()
            bs += ('!'.code..'~'.code); bs += (0xA1..0xAC); bs += (0xAE..0xFF)
            val cs = ArrayList(bs)
            var n = 0
            for (b in 0 until 256) if (b !in bs) { bs += b; cs += 256 + n; n++ }
            val out = CharArray(256)
            for (i in bs.indices) out[bs[i]] = cs[i].toChar()
            return out
        }
    }
}

/** Mapa long -> long (adresowanie otwarte), bez opakowywania 250 tys. scalen w obiekty. Brak klucza -> -1. */
internal class LongIntMap(capacity: Int) {
    private var keys = LongArray(capacity)
    private var vals = LongArray(capacity)
    private var used = BooleanArray(capacity)
    private var size = 0

    fun get(k: Long): Long {
        var i = slot(k, keys.size)
        while (used[i]) {
            if (keys[i] == k) return vals[i]
            i = (i + 1) and (keys.size - 1)
        }
        return -1
    }

    fun putIfAbsent(k: Long, v: Long) {
        if (size * 2 >= keys.size) grow()
        var i = slot(k, keys.size)
        while (used[i]) {
            if (keys[i] == k) return
            i = (i + 1) and (keys.size - 1)
        }
        used[i] = true; keys[i] = k; vals[i] = v; size++
    }

    private fun grow() {
        val ok = keys; val ov = vals; val ou = used
        keys = LongArray(ok.size * 2); vals = LongArray(ok.size * 2); used = BooleanArray(ok.size * 2); size = 0
        for (i in ok.indices) if (ou[i]) putIfAbsent(ok[i], ov[i])
    }

    private fun slot(k: Long, n: Int): Int {
        var h = k * -0x61c8864680b583ebL
        h = h xor (h ushr 29)
        return (h.toInt()) and (n - 1)
    }
}

internal class IntArrayBuilder {
    private var a = IntArray(256)
    var size = 0
        private set

    fun add(v: Int) {
        if (size == a.size) a = a.copyOf(a.size * 2)
        a[size++] = v
    }

    fun addAll(v: IntArray) = v.forEach { add(it) }
    fun toArray(): IntArray = a.copyOf(size)
}
