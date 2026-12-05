package pl.projekt.detektorai.kev

import java.util.regex.Pattern

/**
 * Port 1:1 z detektor/train/helpers.py: clean_essay, split_units, essay_windows, drop_last_sentence, flatten.
 * Model widzi tekst dokladnie tak jak w treningu - kazda roznica tutaj zmienia wynik. Testy: EssayPipelineTest.
 */
object EssayText {
    const val FULL_MAX_WORDS = 330

    /** Python `\s` dla str (str.isspace) - jawnie, bo Android (ICU) i JVM rozumieja `\s` inaczej. */
    private const val WS = "\\t\\n\\u000B\\f\\r\\u001C-\\u001F \\u0085\\u00A0\\u1680\\u2000-\\u200A\\u2028\\u2029\\u202F\\u205F\\u3000"
    private const val S = "[$WS]"
    private val TYPO = mapOf(
        '‘' to "'", '’' to "'", '‚' to "'", '‛' to "'", '′' to "'",
        '“' to "\"", '”' to "\"", '„' to "\"", '″' to "\"",
        '–' to "-", '—' to "-", '−' to "-", '…' to "...",
        ' ' to " ", ' ' to " ", ' ' to " ", '​' to "", '﻿' to "",
    )
    private val BOLD = Pattern.compile("\\*\\*|__")
    private val HEADING = Pattern.compile("^$S*#+$S*", Pattern.MULTILINE or Pattern.UNIX_LINES)
    private val REFS = Pattern.compile(
        "^$S*(references?|reference list|works cited|bibliography|works consulted|sources)$S*:?$S*$",
        Pattern.CASE_INSENSITIVE or Pattern.MULTILINE or Pattern.UNIX_LINES
    )
    private val SPACES = Pattern.compile("[ \\t]+")
    private val SENT_END = Pattern.compile("[.!?][\"')\\]]*$", Pattern.UNIX_LINES)
    private val SENT_SPLIT = Pattern.compile("(?:(?<=[.!?])|(?<=[.!?][\"')\\]]))$S+(?=[\"'(\\[]?[A-Z0-9])")
    private val FLAT = Pattern.compile("$S*\\n+$S*")
    private val LINE_BREAK = Regex("\r\n|[\n\r\u000B\u000C\u001C\u001D\u001E\u0085  ]")

    fun isSpace(c: Char) = c.isWhitespace() || c == '\u0085'

    fun strip(s: String): String {
        var a = 0
        var b = s.length
        while (a < b && isSpace(s[a])) a++
        while (b > a && isSpace(s[b - 1])) b--
        return s.substring(a, b)
    }

    /** len(s.split()) */
    fun wordCount(s: String): Int {
        var n = 0
        var inWord = false
        for (c in s) {
            if (isSpace(c)) inWord = false else if (!inWord) { inWord = true; n++ }
        }
        return n
    }

    /** re.split bez grup: zachowuje puste kawalki (tez na koncu), w przeciwienstwie do Pattern.split. */
    private fun pySplit(p: Pattern, s: String): List<String> {
        val out = ArrayList<String>()
        val m = p.matcher(s)
        var last = 0
        while (m.find()) {
            out += s.substring(last, m.start())
            last = m.end()
        }
        out += s.substring(last)
        return out
    }

    /** _SENT_END.search(line) - Python `$` pasuje tez przed koncowym \n. */
    private fun endsSentence(line: String): Boolean {
        val t = if (line.endsWith("\n")) line.dropLast(1) else line
        return SENT_END.matcher(t).find()
    }

    fun cleanEssay(text: String): String {
        val sb = StringBuilder(text.length)
        for (c in text) { val r = TYPO[c]; if (r != null) sb.append(r) else sb.append(c) }
        var t = BOLD.matcher(sb).replaceAll("")
        t = HEADING.matcher(t).replaceAll("")
        val m = REFS.matcher(t)
        if (m.find() && m.start() > t.length * 0.3) t = t.substring(0, m.start())
        val paras = ArrayList<String>()
        for (raw in t.split(LINE_BREAK).let { if (t.isNotEmpty() && LINE_BREAK.matches(t.takeLast(1))) it.dropLast(1) else it }) {
            val line = strip(SPACES.matcher(raw).replaceAll(" "))
            if (line.isEmpty()) continue
            if (wordCount(line) <= 12 && !endsSentence(line)) continue
            paras += line
        }
        if (paras.isNotEmpty() && !endsSentence(paras.last())) {
            val sents = pySplit(SENT_SPLIT, paras.last()).dropLast(1)
            paras[paras.size - 1] = sents.joinToString(" ")
            if (paras.last().isEmpty()) paras.removeAt(paras.size - 1)
        }
        return paras.joinToString("\n\n")
    }

    fun splitUnits(text: String): List<List<String>> =
        text.split("\n\n").filter { strip(it).isNotEmpty() }
            .map { p -> pySplit(SENT_SPLIT, p).filter { strip(it).isNotEmpty() } }

    fun joinUnits(units: List<List<String>>): String = units.filter { it.isNotEmpty() }.joinToString(" ") { it.joinToString(" ") }

    fun flatten(text: String): String = strip(FLAT.matcher(text).replaceAll(" "))

    private fun assemble(pairs: List<Pair<Int, String>>): String {
        val units = ArrayList<MutableList<String>>()
        var last: Int? = null
        for ((pi, s) in pairs) {
            if (pi != last) { units += ArrayList<String>(); last = pi }
            units.last() += s
        }
        return joinUnits(units)
    }

    fun dropLastSentence(text: String): String {
        val units = splitUnits(text).map { it.toMutableList() }.toMutableList()
        if (units.isEmpty()) return text
        units[units.size - 1] = units.last().dropLast(1).toMutableList()
        return joinUnits(units.filter { it.isNotEmpty() })
    }

    fun essayWindows(text: String, maxWords: Int = FULL_MAX_WORDS): List<String> {
        val flat = splitUnits(text).flatMapIndexed { pi, para -> para.map { pi to it } }
        if (flat.sumOf { wordCount(it.second) } <= maxWords) return listOf(flatten(text))
        val wins = ArrayList<String>()
        var cur = ArrayList<Pair<Int, String>>()
        var n = 0
        for ((pi, s) in flat) {
            val k = wordCount(s)
            if (cur.isNotEmpty() && n + k > maxWords) { wins += assemble(cur); cur = ArrayList(); n = 0 }
            cur += pi to s
            n += k
        }
        if (cur.isNotEmpty()) wins += assemble(cur)
        return wins
    }

    /** Jak aplikacja webowa (helpers.score_windows): clean_essay(text) or text.strip(), potem okna. */
    fun windowsForApp(text: String): List<String> {
        val clean = cleanEssay(text).ifEmpty { strip(text) }
        return essayWindows(clean)
    }
}
