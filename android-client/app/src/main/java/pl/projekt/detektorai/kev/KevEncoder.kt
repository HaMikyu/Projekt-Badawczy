package pl.projekt.detektorai.kev

import org.json.JSONObject

/** Stale z kev_meta.json (eksport: python -m detektor.train.s1.export_mobile meta). */
class KevMeta(json: String) {
    private val o = JSONObject(json)
    val model: String = o.getString("model")
    val seq = o.getInt("seq")
    val maxState = o.getInt("max_state")
    val prefix = o.getJSONArray("prefix").let { a -> IntArray(a.length()) { a.getInt(it) } }
    val suffix = o.getJSONArray("suffix").let { a -> IntArray(a.length()) { a.getInt(it) } }
    val readoutRel = o.getJSONArray("readout_rel").let { a -> IntArray(a.length()) { a.getInt(it) } }
    val stateTemplate: String = o.getString("state_template")
    val aiThreshold = o.getDouble("ai_threshold")
    val humanThreshold = o.getDouble("human_threshold")
    val minWords = o.getInt("min_words")
    val addedTokens: List<Pair<String, Int>> = o.getJSONArray("added_tokens").let { a ->
        (0 until a.length()).map { a.getJSONObject(it).let { t -> t.getString("content") to t.getInt("id") } }
    }
}

/** Jedna sekwencja dla modelu: ids dopelnione do meta.seq (ostatnim id - model przyczynowy) + 3 pozycje odczytu. */
class KevInput(val ids: LongArray, val readout: LongArray, val length: Int, val text: String)

/**
 * build_record + encode + rows_of z Pythona: [prefiks] + user_tokens("genre: student_essay\ntext: " + okno) +
 * [stala galaz pytania]. Za dlugi stan -> zdejmujemy cale zdania z konca (jak build_record).
 */
class KevEncoder(private val tok: ByteBpeTokenizer, private val meta: KevMeta) {
    /** Trening: stan + 1 <= max_state. Model ONNX ma stala dlugosc seq, wiec stan musi sie zmiescic tez w niej. */
    private val stateLimit = minOf(meta.maxState - 1, meta.seq - meta.prefix.size - meta.suffix.size)

    fun stateTokens(window: String): Pair<IntArray, String> {
        var text = window
        while (true) {
            val st = tok.userTokens(meta.stateTemplate.replace("{TEXT}", text))
            if (st.size <= stateLimit) return st to text
            val shorter = EssayText.dropLastSentence(text)
            if (shorter.isEmpty() || shorter == text) return st.copyOf(stateLimit) to text
            text = shorter
        }
    }

    fun encode(window: String): KevInput {
        val (st, text) = stateTokens(window)
        val n = meta.prefix.size + st.size + meta.suffix.size
        val ids = LongArray(meta.seq)
        var i = 0
        for (v in meta.prefix) ids[i++] = v.toLong()
        for (v in st) ids[i++] = v.toLong()
        for (v in meta.suffix) ids[i++] = v.toLong()
        while (i < meta.seq) { ids[i] = ids[n - 1]; i++ }
        val base = meta.prefix.size + st.size
        return KevInput(ids, LongArray(meta.readoutRel.size) { (base + meta.readoutRel[it]).toLong() }, n, text)
    }
}
