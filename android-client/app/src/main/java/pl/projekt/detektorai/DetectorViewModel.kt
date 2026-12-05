package pl.projekt.detektorai

import android.app.Application
import android.content.Context
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import pl.projekt.detektorai.kev.Analysis
import pl.projekt.detektorai.kev.KevDetector
import pl.projekt.detektorai.kev.TextStats
import pl.projekt.detektorai.kev.Verdict
import pl.projekt.detektorai.kev.WindowScore

sealed interface ModelState {
    data class Loading(val step: String, val progress: Float) : ModelState
    data object Ready : ModelState
    data class Failed(val message: String) : ModelState
}

sealed interface Screen {
    data object Editor : Screen
    data class Running(val done: Int, val total: Int, val startedAt: Long) : Screen
    data class Result(val analysis: Analysis, val fromHistory: Boolean = false) : Screen
    data object History : Screen
    data object About : Screen
}

class DetectorViewModel(app: Application) : AndroidViewModel(app) {
    private val _model = MutableStateFlow<ModelState>(ModelState.Loading("Uruchamiam", 0f))
    val model: StateFlow<ModelState> = _model
    private val _screen = MutableStateFlow<Screen>(Screen.Editor)
    val screen: StateFlow<Screen> = _screen
    val text = MutableStateFlow("")
    private val _history = MutableStateFlow<List<Analysis>>(emptyList())
    val history: StateFlow<List<Analysis>> = _history

    private var detector: KevDetector? = null
    private var pendingAuto = false
    private val prefs = app.getSharedPreferences("detektor", Context.MODE_PRIVATE)

    init {
        _history.value = loadHistory()
        viewModelScope.launch(Dispatchers.Default) {
            try {
                val d = KevDetector.load(app) { s, p -> _model.value = ModelState.Loading(s, p) }
                // rozgrzewka: pierwsze wywolanie przygotowuje jadra ORT
                d.score("Warm up sentence for the detector.")
                detector = d
                _model.value = ModelState.Ready
                if (pendingAuto) withContext(Dispatchers.Main) { analyze() }
            } catch (t: Throwable) {
                _model.value = ModelState.Failed("${t.javaClass.simpleName}: ${t.message}")
            }
        }
    }

    fun setText(t: String) { text.value = t }

    /** Tekst z "Udostepnij" -> pole i analiza od razu (albo po zaladowaniu modelu). */
    fun shared(t: String) {
        text.value = t
        _screen.value = Screen.Editor
        if (detector != null) analyze() else pendingAuto = true
    }

    fun analyze() {
        val d = detector ?: run { pendingAuto = true; return }
        val t = text.value
        if (t.isBlank()) return
        pendingAuto = false
        val started = System.currentTimeMillis()
        _screen.value = Screen.Running(0, KevDetector.windowCount(t), started)
        viewModelScope.launch(Dispatchers.Default) {
            val a = d.analyze(t) { done, total -> _screen.value = Screen.Running(done, total, started) }
            _history.value = (listOf(a) + _history.value).take(30)
            saveHistory()
            _screen.value = Screen.Result(a)
        }
    }

    fun go(s: Screen) { _screen.value = s }

    fun newAnalysis() {
        text.value = ""
        _screen.value = Screen.Editor
    }

    fun clearHistory() {
        _history.value = emptyList()
        saveHistory()
    }

    // ------------------------------------------------------------------ historia (SharedPreferences, JSON)

    private fun saveHistory() {
        val arr = JSONArray()
        for (a in _history.value) arr.put(JSONObject().apply {
            put("p", a.pAi); put("v", a.verdict.name); put("ms", a.millis); put("ts", a.timestamp); put("pv", a.preview)
            put("st", JSONArray(listOf(a.stats.words, a.stats.uniqueWords, a.stats.sentences, a.stats.paragraphs,
                a.stats.characters)))
            put("w", JSONArray(a.windows.map { JSONObject().put("n", it.words).put("p", it.pAi).put("t", it.text) }))
            put("warn", JSONArray(a.warnings))
        })
        prefs.edit().putString("history", arr.toString()).apply()
    }

    private fun loadHistory(): List<Analysis> = try {
        val arr = JSONArray(prefs.getString("history", "[]"))
        (0 until arr.length()).map { i ->
            val o = arr.getJSONObject(i)
            val st = o.getJSONArray("st")
            val w = o.getJSONArray("w")
            val warn = o.getJSONArray("warn")
            Analysis(
                pAi = o.getDouble("p"), verdict = Verdict.valueOf(o.getString("v")),
                windows = (0 until w.length()).map { j ->
                    w.getJSONObject(j).let { WindowScore(j, it.getInt("n"), it.getDouble("p"), it.getString("t")) }
                },
                stats = TextStats(st.getInt(0), st.getInt(1), st.getInt(2), st.getInt(3), st.getInt(4)),
                warnings = (0 until warn.length()).map { warn.getString(it) },
                millis = o.getLong("ms"), timestamp = o.getLong("ts"), preview = o.getString("pv"),
            )
        }
    } catch (e: Exception) {
        emptyList()
    }

    override fun onCleared() {
        detector?.close()
    }
}
