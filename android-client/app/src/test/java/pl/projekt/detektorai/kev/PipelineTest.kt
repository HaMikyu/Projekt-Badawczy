package pl.projekt.detektorai.kev

import org.json.JSONArray
import org.junit.Assert.assertEquals
import org.junit.Assume.assumeTrue
import org.junit.BeforeClass
import org.junit.Test
import java.io.File

/**
 * Kotlin == Python na wektorach z `python -m detektor.train.s1.export_mobile meta`
 * (detektor/train/runs/export_mobile/golden_*.json): tokenizer i caly potok tekst -> okna -> ids/readout.
 */
class PipelineTest {
    companion object {
        private val ASSETS = File("src/main/assets")
        private val GOLDEN = File("../../detektor/train/runs/export_mobile")
        lateinit var tok: ByteBpeTokenizer
        lateinit var meta: KevMeta

        @BeforeClass
        @JvmStatic
        fun load() {
            meta = KevMeta(File(ASSETS, "kev_meta.json").readText())
            val t = System.currentTimeMillis()
            tok = ByteBpeTokenizer(File(ASSETS, "vocab.txt").bufferedReader(), File(ASSETS, "merges.txt").bufferedReader(),
                meta.addedTokens)
            println("tokenizer: ${System.currentTimeMillis() - t} ms")
        }

        private fun ints(a: JSONArray) = IntArray(a.length()) { a.getInt(it) }
    }

    @Test
    fun tokenizer() {
        val f = File(GOLDEN, "golden_tok.json")
        assumeTrue(f.exists())
        val cases = JSONArray(f.readText())
        for (i in 0 until cases.length()) {
            val c = cases.getJSONObject(i)
            assertEquals("tekst: ${c.getString("text")}", ints(c.getJSONArray("ids")).toList(),
                tok.userTokens(c.getString("text")).toList())
        }
    }

    @Test
    fun windowGolden() {
        val f = File(GOLDEN, "golden.json")
        assumeTrue(f.exists())
        val enc = KevEncoder(tok, meta)
        val cases = JSONArray(f.readText())
        for (i in 0 until cases.length()) {
            val c = cases.getJSONObject(i)
            val x = enc.encode(c.getString("text"))
            assertEquals(ints(c.getJSONArray("ids")).toList(), x.ids.take(x.length).map { it.toInt() })
            assertEquals(ints(c.getJSONArray("readout")).toList(), x.readout.map { it.toInt() })
        }
    }

    @Test
    fun fullPipeline() {
        val f = File(GOLDEN, "golden_pipe.json")
        assumeTrue(f.exists())
        val enc = KevEncoder(tok, meta)
        val cases = JSONArray(f.readText())
        for (i in 0 until cases.length()) {
            val c = cases.getJSONObject(i)
            val raw = c.getString("raw")
            val clean = EssayText.cleanEssay(raw)
            assertEquals("clean #$i", c.getString("clean"), clean)
            val wins = if (clean.isEmpty()) emptyList() else EssayText.essayWindows(clean)
            val gw = c.getJSONArray("windows")
            assertEquals("okna #$i", (0 until gw.length()).map { gw.getString(it) }, wins)
            val recs = c.getJSONArray("records")
            for (j in wins.indices) {
                val x = enc.encode(wins[j])
                val r = recs.getJSONObject(j)
                assertEquals("ids #$i/$j", ints(r.getJSONArray("ids")).toList(), x.ids.take(x.length).map { it.toInt() })
                assertEquals("readout #$i/$j", ints(r.getJSONArray("readout")).toList(), x.readout.map { it.toInt() })
            }
        }
    }
}
