package pl.projekt.detektorai

import android.annotation.SuppressLint
import android.content.Context
import android.content.Intent
import android.graphics.Color
import android.graphics.Typeface
import android.net.Uri
import android.os.Bundle
import android.text.InputType
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.view.inputmethod.EditorInfo
import android.webkit.ValueCallback
import android.webkit.WebChromeClient
import android.webkit.WebResourceError
import android.webkit.WebResourceRequest
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.ScrollView
import android.widget.TextView
import androidx.activity.OnBackPressedCallback
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL
import kotlin.concurrent.thread

/**
 * Klient Detektora AI. Model (Kev-0.8B v5, ~0.8 mld parametrow, GPU) dziala na komputerze:
 * `python detektor/app/server.py --lan`. Aplikacja pokazuje ten sam interfejs (WebView) z adresu serwera w sieci Wi-Fi.
 */
class MainActivity : AppCompatActivity() {

    private lateinit var web: WebView
    private lateinit var setup: ScrollView
    private lateinit var addressInput: EditText
    private lateinit var status: TextView
    private lateinit var progress: ProgressBar
    private var fileCallback: ValueCallback<Array<Uri>>? = null
    private var pendingText: String? = null

    private val prefs by lazy { getSharedPreferences("detektor", Context.MODE_PRIVATE) }

    private val pickFile = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        fileCallback?.onReceiveValue(if (uri != null) arrayOf(uri) else null)
        fileCallback = null
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val root = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        setup = buildSetup()
        web = buildWebView()
        root.addView(setup, LinearLayout.LayoutParams(MATCH, MATCH))
        root.addView(web, LinearLayout.LayoutParams(MATCH, MATCH))
        setContentView(root)

        onBackPressedDispatcher.addCallback(this, object : OnBackPressedCallback(true) {
            override fun handleOnBackPressed() {
                if (web.visibility == View.VISIBLE) showSetup(null) else finish()
            }
        })

        pendingText = sharedText(intent)
        val saved = prefs.getString(KEY_URL, null)
        if (saved != null) connect(saved) else showSetup(null)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        sharedText(intent)?.let { text ->
            pendingText = text
            if (web.visibility == View.VISIBLE) injectPending()
        }
    }

    private fun sharedText(i: Intent?): String? =
        if (i?.action == Intent.ACTION_SEND) i.getStringExtra(Intent.EXTRA_TEXT) else null

    // ---------------------------------------------------------------- ekran adresu serwera

    private fun buildSetup(): ScrollView {
        val dp = resources.displayMetrics.density
        val col = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding((24 * dp).toInt(), (48 * dp).toInt(), (24 * dp).toInt(), (24 * dp).toInt())
        }
        col.addView(TextView(this).apply {
            text = "Detektor AI"
            textSize = 28f
            setTypeface(typeface, Typeface.BOLD)
            setTextColor(Color.parseColor("#1B4D3E"))
        })
        col.addView(TextView(this).apply {
            text = "Detektor esejów pisanych przez AI (Kev-0.8B v5). Model działa na Twoim komputerze z kartą " +
                "NVIDIA, a telefon łączy się z nim przez Wi-Fi.\n\n" +
                "1. Na komputerze uruchom:\n   python detektor/app/server.py --lan\n" +
                "2. Serwer wypisze adres, np. http://192.168.1.20:8000\n" +
                "3. Wpisz go poniżej (telefon w tej samej sieci Wi-Fi).\n\n" +
                "Wstecz wraca do tego ekranu. Tekst możesz też „Udostępnić” do Detektora z innej aplikacji."
            textSize = 15f
            setTextColor(Color.parseColor("#3A362F"))
            setPadding(0, (12 * dp).toInt(), 0, (20 * dp).toInt())
        })
        addressInput = EditText(this).apply {
            hint = "http://192.168.1.20:8000"
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_URI
            imeOptions = EditorInfo.IME_ACTION_GO
            setSingleLine()
            setOnEditorActionListener { _, _, _ -> connect(text.toString()); true }
        }
        col.addView(addressInput)
        col.addView(Button(this).apply {
            text = "Połącz"
            setOnClickListener { connect(addressInput.text.toString()) }
        }, LinearLayout.LayoutParams(MATCH, WRAP).apply { topMargin = (12 * dp).toInt() })
        progress = ProgressBar(this).apply { visibility = View.GONE }
        col.addView(progress, LinearLayout.LayoutParams(WRAP, WRAP).apply {
            gravity = Gravity.CENTER_HORIZONTAL; topMargin = (16 * dp).toInt()
        })
        status = TextView(this).apply {
            textSize = 14f
            setTextColor(Color.parseColor("#9A3B2E"))
            setPadding(0, (12 * dp).toInt(), 0, 0)
        }
        col.addView(status)
        return ScrollView(this).apply { addView(col) }
    }

    private fun showSetup(error: String?) {
        web.visibility = View.GONE
        setup.visibility = View.VISIBLE
        progress.visibility = View.GONE
        addressInput.setText(prefs.getString(KEY_URL, ""))
        status.text = error ?: ""
    }

    private fun normalize(raw: String): String? {
        var s = raw.trim().trimEnd('/')
        if (s.isEmpty()) return null
        if (!s.startsWith("http://") && !s.startsWith("https://")) s = "http://$s"
        val u = Uri.parse(s)
        if (u.host.isNullOrEmpty()) return null
        return if (u.port == -1) "$s:8000" else s
    }

    private fun connect(raw: String) {
        val url = normalize(raw) ?: run { showSetup("Wpisz adres serwera, np. http://192.168.1.20:8000"); return }
        setup.visibility = View.VISIBLE
        web.visibility = View.GONE
        progress.visibility = View.VISIBLE
        status.text = "Łączę z $url…"
        thread {
            val err = try {
                val c = URL("$url/api/health").openConnection() as HttpURLConnection
                c.connectTimeout = 4000
                c.readTimeout = 4000
                val body = c.inputStream.bufferedReader().use { it.readText() }
                if (JSONObject(body).optBoolean("ok")) null else "Pod tym adresem nie ma Detektora AI."
            } catch (e: Exception) {
                "Nie mogę połączyć z $url.\nSprawdź: serwer uruchomiony z --lan, ta sama sieć Wi-Fi, zapora Windows " +
                    "przepuszcza port 8000.\n(${e.javaClass.simpleName}: ${e.message})"
            }
            runOnUiThread {
                if (err != null) {
                    showSetup(err)
                } else {
                    prefs.edit().putString(KEY_URL, url).apply()
                    setup.visibility = View.GONE
                    web.visibility = View.VISIBLE
                    web.loadUrl(url)
                }
            }
        }
    }

    // ---------------------------------------------------------------- interfejs z serwera

    @SuppressLint("SetJavaScriptEnabled")
    private fun buildWebView(): WebView = WebView(this).apply {
        visibility = View.GONE
        settings.javaScriptEnabled = true
        settings.domStorageEnabled = true
        webViewClient = object : WebViewClient() {
            override fun onReceivedError(view: WebView, request: WebResourceRequest, error: WebResourceError) {
                if (request.isForMainFrame) showSetup("Połączenie przerwane: ${error.description}")
            }

            override fun onPageFinished(view: WebView, url: String) = injectPending()
        }
        webChromeClient = object : WebChromeClient() {
            override fun onShowFileChooser(
                view: WebView, callback: ValueCallback<Array<Uri>>, params: FileChooserParams
            ): Boolean {
                fileCallback?.onReceiveValue(null)
                fileCallback = callback
                pickFile.launch("text/*")
                return true
            }
        }
        layoutParams = ViewGroup.LayoutParams(MATCH, MATCH)
    }

    /** Tekst udostepniony z innej aplikacji -> pole tekstowe strony i od razu analiza. */
    private fun injectPending() {
        val text = pendingText ?: return
        pendingText = null
        val js = "(function(){var t=document.getElementById('textInput');if(!t)return;" +
            "t.value=${JSONObject.quote(text)};t.dispatchEvent(new Event('input'));" +
            "var b=document.getElementById('analyzeBtn');if(b)setTimeout(function(){b.click()},300);})()"
        web.evaluateJavascript(js, null)
    }

    companion object {
        private const val KEY_URL = "server_url"
        private const val MATCH = ViewGroup.LayoutParams.MATCH_PARENT
        private const val WRAP = ViewGroup.LayoutParams.WRAP_CONTENT
    }
}
