package ai.nxrt.playground

import ai.nxrt.ConcurrencyLimiter
import android.content.BroadcastReceiver
import android.content.ComponentCallbacks2
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.PowerManager
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.core.content.ContextCompat

internal val LocalAdmission = staticCompositionLocalOf<ConcurrencyLimiter> {
    error("Provide the activity's host grant before starting Playground.")
}

/** Activity-scoped. Retire a grant permanently on trim so an old worker
 * cannot acquire the replacement's permission after the user restarts.
 */
internal class PlaygroundHost(
    private val context: Context,
    paused: Boolean,
    private val onPause: () -> Unit
) {
    private val power = context.getSystemService(PowerManager::class.java)
    private val handler = Handler(Looper.getMainLooper())
    private var foreground = false
    private var stopThermal: (() -> Unit)? = null
    private val battery = object : BroadcastReceiver() {
        override fun onReceive(context: Context, intent: Intent) = refresh()
    }
    private val recover = Runnable {
        if (foreground && !constrained()) grant?.setLimit(2)
    }
    var grant: ConcurrencyLimiter? = if (paused) null else ConcurrencyLimiter(0)
        private set

    private fun constrained(): Boolean = power.isPowerSaveMode ||
        (Build.VERSION.SDK_INT >= 29 && power.currentThermalStatus >= PowerManager.THERMAL_STATUS_SEVERE)

    private fun refresh() {
        handler.removeCallbacks(recover)
        val host = grant ?: return
        if (!foreground) host.setLimit(0)
        else if (constrained()) host.setLimit(1)
        else if (host.snapshot().limit < 2) {
            host.setLimit(1)
            handler.postDelayed(recover, 10_000)
        }
    }

    fun start() {
        foreground = true
        ContextCompat.registerReceiver(context, battery, IntentFilter(PowerManager.ACTION_POWER_SAVE_MODE_CHANGED),
            ContextCompat.RECEIVER_NOT_EXPORTED)
        if (Build.VERSION.SDK_INT >= 29) {
            val listener = PowerManager.OnThermalStatusChangedListener { refresh() }
            power.addThermalStatusListener(listener)
            stopThermal = { power.removeThermalStatusListener(listener) }
        }
        refresh()
    }

    fun stop() {
        foreground = false
        refresh()
        stopThermal?.invoke()
        stopThermal = null
        context.unregisterReceiver(battery)
    }

    @Suppress("DEPRECATION")
    fun trim(level: Int) {
        // UI_HIDDEN is a lifecycle hint, not a memory warning.
        if (level == ComponentCallbacks2.TRIM_MEMORY_UI_HIDDEN ||
            level < ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW) return
        memoryWarning()
    }

    fun memoryWarning() {
        retire()
        onPause()
    }

    fun retire() {
        handler.removeCallbacks(recover)
        grant?.setLimit(0)
        grant?.close()
        grant = null
    }

    fun restart() {
        check(grant == null)
        grant = ConcurrencyLimiter(0)
        refresh()
    }
}
