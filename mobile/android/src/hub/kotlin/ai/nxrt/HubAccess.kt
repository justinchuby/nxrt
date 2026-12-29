package ai.nxrt

import java.util.concurrent.CancellationException
import javax.net.ssl.HttpsURLConnection

/** A single in-memory login. Revoke on sign-out and create a new instance to sign in again. */
class HubAccess(token: String) {
    private var credential: String? = token
    private val active = mutableSetOf<HttpsURLConnection>()

    init {
        require(token.length in 1..4096 && token.all { it.code in 33..126 }) {
            "Invalid Hub token. Supply a nonempty token without whitespace or control characters."
        }
    }

    /** Call off the UI thread. Does not delete local files or revoke the server-side grant. */
    fun revoke() {
        val requests = synchronized(this) {
            credential = null
            active.toList().also { active.clear() }
        }
        requests.forEach { it.disconnect() }
    }

    @Synchronized internal fun checkActive() {
        if (credential == null) throw CancellationException("Hub access revoked. Sign in again to resume.")
    }

    @Synchronized internal fun register(request: HttpsURLConnection, onHub: Boolean) {
        checkActive()
        if (onHub) request.setRequestProperty("Authorization", "Bearer $credential")
        active.add(request)
    }

    @Synchronized internal fun remove(request: HttpsURLConnection) {
        active.remove(request)
    }
}
