package ai.nxrt

import java.io.Closeable

/** Optional host grant shared across explicitly bound sessions. Safe to update
 * from any thread. Closing drops this reference without revoking live sessions.
 */
class ConcurrencyLimiter(limit: Int) : Closeable {
    data class Snapshot(val limit: Int, val active: Int)

    private var handle = limiterNative.create(checkedLimit(limit))
    private var borrowers = 0
    private var closed = false

    private fun checkedLimit(value: Int) = value.also {
        require(it >= 0) { "Choose a nonnegative admission limit. Zero pauses new calls." }
    }

    private fun live(): Long {
        check(!closed) { "Host admission is closed. Create a new grant." }
        return handle
    }

    /** Zero suspends new loads, state initialization and runs. No implicit queue. */
    @Synchronized
    fun setLimit(limit: Int) = limiterNative.update(live(), checkedLimit(limit))

    /** Synchronous native calls only. Queued work and idle sessions are excluded. */
    @Synchronized
    fun snapshot(): Snapshot {
        val counts = limiterNative.snapshot(live())
        return Snapshot(counts[0], counts[1])
    }

    // Borrow through construction without holding a UI-visible lock during load.
    internal fun borrow(open: (Long) -> Long): Long {
        val ptr = synchronized(this) { live().also { borrowers++ } }
        try {
            return open(ptr)
        } finally {
            synchronized(this) {
                borrowers--
                if (closed && borrowers == 0) limiterNative.release(handle)
            }
        }
    }

    @Synchronized
    override fun close() {
        if (closed) return
        closed = true
        if (borrowers == 0) limiterNative.release(handle)
    }
}

internal fun ConcurrencyLimiter?.withGrant(open: (Long) -> Long) = this?.borrow(open) ?: open(0L)

private val limiterNative get() = nativeBinding(ConcurrencyLimiterNative)

private object ConcurrencyLimiterNative {
    external fun create(limit: Int): Long
    external fun update(handle: Long, limit: Int)
    external fun snapshot(handle: Long): IntArray
    external fun release(handle: Long)
}
