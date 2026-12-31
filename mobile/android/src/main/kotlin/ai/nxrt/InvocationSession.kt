package ai.nxrt

import java.io.Closeable

// Synchronous like Session. Snapshot caller collections before borrowing pointers.
// Close is confined to the same thread, so it cannot race a native borrow.
private class Handle(private var raw: Long, private val release: (Long) -> Unit) : Closeable {
    private val thread = Thread.currentThread()

    private fun checkThread() = check(thread === Thread.currentThread()) {
        "Use and close this handle on its original worker thread"
    }

    fun get(): Long {
        checkThread()
        check(raw != 0L) { "Handle is closed" }
        return raw
    }

    override fun close() {
        checkThread()
        if (raw != 0L) {
            release(raw)
            raw = 0
        }
    }
}

/** Share the same authority only between compatible, authorized graph sessions. */
class StateOwner private constructor(type: String, capacity: Int) : Closeable {
    private val handle = Handle(stateNative.owner(type.encodeToByteArray(), capacity), stateNative::releaseOwner)

    companion object {
        fun kvCache(capacity: Int): StateOwner {
            require(capacity > 0) { "Provide a positive KV row capacity" }
            return StateOwner("KVCache", capacity)
        }

        fun tensorBundle() = StateOwner("TensorBundle", 1)
    }

    @JvmSynthetic internal fun borrow() = handle.get()
    override fun close() = handle.close()
}

/** One immutable version. Keep it open to retry or to branch from the same prefix. */
class StateValue private constructor(raw: Long) : Closeable {
    private val handle = Handle(raw, stateNative::releaseState)

    companion object {
        @JvmSynthetic internal fun adopt(raw: Long): StateValue {
            try {
                return StateValue(raw)
            } catch (failure: Throwable) {
                stateNative.releaseState(raw)
                throw failure
            }
        }
    }

    @JvmSynthetic internal fun borrow() = handle.get()
    override fun close() = handle.close()
}

/** Closing releases untaken successors. Copied tensors and taken pins outlive this group. */
class InvocationResult private constructor(raw: Long, val tensors: Map<String, Tensor>) : Closeable {
    private val handle = Handle(raw, stateNative::releaseResults)

    companion object {
        @JvmSynthetic internal fun adopt(raw: Long, names: List<String>): InvocationResult {
            try {
                val keys = Array(names.size) { names[it].utf8("Tensor output") }
                val values = stateNative.tensors(raw, keys)
                return InvocationResult(raw, names.zip(values).toMap())
            } catch (failure: Throwable) {
                stateNative.releaseResults(raw)
                throw failure
            }
        }
    }

    /** Transfer one successor to the caller. Release it with use or close. */
    fun takeState(name: String) = StateValue.adopt(stateNative.take(handle.get(), name.utf8("State output")))
    override fun close() = handle.close()
}

private class Feeds(values: Map<String, Tensor>) {
    private val entries = values.toList()
    val names = Array(entries.size) { entries[it].first.utf8("Tensor input") }
    val tensors = Array(entries.size) { entries[it].second }
}

/** CPU invocation of a native opaque graph. Open, run and release on one worker thread. */
class InvocationSession private constructor(path: String, owners: Map<String, StateOwner>, limit: Long,
                                            admission: ConcurrencyLimiter?) : Closeable {
    private val handle: Handle
    init {
        val bindings = owners.toList()
        val keys = Array(bindings.size) { bindings[it].first.utf8("State input") }
        val pins = LongArray(bindings.size) { bindings[it].second.borrow() }
        handle = Handle(admission.withGrant { host ->
            stateNative.open(path.utf8("Model path"), limit, keys, pins, host)
        }, stateNative::close)
    }

    companion object {
        fun open(path: String, owners: Map<String, StateOwner>, maxLoadBytes: Long? = null,
                 admission: ConcurrencyLimiter? = null): InvocationSession {
            require(maxLoadBytes == null || maxLoadBytes > 0) { "Use a positive optional byte limit" }
            return InvocationSession(path, owners, maxLoadBytes ?: 0, admission)
        }
    }

    fun empty(name: String) = StateValue.adopt(stateNative.initial(handle.get(), name.utf8("State input"), null, null))

    fun initial(name: String, fields: Map<String, Tensor>): StateValue {
        val feeds = Feeds(fields)
        return StateValue.adopt(stateNative.initial(handle.get(), name.utf8("State input"), feeds.names, feeds.tensors))
    }

    /** No implicit feedback. Choose successors with InvocationResult.takeState. */
    fun invoke(inputs: Map<String, Tensor>, states: Map<String, StateValue>, outputs: List<String>): InvocationResult {
        val feeds = Feeds(inputs)
        val names = outputs.toList()
        val bindings = states.toList()
        val keys = Array(bindings.size) { bindings[it].first.utf8("State input") }
        val pins = LongArray(bindings.size) { bindings[it].second.borrow() }
        val raw = stateNative.invoke(handle.get(), feeds.names, feeds.tensors, keys, pins)
        return InvocationResult.adopt(raw, names)
    }

    override fun close() = handle.close()
}

private val stateNative get() = nativeBinding(StateNative)

private object StateNative {

    external fun owner(type: ByteArray, capacity: Int): Long
    external fun open(path: ByteArray, limit: Long, names: Array<ByteArray>, owners: LongArray, host: Long): Long
    external fun initial(session: Long, name: ByteArray, names: Array<ByteArray>?, fields: Array<Tensor>?): Long
    external fun invoke(session: Long, names: Array<ByteArray>, inputs: Array<Tensor>,
                        stateNames: Array<ByteArray>, states: LongArray): Long
    external fun tensors(results: Long, names: Array<ByteArray>): Array<Tensor>
    external fun take(results: Long, name: ByteArray): Long
    external fun releaseOwner(owner: Long)
    external fun releaseState(value: Long)
    external fun releaseResults(results: Long)
    external fun close(session: Long)
}
