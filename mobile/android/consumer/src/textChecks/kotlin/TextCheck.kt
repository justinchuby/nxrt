package ai.nxrt.consumer

import ai.nxrt.NxrtException
import ai.nxrt.Tokenizer
import android.content.Context

fun checkText(context: Context) {
    val json = """{"version":"1.0","model":{"type":"WordLevel","vocab":{"[UNK]":0,"hi\u0000🌍":1},"unk_token":"[UNK]"}}"""
    val tokenizer = Tokenizer(json.encodeToByteArray())
    tokenizer.use {
        check(it.encode("hi\u0000🌍").contentEquals(longArrayOf(1)))
        check(it.decode(longArrayOf(1)) == "hi\u0000🌍")
        check(it.decode(longArrayOf()).isEmpty())
        check(runCatching { it.decode(longArrayOf(-1)) }.exceptionOrNull() is NxrtException)
    }
    tokenizer.close()
    check(runCatching { tokenizer.encode("closed") }.exceptionOrNull() is IllegalStateException)
    check(context.packageName == BuildConfig.APPLICATION_ID)
}
