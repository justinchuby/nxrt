package ai.nxrt.consumer

import ai.nxrt.Session
import ai.nxrt.Tensor
import android.content.Context
import java.io.File

fun checkVariant(context: Context) = checkHub(context)

fun checkInstalled(file: File): String {
    Session.open(file.absolutePath).use { session ->
        val input = Tensor.floats(longArrayOf(1), floatArrayOf(0f))
        val output = session.run(mapOf("X" to input), listOf("Y")).getValue("Y")
        check(output.toFloatArray().contentEquals(floatArrayOf(2f)))
    }
    return "external"
}
