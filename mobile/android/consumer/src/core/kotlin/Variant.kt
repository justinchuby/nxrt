package ai.nxrt.consumer

import android.content.Context

fun checkVariant(context: Context) {
    check(context.packageName == BuildConfig.APPLICATION_ID)
}
