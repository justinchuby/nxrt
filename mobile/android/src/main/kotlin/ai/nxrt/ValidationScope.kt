package ai.nxrt

import java.nio.ByteBuffer
import java.security.MessageDigest

/** Local history for a host-defined output check. Use immutable identities, including
 * dependencies and concrete inputs. Skip caching if any applicable identity is unknown.
 * Records are private cache hints. Never trust imported records or skip admission. */
class ValidationScope private constructor(private val key: ByteArray, private val device: String) {
    enum class Outcome(internal val code: Byte) { Agreed(1), Differed(2) }

    companion object {
        fun create(report: PreparationReport, artifact: String, adapter: String, workflow: String,
                   workload: String, precision: String, runtimeBuild: String, hardware: String,
                   osBuild: String, driver: String, providerOptions: String, budget: String, check: String): ValidationScope? {
            val placement = report.placement
            if (placement.mixed || placement.fallbackReason != null || report.omittedRegions != 0L ||
                report.regions.isEmpty()) return null
            val requested = when (val policy = report.requestedPlacement) {
                PlacementPolicy.Automatic -> "automatic"
                is PlacementPolicy.Prefer -> "prefer/" + policy.device!!.wire
                is PlacementPolicy.Require -> "require/" + policy.device!!.wire
                PlacementPolicy.RequireDriftGles -> "require/ml_drift:opengl_es"
            }
            val fields = mutableListOf("nxrt.local-comparison.v1", artifact, adapter, workflow, workload, precision,
                report.runtimeVersion, runtimeBuild, hardware, osBuild, driver, providerOptions,
                budget, check, requested, placement.device, placement.deviceIndex.toString())
            for (region in report.regions) {
                fields.addAll(listOf(region.provider, region.device, region.deviceIndex.toString(),
                    (region.sourceNodes ?: -1L).toString()))
            }
            val digest = MessageDigest.getInstance("SHA-256")
            for (field in fields) {
                if (field.isEmpty() || field.length > 4096) return null
                val bytes = field.encodeToByteArray(throwOnInvalidSequence = true)
                if (bytes.size > 4096) return null
                digest.update(ByteBuffer.allocate(4).putInt(bytes.size).array())
                digest.update(bytes)
            }
            return ValidationScope(digest.digest(), placement.device)
        }
    }

    /** Call only for a completed validation using diagnostics from the same run. */
    fun record(outcome: Outcome, diagnostics: SessionDiagnostics): ByteArray? {
        if (diagnostics.successfulRuns <= 0 || diagnostics.device != device ||
            diagnostics.mixedPlacement || diagnostics.fallback) return null
        return encoded(outcome)
    }

    /** A missing, corrupt or mismatched record is a cache miss. */
    fun previous(record: ByteArray): Outcome? {
        if (record.size != 32) return null
        return Outcome.entries.firstOrNull { encoded(it).contentEquals(record) }
    }

    private fun encoded(outcome: Outcome) = MessageDigest.getInstance("SHA-256").digest(key + outcome.code)
}
