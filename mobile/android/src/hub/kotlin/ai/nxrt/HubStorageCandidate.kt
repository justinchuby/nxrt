package ai.nxrt

/** Metadata resolution only. Installation rechecks the current budget. */
val ModelFileFormat.resolutionLimit: Long
    get() = when (this) {
        ModelFileFormat.Onnx -> HubInstaller.graphCeiling
        ModelFileFormat.Package -> Long.MAX_VALUE / 2
    }

/** Resolve only a recognized model entrypoint. Use select for companion files. */
fun HubSnapshot.selectModel(filename: String): HubArtifact {
    val format = requireNotNull(ModelFileFormat.fromFilename(filename)) {
        "Select a .nxrtpackage or binary .onnx file."
    }
    return select(filename, format.resolutionLimit)
}

private fun checkBudgets(modelLimit: Long, availableBytes: Long?, library: ModelStore.Budget?) {
    require(modelLimit >= 0 && (availableBytes ?: 0) >= 0 &&
        (library?.limit ?: 0) >= 0 && (library?.charged ?: 0) >= 0) {
        "Use nonnegative byte budgets or null for unknown storage."
    }
}

/** Listing-only estimate for a fresh single-file download plus its verified copy.
 * Excludes external assets, existing partials, cache hits and execution memory. */
class HubStorageCandidate private constructor(
    val file: HubFile, val status: Status, val restriction: Restriction?,
    val peakPayloadBytes: Long?, val diskShortfall: Long?, val quotaShortfall: Long?, val modelShortfall: Long
) {
    enum class Status { EstimatedFit, Unknown, OverBudget, Unavailable }
    enum class Restriction { Empty, MissingDigest, FormatLimit }

    companion object {
        /** Rank recognized entrypoints without downloading or inspecting their contents. */
        fun rankModels(files: List<HubFile>, modelLimit: Long, availableBytes: Long?,
                       library: ModelStore.Budget?): List<HubStorageCandidate> =
            rank(files.filter { ModelFileFormat.fromFilename(it.name) != null }, modelLimit, availableBytes, library) {
                ModelFileFormat.fromFilename(it.name)?.resolutionLimit ?: 0L
            }

        /** Pass files from one snapshot. A null library means unknown quota.
         * A measured library with no limit means unlimited. Ties retain listing order. */
        fun rank(files: List<HubFile>, modelLimit: Long, availableBytes: Long?, library: ModelStore.Budget?,
                 formatLimit: (HubFile) -> Long = { Long.MAX_VALUE }): List<HubStorageCandidate> {
            checkBudgets(modelLimit, availableBytes, library)
            return files.map { file ->
                val size = file.bytes
                require(size >= 0) { "Invalid negative file size. Refresh the repository listing." }
                val restriction = when {
                    size == 0L -> Restriction.Empty
                    file.sha256 == null -> Restriction.MissingDigest
                    size > formatLimit(file) -> Restriction.FormatLimit
                    else -> null
                }
                val estimate = HubStorageEstimate(listOf(size), modelLimit, availableBytes, library)
                HubStorageCandidate(file, if (restriction == null) estimate.status else Status.Unavailable,
                    restriction, estimate.peakPayloadBytes, estimate.diskShortfall, estimate.quotaShortfall,
                    estimate.modelShortfall)
            }.sortedWith(compareBy({ it.status }, { it.file.bytes }))
        }
    }
}

/** Fresh sequential install. Account for retained files and one extra transfer.
 * Model and library limits cover the full selection even on resume. */
class HubStorageEstimate internal constructor(
    sizes: List<Long>, modelLimit: Long, availableBytes: Long?, library: ModelStore.Budget?
) {
    constructor(pin: HubArtifact, modelLimit: Long, availableBytes: Long?, library: ModelStore.Budget?) :
        this(listOf(pin.bytes), modelLimit, availableBytes, library)

    constructor(selection: HubSelection, modelLimit: Long, availableBytes: Long?, library: ModelStore.Budget?) :
        this(selection.files.map { it.bytes }, modelLimit, availableBytes, library)

    val bytes: Long
    val peakPayloadBytes: Long?
    val diskShortfall: Long?
    val quotaShortfall: Long?
    val modelShortfall: Long
    val status: HubStorageCandidate.Status

    init {
        checkBudgets(modelLimit, availableBytes, library)
        var retained = 0L
        var peak: Long? = 0
        for (size in sizes) {
            retained = Math.addExact(retained, size)
            peak = peak?.let { if (size <= Long.MAX_VALUE - retained) maxOf(it, retained + size) else null }
        }
        bytes = retained
        peakPayloadBytes = peak
        diskShortfall = if (peak != null && availableBytes != null) maxOf(0L, peak - availableBytes) else null
        quotaShortfall = library?.let { budget ->
            budget.limit?.let { maxOf(0L, bytes - maxOf(0L, it - budget.charged)) } ?: 0L
        }
        modelShortfall = maxOf(0L, bytes - modelLimit)
        status = when {
            modelShortfall > 0 || (diskShortfall ?: 0) > 0 || (quotaShortfall ?: 0) > 0 -> HubStorageCandidate.Status.OverBudget
            diskShortfall == null || quotaShortfall == null -> HubStorageCandidate.Status.Unknown
            else -> HubStorageCandidate.Status.EstimatedFit
        }
    }

    val explanation: String get() = buildList {
        add("$bytes bytes total")
        add(if (peakPayloadBytes == null) "Fresh install peak unknown" else "Fresh install peak · $peakPayloadBytes B")
        if (modelShortfall > 0) add("Over model limit by $modelShortfall B")
        if (quotaShortfall == null) add("Quota unknown")
        else if (quotaShortfall > 0) add("Needs $quotaShortfall B more quota")
        if (diskShortfall == null && peakPayloadBytes != null) add("Free space unknown")
        else if ((diskShortfall ?: 0) > 0) add("Free $diskShortfall B more for a fresh install")
        if (status == HubStorageCandidate.Status.EstimatedFit) add("Estimated storage fit")
    }.joinToString(" · ")
}
