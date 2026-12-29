package ai.nxrt

/** Listing-only estimate for a fresh single-file download plus its verified copy.
 * Excludes external assets, existing partials, cache hits and execution memory. */
class HubStorageCandidate private constructor(
    val file: HubFile, val status: Status, val restriction: Restriction?,
    val peakPayloadBytes: Long?, val diskShortfall: Long?, val quotaShortfall: Long?, val modelShortfall: Long
) {
    enum class Status { EstimatedFit, Unknown, OverBudget, Unavailable }
    enum class Restriction { Empty, MissingDigest, FormatLimit }

    companion object {
        /** Pass files from one snapshot. A null library means unknown quota.
         * A measured library with no limit means unlimited. Ties retain listing order. */
        fun rank(files: List<HubFile>, modelLimit: Long, availableBytes: Long?, library: ModelStore.Budget?,
                 formatLimit: (HubFile) -> Long = { Long.MAX_VALUE }): List<HubStorageCandidate> {
            require(modelLimit >= 0 && (availableBytes ?: 0) >= 0 &&
                (library?.limit ?: 0) >= 0 && (library?.charged ?: 0) >= 0) {
                "Use nonnegative byte budgets or null for unknown storage."
            }
            return files.map { file ->
                val size = file.bytes
                require(size >= 0) { "Invalid negative file size. Refresh the repository listing." }
                val restriction = when {
                    size == 0L -> Restriction.Empty
                    file.sha256 == null -> Restriction.MissingDigest
                    size > formatLimit(file) -> Restriction.FormatLimit
                    else -> null
                }
                val peak = if (size <= Long.MAX_VALUE / 2) size * 2 else null
                val disk = if (peak != null && availableBytes != null) maxOf(0L, peak - availableBytes) else null
                val quota = library?.let { budget ->
                    budget.limit?.let { maxOf(0L, size - maxOf(0L, it - budget.charged)) } ?: 0L
                }
                val model = maxOf(0L, size - modelLimit)
                val status = when {
                    restriction != null -> Status.Unavailable
                    model > 0 || (disk ?: 0) > 0 || (quota ?: 0) > 0 -> Status.OverBudget
                    disk == null || quota == null -> Status.Unknown
                    else -> Status.EstimatedFit
                }
                HubStorageCandidate(file, status, restriction, peak, disk, quota, model)
            }.sortedWith(compareBy({ it.status }, { it.file.bytes }))
        }
    }
}
