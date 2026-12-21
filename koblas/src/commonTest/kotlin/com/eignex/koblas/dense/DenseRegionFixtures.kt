package com.eignex.koblas.dense

import com.eignex.koblas.*

// Nested views expose incorrect offsets and padding reads. Diagonal dominance keeps solves well conditioned.
internal fun paddedRegion(rows: Int, cols: Int, seed: Int = 1): DenseMatrix {
    val parent = DenseMatrix.wrap(rows + 4, cols + 3, DoubleArray((rows + 4) * (cols + 3)) { -999.0 })
    val view = parent.view(1, 1, rows + 2, cols + 1).view(1, 1, rows, cols)
    for (j in 0 until cols) {
        for (i in 0 until rows) {
            view[i, j] = if (i == j) rows + seed.toDouble() else ((i * 3 + j * 7 + seed) % 11 - 5) / 32.0
        }
    }
    return view
}

// Admit installed vendors at every size to exercise region handling below normal cutoffs.
internal fun withRegionEngines(body: (KoblasEngine) -> Unit) {
    withEngines(body)
    installedHost?.let(body)
}

private val installedHost: KoblasEngine? by lazy {
    Vendor.entries.firstNotNullOfOrNull { KoblasEngine.exactVendor(it) }?.let {
        engineWithHost(engineWithKernels(), requireNotNull(it.host))
    }
}
