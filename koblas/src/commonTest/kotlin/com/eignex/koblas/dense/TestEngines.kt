package com.eignex.koblas.dense

import com.eignex.koblas.*
import com.eignex.koblas.KoblasEngine
import com.eignex.koblas.internal.engine.*
import com.eignex.koblas.internal.kernels.*
import com.eignex.koblas.internal.scheduling.TRIANGULAR_DIAGONAL_BLOCK

internal fun withEngines(body: (KoblasEngine) -> Unit) {
    body(KoblasEngine.scalar)
    KoblasEngine.simd?.let(body)
}

internal fun withBackends(body: (PanelKernels, PackedProductKernels, TriangularKernels) -> Unit) {
    body(ScalarKernelSet.panels, ScalarKernelSet.products, ScalarKernelSet.triangular)
    KoblasEngine.simd?.let { body(it.panelProvider, it.productProvider, it.triangularProvider) }
}

internal val VECTOR_SIDES: Int = KoblasEngine.simd
    ?.triangularProvider?.rightHandSideGroup(TRIANGULAR_DIAGONAL_BLOCK, UNGROUPED_SIDES)
    ?: 4

// Request enough sides to avoid capping the backend's preferred group size.
private const val UNGROUPED_SIDES = 1024
