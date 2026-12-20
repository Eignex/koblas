package com.eignex.koblas.internal.kernels

import com.eignex.koblas.internal.kernels.scalar.ScalarKernels

/** Fixed arithmetic roles for shared schedules, with scalar coverage for every omitted role. */
internal open class KernelSet(
    val vectors: VectorKernels = ScalarKernels,
    open val panels: PanelKernels = ScalarKernels,
    open val products: PackedProductKernels = ScalarKernels,
    open val triangular: TriangularKernels = ScalarKernels,
)

internal val ScalarKernelSet: KernelSet = KernelSet()
