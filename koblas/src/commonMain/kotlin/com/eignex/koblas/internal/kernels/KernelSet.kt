package com.eignex.koblas.internal.kernels

import com.eignex.koblas.internal.kernels.scalar.ScalarPanelKernels
import com.eignex.koblas.internal.kernels.scalar.ScalarProductKernels
import com.eignex.koblas.internal.kernels.scalar.ScalarTriangularKernels
import com.eignex.koblas.internal.kernels.scalar.ScalarVectorKernels

internal class KernelSet(
    val vectors: VectorKernels = ScalarVectorKernels,
    val panels: PanelKernels = ScalarPanelKernels,
    val products: PackedProductKernels = ScalarProductKernels,
    val triangular: TriangularKernels = ScalarTriangularKernels,
) {
    // A schedule can combine panels, packed tiles and diagonal substitutions, each with scalar tails.
    val matrixProvider: String
        get() = if (panels.id == products.id && panels.id == triangular.id) panels.id else "mixed"
}

internal val ScalarKernelSet: KernelSet = KernelSet()
