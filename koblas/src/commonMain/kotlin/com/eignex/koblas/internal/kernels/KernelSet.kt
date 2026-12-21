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
)

internal val ScalarKernelSet: KernelSet = KernelSet()
