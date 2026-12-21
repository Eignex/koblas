package com.eignex.koblas.dense

import com.eignex.koblas.*
import com.eignex.koblas.internal.engine.*
import com.eignex.koblas.internal.kernels.*

internal fun withPanelKernels(body: (PanelKernels) -> Unit) {
    listOfNotNull(KoblasEngine.scalar, koblas, KoblasEngine.simd)
        .map { it.panelProvider }.distinct().forEach(body)
}

internal fun withProductKernels(body: (PackedProductKernels) -> Unit) = productKernels().forEach(body)

internal fun productKernels(): List<PackedProductKernels> =
    listOfNotNull(KoblasEngine.scalar, koblas, KoblasEngine.simd).map { it.productProvider }.distinct()
