package com.eignex.koblas

import com.eignex.koblas.internal.host.HostBlas
import com.eignex.koblas.internal.kernels.*

internal val KoblasEngine.panelProvider: PanelKernels
    get() = roles?.panels ?: throw UnsupportedOperationException("Panels not supplied by $name")
internal val KoblasEngine.productProvider: PackedProductKernels
    get() = roles?.products ?: throw UnsupportedOperationException("Products not supplied by $name")
internal val KoblasEngine.triangularProvider: TriangularKernels
    get() = roles?.triangular ?: throw UnsupportedOperationException("Triangular not supplied by $name")

internal fun engineWithKernels(
    vectors: VectorKernels = ScalarKernelSet.vectors,
    panels: PanelKernels = ScalarKernelSet.panels,
    products: PackedProductKernels = ScalarKernelSet.products,
    triangles: TriangularKernels = ScalarKernelSet.triangular,
): KoblasEngine = KoblasEngine("test", KernelSet(vectors, panels, products, triangles))

internal fun engineWithHost(portable: KoblasEngine, host: HostBlas, eligible: Boolean = true): KoblasEngine =
    KoblasEngine("host-test", portable.roles ?: ScalarKernelSet, host.takeIf { eligible })

internal fun exactHostEngine(host: HostBlas): KoblasEngine =
    KoblasEngine(host.name, roles = null, host = host)
