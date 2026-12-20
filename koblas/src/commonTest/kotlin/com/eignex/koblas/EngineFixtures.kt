package com.eignex.koblas

import com.eignex.koblas.internal.host.HostBlas
import com.eignex.koblas.internal.kernels.*

internal fun engineWithKernels(
    vectors: VectorKernels = ScalarKernelSet.vectors,
    panels: PanelKernels = ScalarKernelSet.panels,
    products: PackedProductKernels = ScalarKernelSet.products,
    triangles: TriangularKernels = ScalarKernelSet.triangular,
): KoblasEngine = KoblasEngine("test", KernelSet(vectors, panels, products, triangles))

internal fun engineWithHost(portable: KoblasEngine, host: HostBlas, eligible: Boolean = true): KoblasEngine =
    KoblasEngine("host-test", portable.roles ?: ScalarKernelSet, host.takeIf { eligible })

internal fun exactHostEngine(host: HostBlas): KoblasEngine =
    KoblasEngine(host.name, roles = null, host = host, id = host.id)
