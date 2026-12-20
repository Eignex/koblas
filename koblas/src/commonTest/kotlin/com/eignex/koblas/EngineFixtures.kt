package com.eignex.koblas

import com.eignex.koblas.internal.host.HostBlas
import com.eignex.koblas.internal.kernels.*
import com.eignex.koblas.internal.kernels.scalar.ScalarKernels

internal fun engineWithKernels(
    vectors: VectorKernels = ScalarKernels,
    panels: PanelKernels = ScalarKernels,
    products: PackedProductKernels = ScalarKernels,
    triangles: TriangularKernels = ScalarKernels,
): KoblasEngine = KoblasEngine("test", KernelSet(vectors, panels, products, triangles))

internal fun engineWithHost(portable: KoblasEngine, host: HostBlas, eligible: Boolean = true): KoblasEngine =
    KoblasEngine("host-test", portable.roles ?: ScalarKernelSet, host.takeIf { eligible })

internal fun exactHostEngine(host: HostBlas): KoblasEngine =
    KoblasEngine(host.name, roles = null, host = host, id = host.id)
