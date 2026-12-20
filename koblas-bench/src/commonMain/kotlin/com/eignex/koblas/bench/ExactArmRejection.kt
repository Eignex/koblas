package com.eignex.koblas.bench

import com.eignex.koblas.KoblasEngine
import com.eignex.koblas.internal.engine.EngineImplementation

/** Reject engines that do not supply the requested vendor entry point. */
internal fun exactArmRejection(
    backend: KoblasEngine,
    operation: EngineImplementation,
): String? {
    val host = backend.host ?: return "Backend has no vendor"
    if (operation !in host.implementations) return "Backend does not supply $operation"
    return null
}
