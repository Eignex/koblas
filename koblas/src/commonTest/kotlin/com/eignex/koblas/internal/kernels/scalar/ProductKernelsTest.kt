package com.eignex.koblas.internal.kernels.scalar

import com.eignex.koblas.dense.*
import com.eignex.koblas.koblas
import kotlin.test.Test

class ProductKernelsTest {
    @Test
    fun `each product block agrees with the scalar oracle`() = withProductKernels {
        assertProductBlockAgreesWithReference(it)
    }

    @Test
    fun `an empty product block reads nothing`() = withProductKernels {
        assertEmptyProductBlockReadsNothing(it)
    }

    @Test
    fun `a zero beta overwrites a poisoned product block`() = withProductKernels {
        assertZeroBetaOverwritesPoison(it)
    }

    @Test
    fun `each product block accumulates transient depth blocks`() = withProductKernels {
        assertDepthBlocksAccumulate(it)
    }
}
