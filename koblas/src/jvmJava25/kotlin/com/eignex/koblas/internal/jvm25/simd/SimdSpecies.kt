package com.eignex.koblas.internal.jvm25.simd

import jdk.incubator.vector.DoubleVector
import jdk.incubator.vector.VectorShape
import jdk.incubator.vector.VectorSpecies

// Check SIMD availability before reading this value, which initializes the Vector API. Mixing species at
// shared Vector API calls can trigger deoptimization and allocations across kernels.
internal val SIMD_SPECIES: VectorSpecies<Double> = DoubleVector.SPECIES_PREFERRED.let { preferred ->
    val bits = simdBitSizeFor(System.getProperty("os.arch").orEmpty(), preferred.vectorBitSize())
    if (bits == preferred.vectorBitSize()) preferred else preferred.withShape(VectorShape.forBitSize(bits))
}

// On the measured AVX-512 hosts, 256-bit loads crossed fewer cache lines and ran faster in Level 2.
internal fun simdBitSizeFor(osArch: String, preferredBits: Int): Int = when (osArch) {
    "amd64", "x86_64", "x64" -> if (preferredBits > 256) 256 else preferredBits
    else -> preferredBits
}
