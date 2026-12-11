package com.eignex.koblas.internal.jvm25.simd

private const val X86_MAX_BITS = 256
private const val AARCH64_MAX_BITS = 2048

internal val simdOsArch = System.getProperty("os.arch").orEmpty()

private fun x86VectorArchitecture(osArch: String): Boolean =
    osArch == "amd64" || osArch == "x86_64" || osArch == "x64"

internal fun simdBitSizeFor(osArch: String, preferredBits: Int): Int =
    if (x86VectorArchitecture(osArch)) minOf(X86_MAX_BITS, preferredBits) else preferredBits

/** The x86 policy caps the species. AArch64 SVE has an architectural 2048-bit maximum. */
internal fun maximumDoubleVectorLanes(osArch: String): Int? = when {
    x86VectorArchitecture(osArch) -> X86_MAX_BITS / Double.SIZE_BITS
    osArch == "aarch64" || osArch == "arm64" -> AARCH64_MAX_BITS / Double.SIZE_BITS
    else -> null
}
