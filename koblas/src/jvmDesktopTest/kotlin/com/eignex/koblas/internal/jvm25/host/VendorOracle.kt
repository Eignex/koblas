package com.eignex.koblas.internal.jvm25.host

import com.eignex.koblas.*
import kotlin.math.abs
import kotlin.test.assertTrue
import kotlin.test.fail

private val testVendor: KoblasEngine? by lazy {
    Vendor.entries.firstNotNullOfOrNull {
        KoblasEngine.exactVendor(
            it,
        )
    }
}

internal fun withVendor(body: (KoblasEngine) -> Unit) {
    val blas = testVendor
    if (blas == null) {
        println("SKIPPED: no CBLAS library installed; vendor execution was not verified on this host")
        return
    }
    body(blas)
}

internal fun assertAgreesWithReference(expected: DoubleArray, actual: DoubleArray, what: String) {
    if (expected.size != actual.size) fail("$what: size ${actual.size}, expected ${expected.size}")
    for (index in expected.indices) {
        val scale = maxOf(1.0, abs(expected[index]), abs(actual[index]))
        val difference = abs(expected[index] - actual[index])
        assertTrue(
            difference <= TOLERANCE * scale,
            "$what: entry $index was ${actual[index]}, expected ${expected[index]}",
        )
    }
}

internal fun assertAgreesWithReference(expected: Double, actual: Double, what: String) {
    assertClose(expected, actual, what, TOLERANCE)
}

// Allow for differences in summation order.
private const val TOLERANCE = 1e-12
