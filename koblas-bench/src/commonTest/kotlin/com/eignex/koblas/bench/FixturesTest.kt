package com.eignex.koblas.bench

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

class FixturesTest {
    @Test
    fun `matrix fixtures reject shapes that overflow an array length`() {
        assertFailsWith<IllegalArgumentException> { Fixtures.matrix(65_536, 65_536, 1) }
    }

    @Test
    fun `dense triangular fixtures bound the off diagonal row norm at every order`() {
        for (order in listOf(1, 31, 257)) {
            for (lower in listOf(true, false)) {
                val matrix = Fixtures.triangular(order, 1, lower)

                val maximum = (0 until order).maxOf { row ->
                    (0 until order).filter { it != row }.sumOf { column -> kotlin.math.abs(matrix[row, column]) }
                }

                assertTrue(maximum < 0.5, "order=$order lower=$lower offDiagonalNorm=$maximum")
            }
        }
    }

    @Test
    fun `fixtures have stable golden digests`() {
        assertEquals("173cc3a80546954d", digest(Fixtures.vector(16, 1)))
    }
}
