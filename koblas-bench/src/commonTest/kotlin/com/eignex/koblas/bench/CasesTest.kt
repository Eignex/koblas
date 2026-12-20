package com.eignex.koblas.bench

import com.eignex.koblas.*
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith

class CasesTest {
    @Test
    fun `parser rejects workloads outside the engine surface`() {
        for (id in listOf(
            "copy-overlap+17+uniform", "axpy-views+17+uniform",
            "spdot-view+64+sparse-uniform+density=0.125",
            "spbuild-triplets+17x9+sparse-uniform+density=0.1",
            "spbuild-duplicates+17x9+sparse-uniform+density=0.1",
        )) {
            assertFailsWith<IllegalArgumentException> { Cases.parse(id) }
        }
    }

    @Test
    fun `shrinking rank update batches require a nonempty sequence`() {
        for (operation in listOf("ger-shrinking", "ger-window-shrinking")) {
            assertFailsWith<IllegalArgumentException> { Cases.parse("$operation+1+uniform") }
            assertEquals(listOf(6), Cases.parse("$operation+6+uniform").single().dimensions)
        }
    }

    @Test
    fun `parser accepts canonical cases`() {
        val cases = Cases.parse("""
            # comment
            dot+32+uniform
            gemm+32x21x48+uniform+transA=T
            dot+8388609+uniform+stride=257
        """.trimIndent())

        assertEquals(listOf("dot", "gemm", "dot"), cases.map { it.operation })
        assertEquals("gemm+32x21x48+uniform+transA=T", cases[1].id)
    }

    @Test
    fun `parser rejects malformed and duplicate cases`() {
        assertFailsWith<IllegalArgumentException> { Cases.parse("unknown+4+uniform") }
        assertFailsWith<IllegalArgumentException> { Cases.parse("dot++4+uniform") }
        assertFailsWith<IllegalArgumentException> { Cases.parse("gemm+4x4+uniform") }
        assertFailsWith<IllegalArgumentException> { Cases.parse("dot+2147483648+uniform") }
        assertFailsWith<IllegalArgumentException> { Cases.parse("dot+4+uniform+stride=0") }
        assertFailsWith<IllegalArgumentException> { Cases.parse("dot+4+uniform+stride=-2147483648") }
        assertFailsWith<IllegalArgumentException> { Cases.parse("dot+4+uniform+transA=T") }
        assertFailsWith<IllegalArgumentException> { Cases.parse("spdot+4096+sparse-uniform+density=0.01+transA=T") }
        assertFailsWith<IllegalArgumentException> { Cases.parse("spdot+4096+uniform+density=0.01") }
        assertFailsWith<IllegalArgumentException> { Cases.parse("spdot+4096+sparse-uniform") }
        assertFailsWith<IllegalArgumentException> { Cases.parse("gemm+4x4x4+triangular") }
        assertFailsWith<IllegalArgumentException> { Cases.parse("gemm-tile+9x4x32+uniform") }
        assertFailsWith<IllegalArgumentException> { Cases.parse("dot+4096+uniform+packed=4x4") }
        assertFailsWith<IllegalArgumentException> { Cases.parse("dot+4+uniform\ndot+4+uniform") }
    }

    @Test
    fun `vector timings reject unrelated boundaries`() {
        for (operation in listOf("scal+64+uniform", "ger+8x4+uniform")) {
            assertEquals("arithmetic", Cases.parse("$operation+timing=arithmetic").single().options["timing"])
            for (timing in listOf("pack-plus-compute", "prepacked-compute", "reset-and-arithmetic", "unknown")) {
                assertFailsWith<IllegalArgumentException> { Cases.parse("$operation+timing=$timing") }
            }
        }
    }

    @Test
    fun `option order does not change case identity`() {
        val canonical = "trsm+15x7+triangular+side=R+uplo=U+transA=T+diag=U"
        val reordered = "trsm+15x7+triangular+diag=U+transA=T+uplo=U+side=R"

        val expected = Cases.parse(canonical).single()
        val actual = Cases.parse(reordered).single()

        assertEquals(expected, actual)
        assertFailsWith<IllegalArgumentException> { Cases.parse("$canonical\n$reordered") }
    }
}
