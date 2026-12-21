package com.eignex.koblas.bench

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith

class CasesTest {
    @Test
    fun `parser accepts canonical cases`() {
        val cases = Cases.parse(
            """
            # comment
            dot+32+uniform
            gemm+32x21x48+uniform+transA=T
            dot+8388609+uniform+stride=257
            """.trimIndent(),
        )

        assertEquals(listOf("dot", "gemm", "dot"), cases.map { it.operation })
        assertEquals("gemm+32x21x48+uniform+transA=T", cases[1].id)
    }

    @Test
    fun `parser rejects malformed and duplicate cases`() {
        for (invalid in listOf(
            "unknown+4+uniform",
            "dot++4+uniform",
            "gemm+4x4+uniform",
            "dot+2147483648+uniform",
            "dot+4+uniform+stride=0",
            "dot+4+uniform+stride=-2147483648",
            "dot+4+uniform+transA=T",
            "gemm+4x4x4+triangular",
            "scal+64+uniform+timing=arithmetic",
            "dot+4+uniform\ndot+4+uniform",
        )) {
            assertFailsWith<IllegalArgumentException>(invalid) { Cases.parse(invalid) }
        }
    }

    @Test
    fun `option order does not change case identity`() {
        val canonical = "trsm+15x7+triangular+side=R+uplo=U+transA=T+diag=U"
        val reordered = "trsm+15x7+triangular+diag=U+transA=T+uplo=U+side=R"

        val expected = Cases.parseSingle(canonical)
        val actual = Cases.parseSingle(reordered)

        assertEquals(expected, actual)
        assertFailsWith<IllegalArgumentException> { Cases.parse("$canonical\n$reordered") }
    }
}
