package com.eignex.koblas.bench

import com.eignex.koblas.KoblasEngine
import com.eignex.koblas.internal.kernels.PACKED_PRODUCT_MINIMUM_WORK
import com.eignex.koblas.internal.scheduling.PRODUCT_BLOCK_COLUMNS
import com.eignex.koblas.internal.scheduling.PRODUCT_BLOCK_DEPTH
import com.eignex.koblas.internal.scheduling.PRODUCT_BLOCK_ROWS
import com.eignex.koblas.internal.scheduling.TRIANGULAR_DIAGONAL_BLOCK
import java.lang.reflect.Modifier
import java.nio.file.Files
import java.nio.file.Path
import kotlin.test.Test
import kotlin.test.assertTrue

class CasesFileTest {
    private fun workloads() = Cases.parse(Files.readString(Path.of("cases.txt")))

    @Test fun `inventory retains routine families across dense operations`() {
        val routines = KoblasEngine::class.java.declaredMethods
            .filter {
                Modifier.isPublic(it.modifiers) &&
                    !Modifier.isStatic(it.modifiers) &&
                    !it.name.startsWith("get") &&
                    '$' !in it.name
            }.map { it.name }.toSet()
        val cases = workloads()
        val names = mapOf("scale" to "scal")
        val covered = cases.map { it.operation }.toSet()

        assertTrue(
            routines.all { names.getOrElse(it) { it } in covered },
            "Review representative case membership when the engine adds a routine family",
        )
    }

    @Test fun `inventory samples vector boundaries and different storage traversals`() {
        val cases = workloads()

        assertTrue(cases.filter { it.operation == "dot" }.map { it.dimension(0) }.containsAll(listOf(31, 32, 33)))
        assertTrue(cases.filter { it.operation == "iamax" }.map { it.dimension(0) }.containsAll(listOf(255, 256, 257)))
        assertTrue(cases.mapNotNull { it.options["stride"] }.toSet().containsAll(setOf("2", "-1", "-2")))
    }

    @Test fun `inventory samples packing and schedule boundaries with alternate orientations`() {
        val cases = workloads()
        val products = cases.filter { it.operation == "gemm" }
        val work = products.map { it.dimensions.fold(1L) { product, extent -> product * extent } }

        assertTrue(work.any { it < PACKED_PRODUCT_MINIMUM_WORK })
        assertTrue(PACKED_PRODUCT_MINIMUM_WORK in work)
        assertTrue(work.any { it > PACKED_PRODUCT_MINIMUM_WORK })
        val crossing = products.filter {
            it.dimension(0) > PRODUCT_BLOCK_ROWS &&
                it.dimension(1) > PRODUCT_BLOCK_COLUMNS && it.dimension(2) > PRODUCT_BLOCK_DEPTH
        }
        assertTrue(crossing.any { it.options["layout"] == "borrowed" })
        for (operation in listOf("trsm", "trmm")) {
            assertTrue(
                cases.any {
                    it.operation == operation && it.option("side", "L") == "L" &&
                        it.dimension(0) > TRIANGULAR_DIAGONAL_BLOCK && it.dimension(1) < 16
                },
            )
            assertTrue(
                cases.any {
                    it.operation == operation && it.option("side", "L") == "R" &&
                        it.dimension(1) > TRIANGULAR_DIAGONAL_BLOCK && it.dimension(0) < 16
                },
            )
        }
        for ((option, value) in listOf("transA" to "T", "transB" to "T", "uplo" to "U", "diag" to "U")) {
            assertTrue(cases.any { it.options[option] == value })
        }
    }

    @Test fun `inventory includes large and strided working sets`() {
        val cases = workloads()

        assertTrue(cases.any { it.dimension(0) > 4194304 })
        assertTrue(cases.any { it.dimension(0) > 1048576 && it.options["stride"] == "-2" })
    }
}
