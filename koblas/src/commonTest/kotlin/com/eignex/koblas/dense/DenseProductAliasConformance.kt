package com.eignex.koblas.dense

import com.eignex.koblas.*
import kotlin.random.Random

/** Alias layouts distinguish shared wrappers, shared storage and independent operand values. */
private enum class ProductAlias {
    SameMatrix,
    SharedArray,
    Left,
    Right,
    Neither,
    SharedInputs,
}

/** Checks pre-call values against the oracle across every alias layout. */
private fun assertProductAliasesAgreeWithReference(
    call: (DenseMatrix, DenseMatrix, DenseMatrix) -> Unit,
    reference: (DenseMatrix, DenseMatrix, DenseMatrix) -> Unit,
) {
    val rng = Random(20261013)
    val order = 6
    for (alias in ProductAlias.entries) {
        val c = randomMatrix(order, order, rng)
        val a = when (alias) {
            ProductAlias.SameMatrix, ProductAlias.SharedArray, ProductAlias.Left -> c
            else -> randomMatrix(order, order, rng)
        }
        val b = when (alias) {
            ProductAlias.SameMatrix, ProductAlias.Right -> c
            ProductAlias.SharedArray -> DenseMatrix.wrap(order, order, c.values)
            ProductAlias.SharedInputs -> DenseMatrix.wrap(order, order, a.values)
            else -> randomMatrix(order, order, rng)
        }
        val originalA = a.copyOf()
        val originalB = b.copyOf()
        val expected = c.copyOf()
        reference(originalA, originalB, expected)

        call(a, b, c)

        assertClose(expected.values, c.values, "product alias=$alias")
        if (a.values !== c.values) assertClose(originalA.values, a.values, "left input changed")
        if (b.values !== c.values) assertClose(originalB.values, b.values, "right input changed")
    }
}

/** Shared storage must retain distinct shapes, including a transposed input staged against its destination. */
internal fun assertRectangularProductAliasesAgreeWithReference(blas: KoblasEngine) {
    val rng = Random(20261014)
    for (aliasDestination in booleanArrayOf(false, true)) {
        val a = randomMatrix(3, 2, rng)
        val b = if (aliasDestination) randomMatrix(3, 3, rng) else DenseMatrix.wrap(2, 3, a.values)
        val c = if (aliasDestination) DenseMatrix.wrap(2, 3, a.values) else randomMatrix(3, 3, rng)
        val expected = c.copyOf()
        ReferenceBlas.gemm(0.875, a.copyOf(), aliasDestination, b.copyOf(), false, -0.25, expected)

        blas.gemm(0.875, a, aliasDestination, b, false, -0.25, c)

        assertClose(expected.values, c.values, "rectangular alias=$aliasDestination")
    }
}

/** All affected products, with independent transpose flags, stored triangles and symmetric sides. */
internal fun assertDenseProductAliasesAgreeWithReference(blas: KoblasEngine) {
    for (transposeA in booleanArrayOf(false, true)) {
        for (transposeB in booleanArrayOf(false, true)) {
            assertProductAliasesAgreeWithReference(
                { a, b, c -> blas.gemm(0.875, a, transposeA, b, transposeB, -0.25, c) },
                { a, b, c -> ReferenceBlas.gemm(0.875, a, transposeA, b, transposeB, -0.25, c) },
            )
            for (lower in booleanArrayOf(false, true)) {
                assertProductAliasesAgreeWithReference(
                    { a, b, c -> blas.gemmt(0.875, a, transposeA, b, transposeB, -0.25, c, lower) },
                    { a, b, c -> ReferenceBlas.gemmt(0.875, a, transposeA, b, transposeB, -0.25, c, lower) },
                )
            }
        }
        for (lower in booleanArrayOf(false, true)) {
            assertProductAliasesAgreeWithReference(
                { a, b, c -> blas.syr2k(0.875, a, b, transposeA, -0.25, c, lower) },
                { a, b, c -> ReferenceBlas.syr2k(0.875, a, b, transposeA, -0.25, c, lower) },
            )
            assertProductAliasesAgreeWithReference(
                { a, b, c -> blas.symm(0.875, a, b, -0.25, c, lower, transposeA) },
                { a, b, c -> ReferenceBlas.symm(0.875, a, b, -0.25, c, lower, transposeA) },
            )
        }
    }
}
