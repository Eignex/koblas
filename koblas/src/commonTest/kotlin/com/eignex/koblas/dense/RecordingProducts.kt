@file:Suppress("LongParameterList")

package com.eignex.koblas.dense

import com.eignex.koblas.*
import com.eignex.koblas.internal.kernels.*
import com.eignex.koblas.internal.scheduling.*
import kotlin.random.Random
import kotlin.test.assertEquals
import kotlin.test.assertTrue

internal class ProductBlockCall(
    val rows: Int,
    val columns: Int,
    val depth: Int,
    val beta: Double,
    val destination: Int,
    // Blocks crossing the diagonal write to scratch before merging selected entries.
    val into: DoubleArray,
)

internal class RecordingProducts(private val delegate: PackedProductKernels) : PackedProductKernels {
    override fun packsProduct(rows: Int, columns: Int, depth: Int): Boolean = delegate.packsProduct(
        rows,
        columns,
        depth,
    )

    override val tileRows get() = delegate.tileRows
    override val tileColumns get() = delegate.tileColumns

    val blocks: MutableList<ProductBlockCall> = ArrayList()

    override val name: String get() = "recording(${delegate.name})"

    override fun productBlock(
        alpha: Double,
        packedA: DoubleArray,
        aOffset: Int,
        aGroupStride: Int,
        packedB: DoubleArray,
        bOffset: Int,
        bGroupStride: Int,
        rows: Int,
        columns: Int,
        depth: Int,
        beta: Double,
        c: DoubleArray,
        cOffset: Int,
        ldc: Int,
    ) {
        blocks.add(ProductBlockCall(rows, columns, depth, beta, cOffset, c))
        delegate.productBlock(
            alpha, packedA, aOffset, aGroupStride, packedB, bOffset, bGroupStride,
            rows, columns, depth, beta, c, cOffset, ldc,
        )
    }
}

internal fun assertTriangleProductStaysInTriangle(
    products: PackedProductKernels,
    panels: PanelKernels,
    n: Int,
    k: Int,
    lower: Boolean,
    transposeA: Boolean = false,
    transposeB: Boolean = false,
) {
    val rng = Random(20261101)
    val recorder = RecordingProducts(products)
    val blas = engineWithKernels(panels = panels, products = recorder)
    val a = randomMatrix(if (transposeA) k else n, if (transposeA) n else k, rng)
    val b = randomMatrix(if (transposeB) n else k, if (transposeB) k else n, rng)
    val c = DenseMatrix(n, n, DoubleArray(n * n) { rng.nextDouble(-1.0, 1.0) })
    val context = "${n}x$k lower=$lower tA=$transposeA tB=$transposeB on ${products.name}"

    blas.gemmt(0.875, a, transposeA, b, transposeB, -0.25, c, lower)

    for (block in recorder.blocks) {
        if (block.into !== c.values) {
            assertEquals(0.0, block.beta, "$context: a tile merged afterwards scaled the scratch it wrote")
        }
    }
    val outside = recorder.blocks.none { it.into === c.values && unselectedWindow(it, n, lower) }
    assertTrue(outside, "$context: a block wrote into the triangle the call does not select")
}

private fun unselectedWindow(block: ProductBlockCall, n: Int, lower: Boolean): Boolean {
    val row = block.destination % n
    val column = block.destination / n
    return !insideTriangle(row, block.rows, column, block.columns, lower)
}
