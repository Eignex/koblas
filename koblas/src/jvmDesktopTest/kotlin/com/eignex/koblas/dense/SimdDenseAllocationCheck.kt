package com.eignex.koblas.dense

import com.eignex.koblas.*
import com.eignex.koblas.internal.jvm25.simd.*
import com.eignex.koblas.internal.kernels.*
import com.eignex.koblas.internal.scheduling.*
import com.eignex.koblas.internal.storage.BufferPool
import com.eignex.koblas.testutil.allocation.*

/**
 * Runs allocation checks for the Vector API dense panels in an uninstrumented JVM.
 *
 * Kover's test instrumentation prevents HotSpot from scalar-replacing Vector API carriers, which turns an
 * allocation-free panel into a coverage artifact, so this runs through the `simdDenseAllocationCheck` Gradle
 * task rather than a test task. Whole operations are measured beside the raw panels, so a regression says
 * which of the two moved.
 */
internal object SimdDenseAllocationCheck {
    private const val ORDER = 512
    private const val COLUMNS = 8
    private const val MAX_BYTES_PER_CALL = 8.0
    private const val WARMUP_ITERATIONS = 20_000
    private const val MEASUREMENT_ITERATIONS = 2_000
    private const val MEASUREMENT_WINDOWS = 8

    /** A square product large enough to be packed and small enough to repeat thousands of times. */
    private const val PRODUCT_ORDER = 48

    /** Too few rows and columns to block over a depth several blocks cover; a floor the caller raises. */
    private const val PRODUCT_NARROW = 12
    private const val PRODUCT_DEPTH = 400

    /** One product is the arithmetic of many panels, so it needs fewer repetitions to reach the same state. */
    private const val PRODUCT_WARMUP = 2_000
    private const val PRODUCT_ITERATIONS = 200

    /** A square order the structured probes use, raised where a machine's tile needs more than three of it. */
    private const val STRUCTURED_ORDER = 49

    /** Diagonal blocks the triangular probe spans, past what a workspace retains distinct lengths for. */
    private const val TRIANGULAR_BLOCKS = 10

    /** One triangular call is the arithmetic of a whole product, so it repeats fewer times still. */
    private const val TRIANGULAR_WARMUP = 600
    private const val TRIANGULAR_ITERATIONS = 40

    /** Diagonal blocks the second triangular probe spans, several octaves of extent above the first. */
    private const val WIDE_TRIANGULAR_BLOCKS = 32
    private const val WIDE_WARMUP = 200
    private const val WIDE_ITERATIONS = 20

    /** Wider than any grouping a backend recommends, so asking with it returns the recommendation itself. */
    private const val UNGROUPED_SIDES = 4_096

    @JvmStatic
    fun main(args: Array<String>) {
        val engine = requireNotNull(KoblasEngine.simd) {
            "dense allocation check requires the Vector API panel candidate"
        }
        val panels = engine.panelProvider
        require(
            panels === SimdPanelKernels,
        ) { "dense allocation check selected ${panels.name}" }
        require(panels.implementationFor(PanelWork.MultiDot, ORDER, COLUMNS) == panels.name) {
            "dense allocation check uses $ORDER rows, which does not reach the vector body"
        }
        assertLargeColumnUpdatesAgreeWithReference(panels)

        val longRows = 4_097
        val longColumns = 25
        val longMatrix = DoubleArray(longRows * longColumns) { (it % 17 - 8) / 16.0 }
        val longCoefficients = DoubleArray(longColumns) { (it % 11 - 5) / 8.0 }
        val longDestination = DoubleArray(longRows)
        assertAllocationFree("long column-update panel", warmup = 2_000, iterations = 200) {
            panels.columnUpdate(
                0.875, longMatrix, 0, longRows, longCoefficients, 0, 1, longRows, longColumns, longDestination, 0, 1,
            )
            longDestination[0]
        }

        val a = DoubleArray(ORDER * ORDER) { 1.0 + (it % 13) * 0.125 }
        val x = DoubleArray(ORDER) { 1.0 + (it % 7) * 0.25 }
        val y = DoubleArray(ORDER)
        val coefficients = DoubleArray(ORDER) { 0.5 + (it % 5) * 0.125 }
        val sums = DoubleArray(ORDER)

        assertAllocationFree("multi-dot panel") {
            panels.multiDot(0.875, a, 0, ORDER, x, 0, 1, ORDER, COLUMNS, 0.0, y, 0, 1)
            y[0]
        }
        assertAllocationFree("column-update panel") {
            panels.columnUpdate(0.875, a, 0, ORDER, x, 0, 1, ORDER, COLUMNS, y, 0, 1)
            y[0]
        }
        assertAllocationFree("coupled panel") {
            panels.coupledUpdateDot(0.875, a, 0, ORDER, x, 0, ORDER, COLUMNS, y, 0, coefficients, 0, sums, 0)
            sums[0]
        }
        assertAllocationFree("rank-update panel") {
            panels.rankUpdate(0.875, a, 0, ORDER, x, 0, 1, ORDER, COLUMNS, coefficients, 0, 1)
            a[0]
        }
        assertAllocationFree("unrolled absolute sum with a tail") {
            engine.vectors.asum(x, 3, ORDER - 3)
        }
        assertAllocationFree("unrolled dot with offsets and a tail") {
            engine.vectors.dot(x, 3, y, 5, ORDER - 5)
        }
        assertAllocationFree("contiguous axpy with offsets and a tail") {
            engine.vectors.axpy(y, 3, 1e-12, x, 1, ORDER - 3)
            y[3]
        }
        assertAllocationFree("unit axpy at simplex width with offsets and a tail") {
            engine.vectors.axpy(y, 3, 1.0, x, 1, 70)
            y[3]
        }
        val streamingSource = DoubleArray(65_552) { 0.125 }
        val streamingDestination = DoubleArray(streamingSource.size)
        assertAllocationFree("streaming axpy with offsets and a tail", warmup = 20_000, iterations = 2_000) {
            engine.vectors.axpy(streamingDestination, 3, 1e-12, streamingSource, 1, 65_537)
            streamingDestination[3]
        }
        assertAllocationFree("filtered iamax with an offset and a tail") {
            engine.vectors.iamax(x, 3, ORDER - 3).toDouble()
        }
        val peaked = DoubleArray(ORDER) { if (it == 3) 2.0 else -1.0 }
        assertAllocationFree("iamax filtering non improving blocks") {
            engine.vectors.iamax(peaked, 3, ORDER - 3).toDouble()
        }
        assertAllocationFree("norm with an offset and a tail") {
            engine.vectors.nrm2(x, 3, ORDER - 3)
        }
        assertAllocationFree("scale with an offset and a tail") {
            engine.vectors.scale(y, 3, 1.0, ORDER - 3)
            engine.vectors.scale(y, 3, -1.0, ORDER - 3)
            y[3]
        }
        assertAllocationFree("swap with offsets and a tail") {
            engine.vectors.swap(x, 1, y, 3, ORDER - 3)
            y[3]
        }
        assertAllocationFree("rot with offsets and a tail") {
            engine.vectors.rot(x, 1, y, 3, ORDER - 3, 1.0, 0.0)
            y[3]
        }
        checkVectorBoundaries()
        checkWholeOperations(engine)
        checkDefaultDispatch()
        checkHostComposition(engine)
        checkProducts(engine)
        checkStructuredProducts(engine)
        checkTriangularOperations(engine)
    }

    /**
     * Exercises Vector casts with Kotlin's null helper kept out of line by the JVM profile.
     * An opaque helper must receive only null, never a live Vector carrier.
     */
    private fun checkVectorBoundaries() {
        for (length in listOf(17, 129, 4_097, 65_537)) {
            val peaked = DoubleArray(length + 3) { if (it == 3) -2.0 else -0.5 }
            val increasing = DoubleArray(length + 3) { -it.toDouble() }
            assertAllocationFree("vector boundary asum length=$length") { SimdVectorOps.asum(peaked, 3, length) }
            assertAllocationFree("vector boundary iamax filter length=$length") {
                SimdVectorOps.iamax(peaked, 3, length).toDouble()
            }
            assertAllocationFree("vector boundary iamax reduction length=$length") {
                SimdVectorOps.iamax(increasing, 3, length).toDouble()
            }
        }
    }

    /**
     * Measures default-engine lookup and dispatch through the public DoubleArray entry points.
     * Storage selection and wrappers must allocate no descriptors or routes.
     */
    private fun checkDefaultDispatch() {
        val matrix = DenseMatrix.wrap(ORDER, ORDER, DoubleArray(ORDER * ORDER) { 1.0 + (it % 13) * 0.125 })
        val x = DenseVector.wrap(DoubleArray(ORDER) { 1.0 + (it % 7) * 0.25 })
        val y = DenseVector.wrap(DoubleArray(ORDER) { 0.5 })
        val destination = DenseVector.wrap(DoubleArray(ORDER))

        assertAllocationFree("dot through the default engine") { koblas.dot(x, y) }
        assertAllocationFree("overlapping unit-stride copy through the default engine") {
            koblas.copy(ORDER - 4, destination.values, destination.values, xOffset = 0, yOffset = 4)
            destination[4]
        }
        assertAllocationFree("gemv through the default engine") {
            koblas.gemv(0.875, matrix, x, -0.25, destination)
            destination[0]
        }
    }

    /**
     * Measures dense host eligibility with a binding that exports no routines. This isolates the
     * policy decision plus portable scheduling, including small calls that stay portable on Native.
     */
    private fun checkHostComposition(engine: KoblasEngine) {
        val portable = engineWithKernels(
            engine.vectors,
            engine.panelProvider,
            engine.productProvider,
            engine.triangularProvider,
        )
        val composed = engineWithHost(
            portable,
            RecordingBlas(implementations = emptySet()),
        )
        val matrix = DenseMatrix.wrap(ORDER, ORDER, DoubleArray(ORDER * ORDER) { 1.0 + (it % 13) * 0.125 })
        val x = DenseVector.wrap(DoubleArray(ORDER) { 1.0 + (it % 7) * 0.25 })
        val y = DenseVector.wrap(DoubleArray(ORDER) { 0.5 })

        assertAllocationFree("gemv behind a host composition") {
            composed.gemv(0.875, matrix, x, -0.25, y)
            y[0]
        }
    }

    /**
     * The Level 3 routines whose destination or operand is a triangle, as complete schedules. These reach
     * borrowed tiles and squares no rectangular product does, so a loan that escaped shows up here.
     */
    private fun checkStructuredProducts(engine: KoblasEngine) {
        val products = engine.productProvider
        val order = maxOf(products.tileRows * 3 + 1, STRUCTURED_ORDER)
        require(products.packsProduct(order, order, order)) {
            "the structured probe at $order cubed is not packed on this machine"
        }
        val pool = BufferPool()
        val square = order * order
        val a = DoubleArray(square) { 1.0 + (it % 13) * 0.125 }
        val b = DoubleArray(square) { 0.5 + (it % 7) * 0.25 }
        val c = DoubleArray(square)
        val kernels = requireNotNull(engine.roles)

        for (lower in booleanArrayOf(true, false)) {
            assertAllocationFree("gemmt lower=$lower", PRODUCT_WARMUP, PRODUCT_ITERATIONS) {
                kernels.scheduleGemm(
                    1e-12, a, 0, order, false, b, 0, order, false, order,
                    -0.25, c, 0, order, order, order, pool, lower,
                )
                c[0]
            }
            assertAllocationFree("syrk lower=$lower", PRODUCT_WARMUP, PRODUCT_ITERATIONS) {
                kernels.scheduleSyrk(1e-12, a, 0, order, false, order, -0.25, c, 0, order, order, order, lower, pool)
                c[0]
            }
            assertAllocationFree("syr2k lower=$lower", PRODUCT_WARMUP, PRODUCT_ITERATIONS) {
                kernels.scheduleSyr2k(
                    1e-12, a, 0, order, b, 0, order, false, order,
                    -0.25, c, 0, order, order, order, lower, pool,
                )
                c[0]
            }
        }
        for (right in booleanArrayOf(false, true)) {
            assertAllocationFree("symm right=$right", PRODUCT_WARMUP, PRODUCT_ITERATIONS) {
                kernels.scheduleSymm(
                    1e-12, a, 0, order, order, b, 0, order,
                    -0.25, c, 0, order, order, order, true, right, pool,
                )
                c[0]
            }
        }
    }

    /**
     * The triangular routines over the two things a narrow probe would miss: the thin call, whose shrinking
     * windows are more distinct lengths than a pool retains, and the substitution's own arrangements,
     * since a left call leaves its right-hand sides strided where a right call finds them adjacent.
     */
    private fun checkTriangularOperations(engine: KoblasEngine) {
        checkTriangularOrder(engine, TRIANGULAR_BLOCKS * TRIANGULAR_DIAGONAL_BLOCK)
        // A second order several octaves above the first, since a bound demonstrated at one size would be a
        // property of that size.
        checkThinSolve(engine, WIDE_TRIANGULAR_BLOCKS * TRIANGULAR_DIAGONAL_BLOCK)
    }

    private fun checkThinSolve(engine: KoblasEngine, order: Int) {
        val pool = BufferPool()
        val triangle = dominantTriangle(order)
        val b = DoubleArray(order)
        val kernels = requireNotNull(engine.roles)

        assertAllocationFree("trsm left order=$order sides=1", WIDE_WARMUP, WIDE_ITERATIONS) {
            b.fill(1.0)
            kernels.scheduleTriangularMatrix(
                1.0, triangle.values, 0, order, order, lower = true, unitDiag = false, transpose = false,
                b, 0, order, order, 1, right = false, solve = true, arrays = pool,
            )
            b[0]
        }
    }

    private fun dominantTriangle(order: Int): DenseMatrix {
        val triangle = DenseMatrix.wrap(
            order,
            order,
            DoubleArray(order * order) { 0.25 + (it % 11) * 0.0625 },
        )
        for (i in 0 until order) triangle.values[i + i * order] = 4.0
        return triangle
    }

    private fun checkTriangularOrder(engine: KoblasEngine, order: Int) {
        val pool = BufferPool()
        val triangle = dominantTriangle(order)
        val group = engine.triangularProvider.rightHandSideGroup(TRIANGULAR_DIAGONAL_BLOCK, UNGROUPED_SIDES)
        val kernels = requireNotNull(engine.roles)
        for (sides in intArrayOf(1, group + 1)) {
            val left = DoubleArray(order * sides)
            val right = DoubleArray(sides * order)
            for (unitDiag in booleanArrayOf(false, true)) {
                assertAllocationFree(
                    "trsm left sides=$sides unit=$unitDiag",
                    TRIANGULAR_WARMUP,
                    TRIANGULAR_ITERATIONS,
                ) {
                    left.fill(1.0)
                    kernels.scheduleTriangularMatrix(
                        1.0, triangle.values, 0, order, order, lower = true, unitDiag = unitDiag, transpose = false,
                        left, 0, order, order, sides, right = false, solve = true, arrays = pool,
                    )
                    left[0]
                }
                assertAllocationFree(
                    "trmm left sides=$sides unit=$unitDiag",
                    TRIANGULAR_WARMUP,
                    TRIANGULAR_ITERATIONS,
                ) {
                    left.fill(1.0)
                    kernels.scheduleTriangularMatrix(
                        1.0, triangle.values, 0, order, order, lower = true, unitDiag = unitDiag, transpose = false,
                        left, 0, order, order, sides, right = false, solve = false, arrays = pool,
                    )
                    left[0]
                }
                assertAllocationFree(
                    "trsm right sides=$sides unit=$unitDiag",
                    TRIANGULAR_WARMUP,
                    TRIANGULAR_ITERATIONS,
                ) {
                    right.fill(1.0)
                    kernels.scheduleTriangularMatrix(
                        1.0, triangle.values, 0, order, order, lower = true, unitDiag = unitDiag, transpose = false,
                        right, 0, sides, sides, order, right = true, solve = true, arrays = pool,
                    )
                    right[0]
                }
                assertAllocationFree(
                    "trmm right sides=$sides unit=$unitDiag",
                    TRIANGULAR_WARMUP,
                    TRIANGULAR_ITERATIONS,
                ) {
                    right.fill(1.0)
                    kernels.scheduleTriangularMatrix(
                        1.0, triangle.values, 0, order, order, lower = true, unitDiag = unitDiag, transpose = false,
                        right, 0, sides, sides, order, right = true, solve = false, arrays = pool,
                    )
                    right[0]
                }
            }
        }
    }

    /**
     * The product tile and the products around it, at a depth that fits one block and one that does not. A
     * tile holds its accumulators in vector registers for a whole block, so a compilation that declined to
     * scalar-replace one would allocate once per depth step.
     */
    private fun checkProducts(engine: KoblasEngine) {
        val products = engine.productProvider
        require(
            products === SimdProductKernels,
        ) { "product allocation check selected ${products.name}" }
        val rows = products.tileRows
        val columns = products.tileColumns
        val shallow = 4
        val deep = 256
        val leftShallow = DoubleArray(rows * shallow) { 1.0 + (it % 13) * 0.125 }
        val rightShallow = DoubleArray(columns * shallow) { 0.5 + (it % 7) * 0.25 }
        val leftDeep = DoubleArray(rows * deep) { 1.0 + (it % 13) * 0.125 }
        val rightDeep = DoubleArray(columns * deep) { 0.5 + (it % 7) * 0.25 }
        val tile = DoubleArray(rows * columns)

        assertAllocationFree("product tile at depth $shallow") {
            products.productBlock(
                0.875, leftShallow, 0, rows * shallow, rightShallow, 0, columns * shallow,
                rows, columns, shallow, -0.25, tile, 0, rows,
            )
            tile[0]
        }
        assertAllocationFree("product tile at depth $deep") {
            products.productBlock(
                0.875, leftDeep, 0, rows * deep, rightDeep, 0, columns * deep,
                rows, columns, deep, -0.25, tile, 0, rows,
            )
            tile[0]
        }
        checkShortEdges(products, rows, columns)
        checkBlockOfTiles(products, rows, columns)
        checkWholeProducts(engine)
    }

    /**
     * The two edges a destination can have, each on its own: a row edge takes a different writeback from a
     * whole tile and a column edge stores fewer columns, and the writeback is where accumulators that
     * stopped living in registers show up.
     */
    private fun checkShortEdges(products: PackedProductKernels, tileRows: Int, tileColumns: Int) {
        val depth = 32
        val left = DoubleArray(tileRows * depth) { 1.0 + (it % 13) * 0.125 }
        val right = DoubleArray(tileColumns * depth) { 0.5 + (it % 7) * 0.25 }
        val target = DoubleArray(tileRows * tileColumns)
        val shortRows = tileRows - 1
        val shortColumns = tileColumns - 1

        assertAllocationFree("product tile with $shortRows of $tileRows rows") {
            products.productBlock(
                0.875, left, 0, tileRows * depth, right, 0, tileColumns * depth,
                shortRows, tileColumns, depth, -0.25, target, 0, tileRows,
            )
            target[0]
        }
        assertAllocationFree("product tile with $shortColumns of $tileColumns columns") {
            products.productBlock(
                0.875, left, 0, tileRows * depth, right, 0, tileColumns * depth,
                tileRows, shortColumns, depth, -0.25, target, 0, tileRows,
            )
            target[0]
        }
        assertAllocationFree("product tile short on both axes") {
            products.productBlock(
                0.875, left, 0, tileRows * depth, right, 0, tileColumns * depth,
                shortRows, shortColumns, depth, -0.25, target, 0, tileRows,
            )
            target[0]
        }
    }

    /**
     * A block of many tiles. A microkernel measured by itself can be allocation-free while the same code
     * inlined into a traversal is not, since what a compiler keeps in registers depends on the size of the
     * method it ended up compiling.
     */
    private fun checkBlockOfTiles(products: PackedProductKernels, tileRows: Int, tileColumns: Int) {
        val depth = 64
        // One row and one column short of whole tiles, so the block has both edges inside it as well as the
        // full tiles that surround them.
        val rows = tileRows * 6 - 1
        val columns = tileColumns * 6 - 1
        val left = DoubleArray((rows + tileRows) * depth) { 1.0 + (it % 13) * 0.125 }
        val right = DoubleArray((columns + tileColumns) * depth) { 0.5 + (it % 7) * 0.25 }
        val target = DoubleArray(rows * columns)

        assertAllocationFree("block of tiles with short edges", PRODUCT_WARMUP, PRODUCT_ITERATIONS) {
            products.productBlock(
                0.875, left, 0, tileRows * depth, right, 0, tileColumns * depth,
                rows, columns, depth, -0.25, target, 0, rows,
            )
            target[0]
        }
    }

    private fun checkWholeProducts(engine: KoblasEngine) {
        val pool = BufferPool()
        val kernels = requireNotNull(engine.roles)
        // Both shapes have to be ones this machine's tile geometry really packs, or the deep probe would
        // measure the unpacked route while claiming to measure depth blocks.
        val narrow = maxOf(engine.productProvider.tileRows + 1, PRODUCT_NARROW)
        require(engine.productProvider.packsProduct(narrow, narrow, PRODUCT_DEPTH)) {
            "the deep product probe at ${narrow}x${narrow}x$PRODUCT_DEPTH is not packed on this machine"
        }
        require(engine.productProvider.packsProduct(PRODUCT_ORDER, PRODUCT_ORDER, PRODUCT_ORDER)) {
            "the square product probe at $PRODUCT_ORDER cubed is not packed on this machine"
        }
        val square = PRODUCT_ORDER * PRODUCT_ORDER
        val wide = DoubleArray(square) { 1.0 }
        val wideTarget = DoubleArray(square)
        val deepLeft = DoubleArray(narrow * PRODUCT_DEPTH) { 1.0 }
        val deepRight = DoubleArray(PRODUCT_DEPTH * narrow) { 0.5 }
        val deepTarget = DoubleArray(narrow * narrow)

        assertAllocationFree("gemm over one depth block", PRODUCT_WARMUP, PRODUCT_ITERATIONS) {
            kernels.scheduleGemm(
                1e-12, wide, 0, PRODUCT_ORDER, false, wide, 0, PRODUCT_ORDER, false,
                PRODUCT_ORDER, -0.25, wideTarget, 0, PRODUCT_ORDER, PRODUCT_ORDER, PRODUCT_ORDER, pool,
            )
            wideTarget[0]
        }
        assertAllocationFree("gemm over several depth blocks", PRODUCT_WARMUP, PRODUCT_ITERATIONS) {
            kernels.scheduleGemm(
                1e-12, deepLeft, 0, narrow, false, deepRight, 0, PRODUCT_DEPTH, false,
                PRODUCT_DEPTH, -0.25, deepTarget, 0, narrow, narrow, narrow, pool,
            )
            deepTarget[0]
        }
        checkUnpackedProducts(engine, pool)
    }

    /**
     * The route a product too small to pay for packing takes, in both of its forms: the accumulating one
     * borrows a destination column and the reducing one may borrow a coefficient column to gather into.
     */
    private fun checkUnpackedProducts(engine: KoblasEngine, pool: BufferPool) {
        val rows = 256
        val depth = 512
        val a = DoubleArray(rows * depth) { 1.0 + (it % 13) * 0.125 }
        val transposed = DoubleArray(depth * rows) { 1.0 + (it % 13) * 0.125 }
        val plainRight = DoubleArray(depth * 2) { 0.5 + (it % 7) * 0.25 }
        val storedRight = DoubleArray(2 * depth) { 0.5 + (it % 7) * 0.25 }
        val target = DoubleArray(rows * 2)
        val kernels = requireNotNull(engine.roles)

        assertAllocationFree("unpacked product accumulating columns", PRODUCT_WARMUP, PRODUCT_ITERATIONS) {
            kernels.scheduleGemm(
                1e-12, a, 0, rows, false, plainRight, 0, depth, false,
                depth, -0.25, target, 0, rows, rows, 2, pool,
            )
            target[0]
        }
        assertAllocationFree("unpacked product reducing columns", PRODUCT_WARMUP, PRODUCT_ITERATIONS) {
            kernels.scheduleGemm(
                1e-12, transposed, 0, depth, true, plainRight, 0, depth, false,
                depth, -0.25, target, 0, rows, rows, 2, pool,
            )
            target[0]
        }
        assertAllocationFree("unpacked product over a gathered column", PRODUCT_WARMUP, PRODUCT_ITERATIONS) {
            kernels.scheduleGemm(
                1e-12, transposed, 0, depth, true, storedRight, 0, 2, true,
                depth, -0.25, target, 0, rows, rows, 2, pool,
            )
            target[0]
        }
    }

    /** The complete callers, where a staging copy or a wrapper would show up that a raw panel cannot. */
    private fun checkWholeOperations(engine: KoblasEngine) {
        val matrix = DenseMatrix.wrap(ORDER, ORDER, DoubleArray(ORDER * ORDER) { 1.0 + (it % 13) * 0.125 })
        val triangle = DenseMatrix.wrap(ORDER, ORDER, DoubleArray(ORDER * ORDER) { 0.25 + (it % 11) * 0.0625 })
        for (i in 0 until ORDER) triangle.values[i + i * ORDER] = 4.0
        val x = DoubleArray(ORDER) { 1.0 + (it % 7) * 0.25 }
        val y = DoubleArray(ORDER) { 0.5 }
        val target = DoubleArray(ORDER) { 1.0 }
        val vector = DenseVector.wrap(x)
        val second = DenseVector.wrap(y)
        val destination = DenseVector.wrap(target)

        assertAllocationFree("gemv") {
            engine.gemv(0.875, matrix, vector, -0.25, second)
            y[0]
        }
        assertAllocationFree("gemv transposed") {
            engine.gemv(0.875, matrix, vector, -0.25, second, transpose = true)
            y[0]
        }
        assertAllocationFree("symv") {
            engine.symv(0.875, matrix, vector, -0.25, second)
            y[0]
        }
        assertAllocationFree("ger") {
            engine.ger(1e-12, vector, second, matrix)
            matrix.values[0]
        }
        val tiny = DoubleArray(36)
        val tinyX = DoubleArray(6) { it / 8.0 }
        val tinyY = DoubleArray(6) { (6 - it) / 16.0 }
        assertAllocationFree("windowed ger shrinking batch") {
            for (start in 1..5) {
                val extent = 6 - start
                engine.ger(
                    extent, extent, -1.0, tinyX, tinyY, tiny,
                    xOffset = start, yOffset = start, aOffset = start + start * 6, lda = 6,
                )
            }
            tiny.last()
        }
        assertAllocationFree("syr") {
            engine.syr(1e-12, vector, matrix)
            matrix.values[0]
        }
        assertAllocationFree("syr2") {
            engine.syr2(1e-12, vector, second, matrix)
            matrix.values[0]
        }
        assertAllocationFree("trmv") {
            target.fill(1.0)
            engine.trmv(triangle, destination, lower = true)
            target[0]
        }
        assertAllocationFree("trsv") {
            target.fill(1.0)
            engine.trsv(triangle, destination, lower = true)
            target[0]
        }
    }

    private fun assertAllocationFree(
        name: String,
        warmup: Int = WARMUP_ITERATIONS,
        iterations: Int = MEASUREMENT_ITERATIONS,
        block: AllocationProbe,
    ) {
        val bytes = bytesPerCall(block, MAX_BYTES_PER_CALL, warmup, iterations, MEASUREMENT_WINDOWS)
        check(bytes <= MAX_BYTES_PER_CALL) { "$name allocated $bytes B per call" }
        println("$name allocated $bytes B per call")
    }
}
