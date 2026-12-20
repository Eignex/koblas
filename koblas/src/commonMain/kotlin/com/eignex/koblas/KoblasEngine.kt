@file:kotlin.jvm.JvmName("Koblas")
@file:kotlin.jvm.JvmMultifileClass
@file:Suppress("TooManyFunctions", "LongParameterList", "VariableNaming", "FunctionParameterNaming", "MaxLineLength")

package com.eignex.koblas

import com.eignex.koblas.internal.engine.*
import com.eignex.koblas.internal.host.HostBlas
import com.eignex.koblas.internal.kernels.*
import com.eignex.koblas.internal.kernels.scalar.ScalarVectorKernels
import com.eignex.koblas.internal.operations.*
import com.eignex.koblas.internal.storage.requireVectorWindow
import com.eignex.koblas.internal.storage.sameVectorMapping
import com.eignex.koblas.internal.storage.windowsOverlap

/**
 * Dense Levels 1-3 BLAS over primitive [DoubleArray] windows through one immutable engine.
 *
 * The portable engine runs the shared schedule over its own kernels; the default [koblas] engine routes
 * between owned kernels by measured cutoffs; an automatic engine also uses one optional host library above
 * its cutoffs and otherwise runs the same schedule over its owned kernels; a named vendor engine from
 * [KoblasEngine.vendor] uses portable coverage for routines its library does not export.
 * [KoblasEngine.exactVendor] exposes only the vendor for comparisons. [koblas] selects the owned engine
 * unless startup configuration overrides it.
 *
 * Matrices are column-major. Entry `A(i, j)` lives at `offset + i + j * lda`, where the leading dimension
 * `lda` is the stride between columns in elements. Transpose flags let callers use the original storage.
 * Vector entry `i` lives at `offset + i * stride`. The offset addresses the first logical entry even
 * when the stride is negative.
 *
 * Routines validate windows before writing. Invalid dimensions, leading dimensions or array bounds
 * throw [DimensionMismatch]. A zero vector stride throws [IllegalArgumentException].
 *
 * Copies, AXPY and matrix operations stage overlapping inputs when needed. For rotations and swaps,
 * callers must stage partial overlaps. Concurrent calls may share read-only inputs. Each destination
 * must be disjoint from all windows used by other concurrent calls.
 *
 * Routines preserve BLAS no-read rules. Rounding, reduction order and unspecified exceptional results
 * depend on the selected engine.
 */
public class KoblasEngine internal constructor(
    /** Implementation identifier for diagnostics. */
    public val name: String,
    internal val roles: KernelSet? = ScalarKernelSet,
    internal val host: HostBlas? = null,
    private val tuning: EngineTuning? = null,
    internal val id: String = name,
) {
    /** Bound host library vendor, or null when no host library is bound. */
    public val vendor: Vendor? get() = host?.vendor

    private val vectorDispatch: VectorDispatch? = when {
        roles == null -> null
        host == null && roles.vectors === ScalarVectorKernels -> null
        else -> VectorDispatch(name, roles.vectors, host, tuning)
    }

    /** Direct Level 1 kernel entry: scalar singleton, exact host binding, or thresholded dispatcher. */
    internal val vectors: VectorKernels = when {
        vectorDispatch != null -> vectorDispatch
        roles == null -> requireNotNull(host) { "Exact engine $name has no host binding" }
        else -> ScalarVectorKernels
    }

    internal val panelProvider: PanelKernels get() = roles?.panels ?: missingRole()
    internal val productProvider: PackedProductKernels get() = roles?.products ?: missingRole()
    internal val triangularProvider: TriangularKernels get() = roles?.triangular ?: missingRole()

    internal fun vectorProviderFor(
        operation: EngineImplementation,
        length: Int,
        contiguous: Boolean = true,
    ): VectorKernels = vectorDispatch?.providerFor(operation, length, contiguous) ?: vectors

    internal fun hostForCall(
        operation: EngineImplementation,
        rows: Int,
        columns: Int,
        depth: Int,
        borrowed: Boolean,
    ): HostBlas? {
        val selected = wholeCallFor(operation, rows, columns, depth, borrowed)
        if (selected != null) return selected
        if (roles == null) {
            throw UnsupportedOperationException("${operation.entryPoint} is not exported by $name")
        }
        return null
    }

    internal fun wholeCallFor(
        operation: EngineImplementation,
        rows: Int,
        columns: Int,
        depth: Int = 1,
        borrowed: Boolean = false,
    ): HostBlas? = host?.takeIf {
        operation in it.implementations &&
            (tuning?.hostEligible(operation, rows, columns, depth, borrowed) != false)
    }

    internal fun providerFor(
        operation: EngineImplementation,
        rows: Int,
        columns: Int,
        depth: Int,
        contiguous: Boolean,
        borrowed: Boolean,
    ): String = if (operation.vector) {
        vectorProviderFor(operation, rows, contiguous).id
    } else {
        wholeCallFor(operation, rows, columns, depth, borrowed)?.id ?: "scheduled"
    }

    internal fun implementationFor(
        operation: EngineImplementation,
        length: Int,
        contiguous: Boolean = true,
    ): String? {
        val provider = vectorProviderFor(operation, length, contiguous)
        return provider.takeIf {
            operation in it.implementations && !it.dynamicAttribution(operation)
        }?.name
    }

    private fun missingRole(): Nothing = throw UnsupportedOperationException("This operation is not supplied by $name")

    /** Engine selection for startup configuration, tests and comparisons. */
    public companion object {
        /**
         * Selects the same engine as the `koblas.engine` property or `KOBLAS_ENGINE` environment setting.
         * Accepts owned, auto, scalar, simd or a [Vendor.vendorName], ignoring case and surrounding whitespace.
         * Owned is the default: the owned kernels under the platform's measured cutoffs, without a host
         * library. Auto adds the first available compatible vendor above its cutoffs.
         * Assign the result to [koblas] during ordered startup to configure the default engine.
         *
         * @throws IllegalArgumentException for an unknown name.
         * @throws IllegalStateException when the requested engine is unavailable.
         */
        @kotlin.jvm.JvmStatic
        public fun select(setting: String): KoblasEngine = engineFromSetting(setting)

        /** Opens [vendor] with portable coverage, just as selecting its name through [select]; null if unavailable. */
        @kotlin.jvm.JvmStatic
        public fun vendor(vendor: Vendor): KoblasEngine? = configuredVendorEngine(vendor)

        /** Opens exactly [vendor] for tests and comparisons; null if unavailable. Missing operations remain unsupported. */
        @kotlin.jvm.JvmStatic
        public fun exactVendor(vendor: Vendor): KoblasEngine? = exactVendorEngine(vendor)

        /** Portable Kotlin across all three levels. */
        @get:kotlin.jvm.JvmStatic
        public val scalar: KoblasEngine get() = scalarEngine

        /**
         * The JVM Vector API engine, available on JDK 25+ with the Vector API module enabled, or null otherwise.
         *
         * On the JVM, [koblas] retains these kernels when available, alongside its selected host library.
         * A window too short or too strided for a vector body runs a portable fallback.
         */
        @get:kotlin.jvm.JvmStatic
        public val simd: KoblasEngine? get() = simdEngine
    }

    // Level 1: vector operations.

    /** Dot product of two length-[n] windows. */
    public fun dot(
        n: Int,
        x: DoubleArray,
        y: DoubleArray,
        xOffset: Int = 0,
        xStride: Int = 1,
        yOffset: Int = 0,
        yStride: Int = 1,
    ): Double {
        requireVectorWindow(x.size, xOffset, n, xStride, "dot x")
        requireVectorWindow(y.size, yOffset, n, yStride, "dot y")
        return vectors.dot(x, xOffset, y, yOffset, n, xStride, yStride)
    }

    /** Copies [n] entries from [x] into [y], staging destructive overlaps. */
    public fun copy(
        n: Int,
        x: DoubleArray,
        y: DoubleArray,
        xOffset: Int = 0,
        xStride: Int = 1,
        yOffset: Int = 0,
        yStride: Int = 1,
    ) {
        requireVectorWindow(x.size, xOffset, n, xStride, "copy x")
        requireVectorWindow(y.size, yOffset, n, yStride, "copy y")
        if (n == 0 || sameVectorMapping(x, xOffset, n, xStride, y, yOffset, n, yStride)) return
        val aliased = windowsOverlap(x, xOffset, n, xStride, y, yOffset, n, yStride)
        stagedWindow(x, xOffset, n, xStride, aliased) { xv, xo, xs ->
            vectors.copy(xv, xo, y, yOffset, n, xs, yStride)
        }
    }

    /** Adds `alpha * x` into [y] over [n] entries; zero [alpha] reads no entries and destructive aliases are staged. */
    public fun axpy(
        n: Int,
        alpha: Double,
        x: DoubleArray,
        y: DoubleArray,
        xOffset: Int = 0,
        xStride: Int = 1,
        yOffset: Int = 0,
        yStride: Int = 1,
    ) {
        requireVectorWindow(x.size, xOffset, n, xStride, "axpy x")
        requireVectorWindow(y.size, yOffset, n, yStride, "axpy y")
        if (alpha == 0.0 || n == 0) return
        val aliased = !sameVectorMapping(x, xOffset, n, xStride, y, yOffset, n, yStride) &&
            windowsOverlap(x, xOffset, n, xStride, y, yOffset, n, yStride)
        stagedWindow(x, xOffset, n, xStride, aliased) { xv, xo, xs ->
            vectors.axpy(y, yOffset, alpha, xv, xo, n, yStride, xs)
        }
    }

    /** Scales [n] entries of [x] in place by [alpha]. */
    public fun scale(
        n: Int,
        alpha: Double,
        x: DoubleArray,
        xOffset: Int = 0,
        xStride: Int = 1,
    ) {
        requireVectorWindow(x.size, xOffset, n, xStride, "scale x")
        if (alpha == 1.0 || n == 0) return
        vectors.scale(x, xOffset, alpha, n, xStride)
    }

    /** Rescaled Euclidean norm over [n] entries, or zero when empty. */
    public fun nrm2(
        n: Int,
        x: DoubleArray,
        xOffset: Int = 0,
        xStride: Int = 1,
    ): Double {
        requireVectorWindow(x.size, xOffset, n, xStride, "nrm2 x")
        return vectors.nrm2(x, xOffset, n, xStride)
    }

    /** Sum of absolute values over [n] entries, or zero when empty. */
    public fun asum(
        n: Int,
        x: DoubleArray,
        xOffset: Int = 0,
        xStride: Int = 1,
    ): Double {
        requireVectorWindow(x.size, xOffset, n, xStride, "asum x")
        return vectors.asum(x, xOffset, n, xStride)
    }

    /** Plain sum over [n] entries. Reduction order and rounding follow the selected kernel. */
    public fun sum(
        n: Int,
        x: DoubleArray,
        xOffset: Int = 0,
        xStride: Int = 1,
    ): Double {
        requireVectorWindow(x.size, xOffset, n, xStride, "sum x")
        return vectors.sum(x, xOffset, n, xStride)
    }

    /** Logical index in `0 until n` of a maximum-magnitude entry, or `-1` when empty. Ties and NaNs follow the selected kernel. */
    public fun iamax(
        n: Int,
        x: DoubleArray,
        xOffset: Int = 0,
        xStride: Int = 1,
    ): Int {
        requireVectorWindow(x.size, xOffset, n, xStride, "iamax x")
        return vectors.iamax(x, xOffset, n, xStride)
    }

    /** Plane rotation `(c, s, -s, c)` over [n] entries. Equal mappings are safe; callers must stage partial overlaps. */
    public fun rot(
        n: Int,
        x: DoubleArray,
        y: DoubleArray,
        c: Double,
        s: Double,
        xOffset: Int = 0,
        xStride: Int = 1,
        yOffset: Int = 0,
        yStride: Int = 1,
    ) {
        requireVectorWindow(x.size, xOffset, n, xStride, "rot x")
        requireVectorWindow(y.size, yOffset, n, yStride, "rot y")
        vectors.rot(x, xOffset, y, yOffset, n, c, s, xStride, yStride)
    }

    /** Exchanges [n] entries between [x] and [y]. Callers must stage partial overlaps, as for [rot]. */
    public fun swap(
        n: Int,
        x: DoubleArray,
        y: DoubleArray,
        xOffset: Int = 0,
        xStride: Int = 1,
        yOffset: Int = 0,
        yStride: Int = 1,
    ) {
        requireVectorWindow(x.size, xOffset, n, xStride, "swap x")
        requireVectorWindow(y.size, yOffset, n, yStride, "swap y")
        vectors.swap(x, xOffset, y, yOffset, n, xStride, yStride)
    }

    // Level 2: matrix-vector operations.

    /**
     * `y = alpha * op(A) * x + beta * y` for `A` of shape `m x n` (column-major).
     * A zero [alpha] reads neither matrix nor input vector, and a zero [beta] overwrites [y] without reading it.
     * [transpose] selects `Aᵀ`. Aliases with [y] are staged.
     */
    public fun gemv(
        m: Int,
        n: Int,
        alpha: Double,
        a: DoubleArray,
        x: DoubleArray,
        beta: Double,
        y: DoubleArray,
        transpose: Boolean = false,
        aOffset: Int = 0,
        lda: Int = m,
        xOffset: Int = 0,
        xStride: Int = 1,
        yOffset: Int = 0,
        yStride: Int = 1,
    ): Unit = multiplyMatrixVector(m, n, alpha, a, aOffset, lda, x, xOffset, xStride, beta, y, yOffset, yStride, transpose)

    /**
     * `y = alpha * A * x + beta * y` for symmetric `n x n` [a], reading only the [lower] or upper triangle.
     * A zero [alpha] reads neither matrix nor input vector, and a zero [beta] overwrites [y] without reading it.
     */
    public fun symv(
        n: Int,
        alpha: Double,
        a: DoubleArray,
        x: DoubleArray,
        beta: Double,
        y: DoubleArray,
        lower: Boolean = true,
        aOffset: Int = 0,
        lda: Int = n,
        xOffset: Int = 0,
        xStride: Int = 1,
        yOffset: Int = 0,
        yStride: Int = 1,
    ): Unit = multiplySymmetricVector(n, alpha, a, aOffset, lda, x, xOffset, xStride, beta, y, yOffset, yStride, lower)

    /** Adds `alpha * x * yᵀ` to `m x n` matrix [a], staging aliased inputs. */
    public fun ger(
        m: Int,
        n: Int,
        alpha: Double,
        x: DoubleArray,
        y: DoubleArray,
        a: DoubleArray,
        xOffset: Int = 0,
        xStride: Int = 1,
        yOffset: Int = 0,
        yStride: Int = 1,
        aOffset: Int = 0,
        lda: Int = m,
    ): Unit = updateDenseRank(m, n, alpha, x, xOffset, xStride, y, yOffset, yStride, a, aOffset, lda)

    /** Adds `alpha * x * xᵀ` to the selected triangle of `n x n` [a]. Aliased inputs are staged. */
    public fun syr(
        n: Int,
        alpha: Double,
        x: DoubleArray,
        a: DoubleArray,
        lower: Boolean = true,
        xOffset: Int = 0,
        xStride: Int = 1,
        aOffset: Int = 0,
        lda: Int = n,
    ): Unit = updateSymmetricRank(n, alpha, x, xOffset, xStride, a, aOffset, lda, lower)

    /** Adds `alpha * (x * yᵀ + y * xᵀ)` to the selected triangle of `n x n` [a]. Aliased inputs are staged. */
    public fun syr2(
        n: Int,
        alpha: Double,
        x: DoubleArray,
        y: DoubleArray,
        a: DoubleArray,
        lower: Boolean = true,
        xOffset: Int = 0,
        xStride: Int = 1,
        yOffset: Int = 0,
        yStride: Int = 1,
        aOffset: Int = 0,
        lda: Int = n,
    ): Unit = updateSymmetricRankTwo(n, alpha, x, xOffset, xStride, y, yOffset, yStride, a, aOffset, lda, lower)

    /**
     * Solves `op(A) * x = b` in place using the selected triangle of `n x n` [a].
     * [transpose] transposes it and [unitDiag] assumes a unit diagonal. Aliased matrix entries are staged.
     * No singularity check is performed.
     */
    public fun trsv(
        n: Int,
        a: DoubleArray,
        x: DoubleArray,
        lower: Boolean,
        transpose: Boolean = false,
        unitDiag: Boolean = false,
        aOffset: Int = 0,
        lda: Int = n,
        xOffset: Int = 0,
        xStride: Int = 1,
    ): Unit = applyTriangularVector(n, a, aOffset, lda, x, xOffset, xStride, lower, transpose, unitDiag, solve = true)

    /**
     * Multiplies `x = op(A) * x` in place using the selected triangle of `n x n` [a].
     * [transpose] transposes it and [unitDiag] assumes a unit diagonal. Aliased matrix entries are staged.
     */
    public fun trmv(
        n: Int,
        a: DoubleArray,
        x: DoubleArray,
        lower: Boolean,
        transpose: Boolean = false,
        unitDiag: Boolean = false,
        aOffset: Int = 0,
        lda: Int = n,
        xOffset: Int = 0,
        xStride: Int = 1,
    ): Unit = applyTriangularVector(n, a, aOffset, lda, x, xOffset, xStride, lower, transpose, unitDiag, solve = false)

    // Level 3: matrix-matrix operations.

    /**
     * `C = alpha * op(A) * op(B) + beta * C` (BLAS `dgemm`), with logical shapes `op(A): m x k`,
     * `op(B): k x n`, `C: m x n`.
     *
     * Inputs sharing [c]'s storage are snapshotted first. A zero [alpha] or empty [k] scales [c] without
     * reading operands; a zero [beta] overwrites [c] without reading it.
     */
    public fun gemm(
        m: Int,
        n: Int,
        k: Int,
        alpha: Double,
        a: DoubleArray,
        transposeA: Boolean,
        b: DoubleArray,
        transposeB: Boolean,
        beta: Double,
        c: DoubleArray,
        aOffset: Int = 0,
        lda: Int = if (transposeA) k else m,
        bOffset: Int = 0,
        ldb: Int = if (transposeB) n else k,
        cOffset: Int = 0,
        ldc: Int = m,
    ): Unit = multiplyDenseMatrices(
        m, n, k, alpha, a, aOffset, lda, transposeA, b, bOffset, ldb, transposeB, beta, c, cOffset, ldc,
    )

    /**
     * `C = alpha * op(A) * op(B) + beta * C` in only the selected triangle of `n x n` [c] (Netlib `GEMMTR`).
     * `op(A)` is `n x k`, `op(B)` is `k x n`. The opposite triangle is neither read nor written.
     */
    public fun gemmt(
        n: Int,
        k: Int,
        alpha: Double,
        a: DoubleArray,
        transposeA: Boolean,
        b: DoubleArray,
        transposeB: Boolean,
        beta: Double,
        c: DoubleArray,
        lower: Boolean = true,
        aOffset: Int = 0,
        lda: Int = if (transposeA) k else n,
        bOffset: Int = 0,
        ldb: Int = if (transposeB) n else k,
        cOffset: Int = 0,
        ldc: Int = n,
    ): Unit = multiplyDenseMatrices(
        n, n, k, alpha, a, aOffset, lda, transposeA, b, bOffset, ldb, transposeB, beta, c, cOffset, ldc, lower,
    )

    /**
     * `C = alpha * A * B + beta * C`, or `C = alpha * B * A + beta * C` when [right] (BLAS `dsymm`),
     * with `B` and `C` of shape `m x n`. Only the [lower] or upper triangle of symmetric [a] is read.
     */
    public fun symm(
        m: Int,
        n: Int,
        alpha: Double,
        a: DoubleArray,
        b: DoubleArray,
        beta: Double,
        c: DoubleArray,
        lower: Boolean = true,
        right: Boolean = false,
        aOffset: Int = 0,
        lda: Int = if (right) n else m,
        bOffset: Int = 0,
        ldb: Int = m,
        cOffset: Int = 0,
        ldc: Int = m,
    ): Unit = multiplySymmetricMatrices(
        m, n, alpha, a, aOffset, lda, b, bOffset, ldb, beta, c, cOffset, ldc, lower, right,
    )

    /**
     * `C = alpha * A * Aᵀ + beta * C`, or `alpha * Aᵀ * A + beta * C` when [transpose] (BLAS `dsyrk`).
     * [c] is `n x n`; [a] is `n x k` (or `k x n` when [transpose]). Only the selected triangle is written.
     */
    public fun syrk(
        n: Int,
        k: Int,
        alpha: Double,
        a: DoubleArray,
        transpose: Boolean,
        beta: Double,
        c: DoubleArray,
        lower: Boolean = true,
        aOffset: Int = 0,
        lda: Int = if (transpose) k else n,
        cOffset: Int = 0,
        ldc: Int = n,
    ): Unit = updateSymmetricRankK(n, k, alpha, a, aOffset, lda, transpose, beta, c, cOffset, ldc, lower)

    /**
     * `C = alpha * (op(A) * op(B)ᵀ + op(B) * op(A)ᵀ) + beta * C` (BLAS `dsyr2k`) in the selected triangle
     * of `n x n` [c]. Both [a] and [b] are `n x k` (or `k x n` when [transpose]).
     */
    public fun syr2k(
        n: Int,
        k: Int,
        alpha: Double,
        a: DoubleArray,
        b: DoubleArray,
        transpose: Boolean,
        beta: Double,
        c: DoubleArray,
        lower: Boolean = true,
        aOffset: Int = 0,
        lda: Int = if (transpose) k else n,
        bOffset: Int = 0,
        ldb: Int = if (transpose) k else n,
        cOffset: Int = 0,
        ldc: Int = n,
    ): Unit = updateSymmetricRankTwoK(
        n, k, alpha, a, aOffset, lda, b, bOffset, ldb, transpose, beta, c, cOffset, ldc, lower,
    )

    /**
     * `B = alpha * op(A)⁻¹ * B` in place, or `B = alpha * B * op(A)⁻¹` when [right] (BLAS `dtrsm`),
     * where [b] has shape `m x n` and triangular [a] has order `n` (when [right]) or `m` (when left).
     * No singularity check is performed.
     */
    public fun trsm(
        m: Int,
        n: Int,
        a: DoubleArray,
        b: DoubleArray,
        lower: Boolean,
        transpose: Boolean = false,
        unitDiag: Boolean = false,
        right: Boolean = false,
        alpha: Double = 1.0,
        aOffset: Int = 0,
        lda: Int = if (right) n else m,
        bOffset: Int = 0,
        ldb: Int = m,
    ): Unit = applyDenseTriangularMatrix(
        m, n, a, aOffset, lda, b, bOffset, ldb, lower, transpose, unitDiag, right, alpha, solve = true,
    )

    /** `B = alpha * op(A) * B`, or `B = alpha * B * op(A)` when [right] (BLAS `dtrmm`), counterpart of [trsm]. */
    public fun trmm(
        m: Int,
        n: Int,
        a: DoubleArray,
        b: DoubleArray,
        lower: Boolean,
        transpose: Boolean = false,
        unitDiag: Boolean = false,
        right: Boolean = false,
        alpha: Double = 1.0,
        aOffset: Int = 0,
        lda: Int = if (right) n else m,
        bOffset: Int = 0,
        ldb: Int = m,
    ): Unit = applyDenseTriangularMatrix(
        m, n, a, aOffset, lda, b, bOffset, ldb, lower, transpose, unitDiag, right, alpha, solve = false,
    )
}

/**
 * The shared BLAS engine used by libraries targeting this Koblas instance.
 *
 * Initialized from `koblas.engine` on JVM, then `KOBLAS_ENGINE`, or else the owned kernels under the
 * platform's measured cutoffs. A host library is looked up only when a setting names one or asks for `auto`.
 * Applications may assign an engine during startup, before libraries use Koblas or concurrent work begins.
 * Callers own startup order and safe publication; reads and writes are unsynchronized.
 *
 * The initial default is constructed before an assignment, so launch settings must be valid even when
 * overridden programmatically.
 *
 * On JDK 25+ with the Vector API module enabled, constructing the owned default initializes the
 * Vector API once per process, even if a later call never reaches a SIMD kernel. A launch setting such as
 * `scalar` avoids that; an assignment happens after the default has been constructed.
 */
@get:kotlin.jvm.JvmName("getDefault")
@set:kotlin.jvm.JvmName("setDefault")
public var koblas: KoblasEngine = engineFromSetting(platformEngineSetting())
