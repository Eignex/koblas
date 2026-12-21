@file:kotlin.jvm.JvmName("Koblas")
@file:Suppress("TooManyFunctions", "LongParameterList", "VariableNaming", "FunctionParameterNaming", "MaxLineLength")

package com.eignex.koblas

import com.eignex.koblas.internal.engine.*
import com.eignex.koblas.internal.engine.EngineImplementation.*
import com.eignex.koblas.internal.host.HostBlas
import com.eignex.koblas.internal.kernels.*
import com.eignex.koblas.internal.kernels.scalar.ScalarVectorKernels
import com.eignex.koblas.internal.scheduling.*
import com.eignex.koblas.internal.storage.*

/**
 * Dense Levels 1-3 BLAS over primitive [DoubleArray] windows through one immutable engine.
 *
 * The portable engine runs the shared schedule over its own kernels; the default [koblas] engine routes
 * between owned kernels by measured cutoffs; an automatic engine also uses one optional host library above
 * its cutoffs and otherwise runs the same schedule over its owned kernels; a named vendor engine from
 * [KoblasEngine.vendor] uses portable coverage for routines its library does not export. [koblas] selects
 * the owned engine unless startup configuration overrides it.
 *
 * Matrices are column-major. Entry `A(i, j)` lives at `offset + i + j * lda`, where the leading dimension
 * `lda` is the stride between columns in elements. Transpose flags let callers use the original storage.
 * Vector entry `i` lives at `offset + i * stride`. The offset addresses the first logical entry even
 * when the stride is negative.
 *
 * Routines validate windows before writing and throw [IllegalArgumentException] for invalid dimensions,
 * leading dimensions, zero vector strides, or out-of-bounds windows.
 *
 * Following standard BLAS conventions, mutable destinations must not overlap input windows in [axpy] or
 * Level 2 and Level 3 routines, and callers must stage partial overlaps for [rot] and [swap]. [copy]
 * handles overlapping windows safely. Concurrent calls may share read-only inputs; each destination must
 * be disjoint from all windows used by other concurrent calls.
 *
 * Routines preserve BLAS no-read rules. Rounding, reduction order and unspecified exceptional results
 * depend on the selected engine.
 */
public class KoblasEngine internal constructor(
    /** Implementation identifier for diagnostics. */
    public val name: String,
    internal val roles: KernelSet? = ScalarKernelSet,
    internal val host: HostBlas? = null,
    tuning: EngineTuning? = null,
) {
    /** Bound host library vendor, or null when no host library is bound. */
    public val vendor: Vendor? get() = host?.vendor

    private val hostTuning: EngineTuning? = if (host != null) tuning else null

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

    internal fun vectorProviderFor(
        operation: EngineImplementation,
        length: Int,
        contiguous: Boolean = true,
    ): VectorKernels = vectorDispatch?.providerFor(operation, length, contiguous) ?: vectors

    private inline fun hostForCall(
        operation: EngineImplementation,
        rows: Int,
        columns: Int,
        depth: Int,
        borrowed: () -> Boolean,
    ): HostBlas? {
        val h = host
        if (h != null && operation in h.implementations) {
            val t = hostTuning
            if (t == null || t.hostEligible(operation, rows, columns, depth, borrowed())) return h
        }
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
            (hostTuning?.hostEligible(operation, rows, columns, depth, borrowed) != false)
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
        return provider.takeIf { operation in it.implementations }?.name
    }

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

        /** Opens exactly [vendor] for internal tests and benchmarks; null if unavailable. */
        internal fun exactVendor(vendor: Vendor): KoblasEngine? = exactVendorEngine(vendor)

        /** Owned kernels under the platform's measured cutoffs, with no host library lookup. */
        @get:kotlin.jvm.JvmStatic
        public val owned: KoblasEngine get() = ownedEngine

        /** Owned kernels plus the first available compatible host library above its cutoffs. */
        @get:kotlin.jvm.JvmStatic
        public val auto: KoblasEngine get() = autoEngine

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

    /** Contiguous dot product over the first [n] entries of [x] and [y]. */
    public fun dot(n: Int, x: DoubleArray, y: DoubleArray): Double {
        requireContiguousVector(x.size, n, "dot x")
        requireContiguousVector(y.size, n, "dot y")
        return vectors.dot(x, 0, y, 0, n, 1, 1)
    }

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

    /** Copies the first [n] entries from [x] into [y]. */
    public fun copy(n: Int, x: DoubleArray, y: DoubleArray) {
        requireContiguousVector(x.size, n, "copy x")
        requireContiguousVector(y.size, n, "copy y")
        if (n == 0 || x === y) return
        vectors.copy(x, 0, y, 0, n, 1, 1)
    }

    /** Copies [n] entries from [x] into [y], handling overlapping windows safely. */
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
        if (xStride == 1 && yStride == 1 && vectorProviderFor(Copy, n, true) === ScalarVectorKernels) {
            x.copyInto(y, yOffset, xOffset, xOffset + n)
            return
        }
        if (windowsOverlap(x, xOffset, n, xStride, y, yOffset, n, yStride)) {
            val snapshot = if (xStride == 1) {
                x.copyOfRange(xOffset, xOffset + n)
            } else {
                DoubleArray(n) { x[xOffset + it * xStride] }
            }
            vectors.copy(snapshot, 0, y, yOffset, n, 1, yStride)
        } else {
            vectors.copy(x, xOffset, y, yOffset, n, xStride, yStride)
        }
    }

    /** Adds `alpha * x` into [y] over the first [n] entries; zero [alpha] reads no entries. */
    public fun axpy(n: Int, alpha: Double, x: DoubleArray, y: DoubleArray) {
        requireContiguousVector(x.size, n, "axpy x")
        requireContiguousVector(y.size, n, "axpy y")
        if (alpha == 0.0 || n == 0) return
        vectors.axpy(y, 0, alpha, x, 0, n, 1, 1)
    }

    /** Adds `alpha * x` into [y] over [n] entries; zero [alpha] reads no entries. [y] must not partially overlap [x]. */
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
        vectors.axpy(y, yOffset, alpha, x, xOffset, n, yStride, xStride)
    }

    /** Scales the first [n] entries of [x] in place by [alpha]. */
    public fun scale(n: Int, alpha: Double, x: DoubleArray) {
        requireContiguousVector(x.size, n, "scale x")
        if (alpha == 1.0 || n == 0) return
        vectors.scale(x, 0, alpha, n, 1)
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

    /** Rescaled Euclidean norm over the first [n] entries, or zero when empty. */
    public fun nrm2(n: Int, x: DoubleArray): Double {
        requireContiguousVector(x.size, n, "nrm2 x")
        return vectors.nrm2(x, 0, n, 1)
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

    /** Sum of absolute values over the first [n] entries, or zero when empty. */
    public fun asum(n: Int, x: DoubleArray): Double {
        requireContiguousVector(x.size, n, "asum x")
        return vectors.asum(x, 0, n, 1)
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

    /** Logical index in `0 until n` of a maximum-magnitude entry, or `-1` when empty. Ties and NaNs follow the selected kernel. */
    public fun iamax(n: Int, x: DoubleArray): Int {
        requireContiguousVector(x.size, n, "iamax x")
        return vectors.iamax(x, 0, n, 1)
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

    /** Plane rotation `(c, s, -s, c)` over the first [n] entries of [x] and [y]. */
    public fun rot(n: Int, x: DoubleArray, y: DoubleArray, c: Double, s: Double) {
        requireContiguousVector(x.size, n, "rot x")
        requireContiguousVector(y.size, n, "rot y")
        vectors.rot(x, 0, y, 0, n, c, s, 1, 1)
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

    /** Exchanges the first [n] entries between [x] and [y]. */
    public fun swap(n: Int, x: DoubleArray, y: DoubleArray) {
        requireContiguousVector(x.size, n, "swap x")
        requireContiguousVector(y.size, n, "swap y")
        vectors.swap(x, 0, y, 0, n, 1, 1)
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

    /** `y = alpha * A * x + beta * y` for compact column-major `m x n` [a]. */
    public fun gemv(m: Int, n: Int, alpha: Double, a: DoubleArray, x: DoubleArray, beta: Double, y: DoubleArray) {
        gemv(m, n, alpha, a, x, beta, y, false, 0, m, 0, 1, 0, 1)
    }

    /**
     * `y = alpha * op(A) * x + beta * y` for `A` of shape `m x n` (column-major).
     * A zero [alpha] reads neither matrix nor input vector, and a zero [beta] overwrites [y] without reading it.
     * [transpose] selects `Aᵀ`. [y] must not overlap [a] or [x].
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
    ) {
        val xSize = if (transpose) m else n
        val ySize = if (transpose) n else m
        requireMatrixWindow(a.size, aOffset, m, n, lda, "gemv A")
        requireVectorWindow(x.size, xOffset, xSize, xStride, "gemv x")
        requireVectorWindow(y.size, yOffset, ySize, yStride, "gemv y")
        val routed = hostForCall(if (transpose) GemvTransposed else Gemv, m, n, 1) {
            !isWholeMatrix(a, aOffset, m, n, lda)
        }
        if (ySize == 0) return
        if (alpha == 0.0 || xSize == 0) {
            applyBeta(y, yOffset, ySize, beta, yStride)
            return
        }
        if (routed != null) {
            routed.cblasGemv(alpha, a, aOffset, m, n, lda, transpose, x, xOffset, xStride, beta, y, yOffset, yStride)
        } else {
            requireNotNull(roles).scheduleGemv(
                alpha, a, aOffset, lda, m, n, x, xOffset, xStride, beta, y, yOffset, yStride, transpose,
            )
        }
    }

    /** `y = alpha * A * x + beta * y` for symmetric lower-stored `n x n` [a]. */
    public fun symv(n: Int, alpha: Double, a: DoubleArray, x: DoubleArray, beta: Double, y: DoubleArray) {
        symv(n, alpha, a, x, beta, y, true, 0, n, 0, 1, 0, 1)
    }

    /**
     * `y = alpha * A * x + beta * y` for symmetric `n x n` [a], reading only the [lower] or upper triangle.
     * A zero [alpha] reads neither matrix nor input vector, and a zero [beta] overwrites [y] without reading it.
     * [y] must not overlap [a] or [x].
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
    ) {
        requireMatrixWindow(a.size, aOffset, n, n, lda, "symv A")
        requireVectorWindow(x.size, xOffset, n, xStride, "symv x")
        requireVectorWindow(y.size, yOffset, n, yStride, "symv y")
        val routed = hostForCall(Symv, n, n, 1) { !isWholeMatrix(a, aOffset, n, n, lda) }
        if (n == 0) return
        if (alpha == 0.0) {
            applyBeta(y, yOffset, n, beta, yStride)
            return
        }
        if (routed != null) {
            routed.cblasSymv(alpha, a, aOffset, n, lda, lower, x, xOffset, xStride, beta, y, yOffset, yStride)
        } else {
            requireNotNull(roles).scheduleSymv(
                alpha, a, aOffset, lda, n, x, xOffset, xStride, beta, y, yOffset, yStride, lower,
            )
        }
    }

    /** Adds `alpha * x * yᵀ` to compact `m x n` matrix [a]. */
    public fun ger(m: Int, n: Int, alpha: Double, x: DoubleArray, y: DoubleArray, a: DoubleArray) {
        ger(m, n, alpha, x, y, a, 0, 1, 0, 1, 0, m)
    }

    /** Adds `alpha * x * yᵀ` to `m x n` matrix [a]. [a] must not overlap [x] or [y]. */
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
    ) {
        requireMatrixWindow(a.size, aOffset, m, n, lda, "ger A")
        requireVectorWindow(x.size, xOffset, m, xStride, "ger x")
        requireVectorWindow(y.size, yOffset, n, yStride, "ger y")
        val routed = hostForCall(Ger, m, n, 1) { !isWholeMatrix(a, aOffset, m, n, lda) }
        if (alpha == 0.0 || m == 0 || n == 0) return
        if (routed != null) {
            routed.cblasGer(alpha, x, xOffset, xStride, y, yOffset, yStride, a, aOffset, m, n, lda)
        } else {
            requireNotNull(roles).scheduleGer(alpha, x, xOffset, xStride, y, yOffset, yStride, a, aOffset, lda, m, n)
        }
    }

    /** Adds `alpha * x * xᵀ` to the lower triangle of compact `n x n` [a]. */
    public fun syr(n: Int, alpha: Double, x: DoubleArray, a: DoubleArray) {
        syr(n, alpha, x, a, true, 0, 1, 0, n)
    }

    /** Adds `alpha * x * xᵀ` to the selected triangle of `n x n` [a]. [a] must not overlap [x]. */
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
    ) {
        requireMatrixWindow(a.size, aOffset, n, n, lda, "syr A")
        requireVectorWindow(x.size, xOffset, n, xStride, "syr x")
        val routed = hostForCall(Syr, n, n, 1) { !isWholeMatrix(a, aOffset, n, n, lda) }
        if (alpha == 0.0 || n == 0) return
        if (routed != null) {
            routed.cblasSyr(alpha, x, xOffset, xStride, a, aOffset, n, lda, lower)
        } else {
            requireNotNull(roles).scheduleSyr(alpha, x, xOffset, xStride, a, aOffset, lda, n, lower)
        }
    }

    /** Adds `alpha * (x * yᵀ + y * xᵀ)` to the lower triangle of compact `n x n` [a]. */
    public fun syr2(n: Int, alpha: Double, x: DoubleArray, y: DoubleArray, a: DoubleArray) {
        syr2(n, alpha, x, y, a, true, 0, 1, 0, 1, 0, n)
    }

    /** Adds `alpha * (x * yᵀ + y * xᵀ)` to the selected triangle of `n x n` [a]. [a] must not overlap [x] or [y]. */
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
    ) {
        requireMatrixWindow(a.size, aOffset, n, n, lda, "syr2 A")
        requireVectorWindow(x.size, xOffset, n, xStride, "syr2 x")
        requireVectorWindow(y.size, yOffset, n, yStride, "syr2 y")
        val routed = hostForCall(Syr2, n, n, 1) { !isWholeMatrix(a, aOffset, n, n, lda) }
        if (alpha == 0.0 || n == 0) return
        if (routed != null) {
            routed.cblasSyr2(alpha, x, xOffset, xStride, y, yOffset, yStride, a, aOffset, n, lda, lower)
        } else {
            requireNotNull(roles).scheduleSyr2(
                alpha, x, xOffset, xStride, y, yOffset, yStride, a, aOffset, lda, n, lower,
            )
        }
    }

    /** Solves `A * x = b` in place using the selected triangle of compact `n x n` [a]. */
    public fun trsv(n: Int, a: DoubleArray, x: DoubleArray, lower: Boolean) {
        applyTriangularVector(n, a, 0, n, x, 0, 1, lower, transpose = false, unitDiag = false, solve = true)
    }

    /**
     * Solves `op(A) * x = b` in place using the selected triangle of `n x n` [a].
     * [transpose] transposes it and [unitDiag] assumes a unit diagonal. [x] must not overlap [a].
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
    ) {
        applyTriangularVector(n, a, aOffset, lda, x, xOffset, xStride, lower, transpose, unitDiag, solve = true)
    }

    /** Multiplies `x = A * x` in place using the selected triangle of compact `n x n` [a]. */
    public fun trmv(n: Int, a: DoubleArray, x: DoubleArray, lower: Boolean) {
        applyTriangularVector(n, a, 0, n, x, 0, 1, lower, transpose = false, unitDiag = false, solve = false)
    }

    /**
     * Multiplies `x = op(A) * x` in place using the selected triangle of `n x n` [a].
     * [transpose] transposes it and [unitDiag] assumes a unit diagonal. [x] must not overlap [a].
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
    ) {
        applyTriangularVector(n, a, aOffset, lda, x, xOffset, xStride, lower, transpose, unitDiag, solve = false)
    }

    private fun applyTriangularVector(
        n: Int,
        a: DoubleArray,
        aOffset: Int,
        lda: Int,
        x: DoubleArray,
        xOffset: Int,
        xStride: Int,
        lower: Boolean,
        transpose: Boolean,
        unitDiag: Boolean,
        solve: Boolean,
    ) {
        requireMatrixWindow(a.size, aOffset, n, n, lda, if (solve) "trsv A" else "trmv A")
        requireVectorWindow(x.size, xOffset, n, xStride, if (solve) "trsv x" else "trmv x")
        val operation = when {
            solve && transpose -> TrsvTransposed
            solve -> Trsv
            transpose -> TrmvTransposed
            else -> Trmv
        }
        val routed = hostForCall(operation, n, n, 1) { !isWholeMatrix(a, aOffset, n, n, lda) }
        if (n == 0) return
        if (routed != null) {
            routed.cblasTriangularVector(
                if (solve) Trsv else Trmv, a, aOffset, n, lda, lower, unitDiag, transpose, x, xOffset, xStride,
            )
        } else {
            requireNotNull(roles).scheduleTriangularVector(
                a, aOffset, lda, n, x, xOffset, xStride, lower, transpose, unitDiag, solve,
            )
        }
    }

    // Level 3: matrix-matrix operations.

    /** `C = alpha * op(A) * op(B) + beta * C` for compact column-major operands. */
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
    ) {
        multiplyDenseMatrices(
            m, n, k, alpha, a, 0, if (transposeA) k else m, transposeA,
            b, 0, if (transposeB) n else k, transposeB, beta, c, 0, m, lower = null,
        )
    }

    /**
     * `C = alpha * op(A) * op(B) + beta * C` (BLAS `dgemm`), with logical shapes `op(A): m x k`,
     * `op(B): k x n`, `C: m x n`.
     *
     * [c] must not overlap [a] or [b]. A zero [alpha] or empty [k] scales [c] without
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
    ) {
        multiplyDenseMatrices(
            m, n, k, alpha, a, aOffset, lda, transposeA, b, bOffset, ldb, transposeB, beta, c, cOffset, ldc, null,
        )
    }

    /** `C = alpha * op(A) * op(B) + beta * C` in the lower triangle of compact `n x n` [c]. */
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
    ) {
        multiplyDenseMatrices(
            n, n, k, alpha, a, 0, if (transposeA) k else n, transposeA,
            b, 0, if (transposeB) n else k, transposeB, beta, c, 0, n, lower = true,
        )
    }

    /**
     * `C = alpha * op(A) * op(B) + beta * C` in only the selected triangle of `n x n` [c] (Netlib `GEMMTR`).
     * `op(A)` is `n x k`, `op(B)` is `k x n`. The opposite triangle is neither read nor written.
     * [c] must not overlap [a] or [b].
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
    ) {
        multiplyDenseMatrices(
            n, n, k, alpha, a, aOffset, lda, transposeA, b, bOffset, ldb, transposeB, beta, c, cOffset, ldc, lower,
        )
    }

    private fun multiplyDenseMatrices(
        m: Int,
        n: Int,
        k: Int,
        alpha: Double,
        a: DoubleArray,
        aOffset: Int,
        lda: Int,
        transposeA: Boolean,
        b: DoubleArray,
        bOffset: Int,
        ldb: Int,
        transposeB: Boolean,
        beta: Double,
        c: DoubleArray,
        cOffset: Int,
        ldc: Int,
        lower: Boolean?,
    ) {
        val aRows = if (transposeA) k else m
        val aCols = if (transposeA) m else k
        val bRows = if (transposeB) n else k
        val bCols = if (transposeB) k else n
        requireMatrixWindow(a.size, aOffset, aRows, aCols, lda, if (lower == null) "gemm A" else "gemmt A")
        requireMatrixWindow(b.size, bOffset, bRows, bCols, ldb, if (lower == null) "gemm B" else "gemmt B")
        requireMatrixWindow(c.size, cOffset, m, n, ldc, if (lower == null) "gemm C" else "gemmt C")
        val routed = hostForCall(if (lower == null) Gemm else Gemmt, m, n, k) {
            !isWholeMatrix(a, aOffset, aRows, aCols, lda) ||
                !isWholeMatrix(b, bOffset, bRows, bCols, ldb) ||
                !isWholeMatrix(c, cOffset, m, n, ldc)
        }
        if (m == 0 || n == 0) return
        if (alpha == 0.0 || k == 0) {
            scaleRegion(c, cOffset, m, n, ldc, beta, lower)
            return
        }
        if (routed != null) {
            routed.cblasGemm(
                alpha, a, aOffset, lda, transposeA, b, bOffset, ldb, transposeB, beta, c, cOffset, m, n, k, ldc, lower,
            )
        } else {
            requireNotNull(roles).scheduleGemm(
                alpha, a, aOffset, lda, transposeA, b, bOffset, ldb, transposeB, k, beta, c, cOffset, ldc, m, n,
                lower = lower,
            )
        }
    }

    /** `C = alpha * A * B + beta * C` for compact symmetric lower-stored [a] and `m x n` [b], [c]. */
    public fun symm(m: Int, n: Int, alpha: Double, a: DoubleArray, b: DoubleArray, beta: Double, c: DoubleArray) {
        symm(m, n, alpha, a, b, beta, c, true, false, 0, m, 0, m, 0, m)
    }

    /**
     * `C = alpha * A * B + beta * C`, or `C = alpha * B * A + beta * C` when [right] (BLAS `dsymm`),
     * with `B` and `C` of shape `m x n`. Only the [lower] or upper triangle of symmetric [a] is read.
     * [c] must not overlap [a] or [b].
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
    ) {
        val order = if (right) n else m
        requireMatrixWindow(a.size, aOffset, order, order, lda, "symm A")
        requireMatrixWindow(b.size, bOffset, m, n, ldb, "symm B")
        requireMatrixWindow(c.size, cOffset, m, n, ldc, "symm C")
        val routed = hostForCall(Symm, m, n, order) {
            !isWholeMatrix(a, aOffset, order, order, lda) ||
                !isWholeMatrix(b, bOffset, m, n, ldb) ||
                !isWholeMatrix(c, cOffset, m, n, ldc)
        }
        if (m == 0 || n == 0) return
        if (alpha == 0.0 || order == 0) {
            scaleRegion(c, cOffset, m, n, ldc, beta)
            return
        }
        if (routed != null) {
            routed.cblasSymm(alpha, a, aOffset, lda, lower, b, bOffset, ldb, beta, c, cOffset, m, n, ldc, right)
        } else {
            requireNotNull(roles).scheduleSymm(
                alpha, a, aOffset, lda, order, b, bOffset, ldb, beta, c, cOffset, ldc, m, n, lower, right,
            )
        }
    }

    /** `C = alpha * op(A) * op(A)ᵀ + beta * C` in the lower triangle of compact `n x n` [c]. */
    public fun syrk(
        n: Int,
        k: Int,
        alpha: Double,
        a: DoubleArray,
        transpose: Boolean,
        beta: Double,
        c: DoubleArray,
    ) {
        syrk(n, k, alpha, a, transpose, beta, c, true, 0, if (transpose) k else n, 0, n)
    }

    /**
     * `C = alpha * A * Aᵀ + beta * C`, or `alpha * Aᵀ * A + beta * C` when [transpose] (BLAS `dsyrk`).
     * [c] is `n x n`; [a] is `n x k` (or `k x n` when [transpose]). Only the selected triangle is written.
     * [c] must not overlap [a].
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
    ) {
        val aRows = if (transpose) k else n
        val aCols = if (transpose) n else k
        requireMatrixWindow(a.size, aOffset, aRows, aCols, lda, "syrk A")
        requireMatrixWindow(c.size, cOffset, n, n, ldc, "syrk C")
        val routed = hostForCall(Syrk, n, n, k) {
            !isWholeMatrix(a, aOffset, aRows, aCols, lda) || !isWholeMatrix(c, cOffset, n, n, ldc)
        }
        if (n == 0) return
        if (alpha == 0.0 || k == 0) {
            scaleRegion(c, cOffset, n, n, ldc, beta, lower)
            return
        }
        if (routed != null) {
            routed.cblasSyrk(alpha, a, aOffset, lda, transpose, beta, c, cOffset, n, k, ldc, lower)
        } else {
            requireNotNull(roles).scheduleSyrk(alpha, a, aOffset, lda, transpose, k, beta, c, cOffset, ldc, n, n, lower)
        }
    }

    /** `C = alpha * (op(A) * op(B)ᵀ + op(B) * op(A)ᵀ) + beta * C` in the lower triangle of compact `n x n` [c]. */
    public fun syr2k(
        n: Int,
        k: Int,
        alpha: Double,
        a: DoubleArray,
        b: DoubleArray,
        transpose: Boolean,
        beta: Double,
        c: DoubleArray,
    ) {
        val ld = if (transpose) k else n
        syr2k(n, k, alpha, a, b, transpose, beta, c, true, 0, ld, 0, ld, 0, n)
    }

    /**
     * `C = alpha * (op(A) * op(B)ᵀ + op(B) * op(A)ᵀ) + beta * C` (BLAS `dsyr2k`) in the selected triangle
     * of `n x n` [c]. Both [a] and [b] are `n x k` (or `k x n` when [transpose]). [c] must not overlap [a] or [b].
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
    ) {
        val aRows = if (transpose) k else n
        val aCols = if (transpose) n else k
        requireMatrixWindow(a.size, aOffset, aRows, aCols, lda, "syr2k A")
        requireMatrixWindow(b.size, bOffset, aRows, aCols, ldb, "syr2k B")
        requireMatrixWindow(c.size, cOffset, n, n, ldc, "syr2k C")
        val routed = hostForCall(Syr2k, n, n, k) {
            !isWholeMatrix(a, aOffset, aRows, aCols, lda) ||
                !isWholeMatrix(b, bOffset, aRows, aCols, ldb) ||
                !isWholeMatrix(c, cOffset, n, n, ldc)
        }
        if (n == 0) return
        if (alpha == 0.0 || k == 0) {
            scaleRegion(c, cOffset, n, n, ldc, beta, lower)
            return
        }
        if (routed != null) {
            routed.cblasSyr2k(alpha, a, aOffset, lda, b, bOffset, ldb, transpose, beta, c, cOffset, n, k, ldc, lower)
        } else {
            requireNotNull(roles).scheduleSyr2k(
                alpha, a, aOffset, lda, b, bOffset, ldb, transpose, k, beta, c, cOffset, ldc, n, n, lower,
            )
        }
    }

    /** `B = A⁻¹ * B` in place for compact triangular [a] and `m x n` [b]. */
    public fun trsm(m: Int, n: Int, a: DoubleArray, b: DoubleArray, lower: Boolean) {
        applyTriangularMatrix(
            m, n, a, 0, m, b, 0, m, lower, transpose = false, unitDiag = false, right = false, alpha = 1.0,
            solve = true,
        )
    }

    /**
     * `B = alpha * op(A)⁻¹ * B` in place, or `B = alpha * B * op(A)⁻¹` when [right] (BLAS `dtrsm`),
     * where [b] has shape `m x n` and triangular [a] has order `n` (when [right]) or `m` (when left).
     * [b] must not overlap [a]. No singularity check is performed.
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
    ) {
        applyTriangularMatrix(
            m, n, a, aOffset, lda, b, bOffset, ldb, lower, transpose, unitDiag, right, alpha, solve = true,
        )
    }

    /** `B = A * B` in place for compact triangular [a] and `m x n` [b]. */
    public fun trmm(m: Int, n: Int, a: DoubleArray, b: DoubleArray, lower: Boolean) {
        applyTriangularMatrix(
            m, n, a, 0, m, b, 0, m, lower, transpose = false, unitDiag = false, right = false, alpha = 1.0,
            solve = false,
        )
    }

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
    ) {
        applyTriangularMatrix(
            m, n, a, aOffset, lda, b, bOffset, ldb, lower, transpose, unitDiag, right, alpha, solve = false,
        )
    }

    private fun applyTriangularMatrix(
        m: Int,
        n: Int,
        a: DoubleArray,
        aOffset: Int,
        lda: Int,
        b: DoubleArray,
        bOffset: Int,
        ldb: Int,
        lower: Boolean,
        transpose: Boolean,
        unitDiag: Boolean,
        right: Boolean,
        alpha: Double,
        solve: Boolean,
    ) {
        val order = if (right) n else m
        requireMatrixWindow(a.size, aOffset, order, order, lda, if (solve) "trsm A" else "trmm A")
        requireMatrixWindow(b.size, bOffset, m, n, ldb, if (solve) "trsm B" else "trmm B")
        val operation = if (solve) Trsm else Trmm
        val routed = hostForCall(operation, m, n, order) {
            !isWholeMatrix(a, aOffset, order, order, lda) || !isWholeMatrix(b, bOffset, m, n, ldb)
        }
        if (alpha == 0.0) {
            scaleRegion(b, bOffset, m, n, ldb, 0.0)
            return
        }
        if (m == 0 || n == 0) return
        if (routed != null) {
            routed.cblasTriangularMatrix(
                operation, alpha, a, aOffset, lda, lower, unitDiag, transpose, b, bOffset, m, n, ldb, right,
            )
        } else {
            requireNotNull(roles).scheduleTriangularMatrix(
                alpha, a, aOffset, lda, order, lower, unitDiag, transpose, b, bOffset, ldb, m, n, right, solve,
            )
        }
    }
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
