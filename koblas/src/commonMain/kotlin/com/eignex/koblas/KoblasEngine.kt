@file:kotlin.jvm.JvmName("Koblas")
@file:kotlin.jvm.JvmMultifileClass
@file:Suppress("TooManyFunctions", "LongParameterList", "VariableNaming", "FunctionParameterNaming", "MaxLineLength")

package com.eignex.koblas

import com.eignex.koblas.internal.engine.*
import com.eignex.koblas.internal.kernels.*
import com.eignex.koblas.internal.operations.*
import com.eignex.koblas.internal.storage.*
import com.eignex.koblas.internal.storage.dense.*

/**
 * Dense and sparse BLAS through one immutable engine.
 *
 * BLAS routines are typed members. The portable engine runs the shared schedule over its own kernels; the
 * default [koblas] engine routes between owned kernels by measured cutoffs; an automatic engine also uses one
 * optional host library above its cutoffs and otherwise runs the same schedule over its owned kernels; a
 * named vendor engine from [KoblasEngine.vendor] uses portable coverage for routines its library does not
 * export. [KoblasEngine.exactVendor] exposes only the vendor for comparisons. [koblas] selects the owned
 * engine unless startup configuration overrides it.
 *
 * Operands are typed containers; dense views retain their offsets and strides. Routines validate logical
 * dimensions and preserve BLAS no-read rules. Copies, AXPY and matrix operations stage destructive aliases,
 * borrowing from a [Scratch] when one is given. Rotations and swaps have their own overlap requirements.
 * Primitive array windows stay internal. Rounding, reduction order and unspecified
 * exceptional results belong to the selected arithmetic.
 */
public interface KoblasEngine {

    /** Engine selection for startup configuration, tests and comparisons. */
    public companion object {
        /**
         * Selects the same engine as the `koblas.engine` property or `KOBLAS_ENGINE` environment setting.
         * Accepts owned, auto, scalar, simd or a [Vendor.vendorName], ignoring case and surrounding whitespace.
         * Owned is the default: the owned kernels under the platform's measured cutoffs, without a host
         * library. Auto adds the first available compatible vendor above its cutoffs.
         * Assign the result to [koblas] during ordered startup to configure convenience operations.
         *
         * @throws IllegalArgumentException for an unknown name.
         * @throws IllegalStateException when the requested engine is unavailable.
         */
        @kotlin.jvm.JvmStatic
        public fun select(setting: String): KoblasEngine = when (setting.trim().lowercase()) {
            "scalar" -> scalar
            "simd" -> checkNotNull(simd) { "Koblas engine 'simd' is unavailable; enable the JVM Vector API module" }
            else -> engineFromSetting(setting).asEngine()
        }

        /** Opens [vendor] with portable coverage, just as selecting its name through [select]; null if unavailable. */
        @kotlin.jvm.JvmStatic
        public fun vendor(vendor: Vendor): KoblasEngine? = configuredVendorEngine(vendor)?.asEngine()

        /** Opens exactly [vendor] for tests and comparisons; null if unavailable. Missing operations remain unsupported. */
        @kotlin.jvm.JvmStatic
        public fun exactVendor(vendor: Vendor): KoblasEngine? = vendorEngine(vendor)?.asEngine()

        /** Portable Kotlin across all three levels. */
        @get:kotlin.jvm.JvmStatic
        public val scalar: KoblasEngine get() = scalarPublicEngine

        /**
         * Every JVM Vector API kernel this library owns, or null when the module is unavailable.
         *
         * On the JVM, [koblas] retains these kernels when available, alongside its selected host library.
         * A window too short or too strided for a vector body runs a portable fallback.
         */
        @get:kotlin.jvm.JvmStatic
        public val simd: KoblasEngine? get() = simdPublicEngine
    }

    // Engine identity and provenance.

    /** Implementation identifier for diagnostics. */
    public val name: String

    /** Stable provider identifier for diagnostics and internal routing. */
    public val id: String get() = vendor?.vendorName?.lowercase() ?: name

    /** Callbacks supplied by this provider. Shared matrix schedules select arithmetic directly from leaf [providers]. */
    public val implementations: Set<EngineImplementation> get() = emptySet()

    /** Library provenance, when applicable. */
    public val vendor: Vendor? get() = null

    /** Resolved host library, when applicable. */
    public val libraryPath: String get() = ""

    /** Host library version, when applicable. */
    public val version: String get() = ""

    /** Evidence for the host library's compute thread count. */
    public val threadEvidence: ThreadEvidence get() = ThreadEvidence.Unconfirmed

    /** Kernel providers and the selected host library, including capabilities and host provenance. */
    public val providers: List<KoblasEngine> get() = listOf(this)

    // Typed vector and matrix operations.

    /** Dot product of equally sized vectors; sparse operands evaluate only stored positions. */
    public fun dot(a: DenseVector, b: DenseVector): Double = dotVectorStorage(a, b)

    /** Copies [a] into equally sized [b], preserving sparse source structure and staging destructive aliases. */
    public fun copy(a: DenseVector, b: DenseVector): Unit = copyIntoVector(a, b)

    /** Adds `alpha * x` into equally sized [y]; zero [alpha] reads no entries and aliases are staged. */
    public fun axpy(alpha: Double, x: DenseVector, y: DenseVector): Unit = axpyVector(alpha, x, y)

    /** Dot product of equally sized vectors; sparse operands evaluate only stored positions. */
    public fun dot(a: DenseVector, b: SparseVector): Double = dotVectorStorage(a, b)

    /** Copies [a] into equally sized [b], preserving sparse source structure and staging destructive aliases. */
    public fun copy(a: DenseVector, b: SparseVector): Unit = copyIntoVector(a, b)

    /** Adds `alpha * x` into equally sized [y]; zero [alpha] reads no entries and aliases are staged. */
    public fun axpy(alpha: Double, x: DenseVector, y: SparseVector): Unit = axpyVector(alpha, x, y)

    /** Dot product of equally sized vectors; sparse operands evaluate only stored positions. */
    public fun dot(a: SparseVector, b: DenseVector): Double = dotVectorStorage(a, b)

    /** Copies [a] into equally sized [b], preserving sparse source structure and staging destructive aliases. */
    public fun copy(a: SparseVector, b: DenseVector): Unit = copyIntoVector(a, b)

    /** Adds `alpha * x` into equally sized [y]; zero [alpha] reads no entries and aliases are staged. */
    public fun axpy(alpha: Double, x: SparseVector, y: DenseVector): Unit = axpyVector(alpha, x, y)

    /** Dot product of equally sized vectors; sparse operands evaluate only stored positions. */
    public fun dot(a: SparseVector, b: SparseVector): Double = dotVectorStorage(a, b)

    /** Copies [a] into equally sized [b], preserving sparse source structure and staging destructive aliases. */
    public fun copy(a: SparseVector, b: SparseVector): Unit = copyIntoVector(a, b)

    /** Adds `alpha * x` into equally sized [y]; zero [alpha] reads no entries and aliases are staged. */
    public fun axpy(alpha: Double, x: SparseVector, y: SparseVector): Unit = axpyVector(alpha, x, y)

    /** Scales stored entries in place, preserving views and sparse structure. Non-finite behavior follows the selected kernel. */
    public fun scale(v: DenseVector, alpha: Double): Unit = scaleVector(alpha, v)

    /** Rescaled Euclidean norm; sparse storage reduces only its stored values. An empty vector has norm zero. */
    public fun nrm2(v: DenseVector): Double = kernels.vectorKernels.nrm2(v.values, v.offset, v.size, v.stride)

    /** Sum of absolute values of stored entries, or zero for an empty vector. */
    public fun asum(v: DenseVector): Double = kernels.vectorKernels.asum(v.values, v.offset, v.size, v.stride)

    /** Plain sum of stored entries. Reduction order and rounding follow the selected kernel. */
    public fun sum(v: DenseVector): Double = kernels.vectorKernels.sum(v.values, v.offset, v.size, v.stride)

    /** Scales stored entries in place, preserving views and sparse structure. Non-finite behavior follows the selected kernel. */
    public fun scale(v: SparseVector, alpha: Double): Unit = scaleVector(alpha, v)

    /** Rescaled Euclidean norm; sparse storage reduces only its stored values. An empty vector has norm zero. */
    public fun nrm2(v: SparseVector): Double = kernels.vectorKernels.nrm2(v.values, v.offset, v.nnz)

    /** Sum of absolute values of stored entries, or zero for an empty vector. */
    public fun asum(v: SparseVector): Double = kernels.vectorKernels.asum(v.values, v.offset, v.nnz)

    /** Plain sum of stored entries. Reduction order and rounding follow the selected kernel. */
    public fun sum(v: SparseVector): Double = kernels.vectorKernels.sum(v.values, v.offset, v.nnz)

    /** Logical index of a maximum-magnitude entry, or minus one when empty. Ties and NaNs follow the selected kernel. */
    public fun iamax(v: DenseVector): Int = kernels.vectorKernels.iamax(v.values, v.offset, v.size, v.stride)

    /** Plane rotation of equally sized vectors. Equal mappings are safe; callers must stage other destructive overlaps. */
    public fun rot(x: DenseVector, y: DenseVector, c: Double, s: Double) {
        requireSameSize(x.size, y.size, "rot")
        kernels.vectorKernels.rot(x.values, x.offset, y.values, y.offset, x.size, c, s, x.stride, y.stride)
    }

    /** Exchanges equally sized vectors. Callers must stage destructive overlaps, as for [rot]. */
    public fun swap(a: DenseVector, b: DenseVector) {
        requireSameSize(a.size, b.size, "swap")
        kernels.vectorKernels.swap(a.values, a.offset, b.values, b.offset, a.size, a.stride, b.stride)
    }

    /** Writes stored [source] entries into [destination], leaving absent positions untouched. Aliased sources are staged. */
    public fun scatter(source: SparseVector, destination: DenseVector): Unit = scatterVector(source, destination)

    /** Reads [source] at [destination]'s stored indices. The vectors must have equal sizes and distinct coefficient buffers. */
    public fun gather(source: DenseVector, destination: SparseVector): Unit = gatherVector(source, destination, false)

    /** Reads and zeroes [source] at [destination]'s stored indices, with the size and buffer requirements of [gather]. */
    public fun gatherZero(source: DenseVector, destination: SparseVector): Unit = gatherVector(
        source,
        destination,
        true,
    )

    /**
     * `y = alpha * op(A) * x + beta * y`. Views retain their offsets and strides; aliases are staged.
     * A zero [alpha] reads neither matrix nor input vector, and a zero [beta] overwrites [y] without reading it.
     * [transpose] selects the transposed matrix.
     */
    public fun gemv(
        alpha: Double,
        a: DenseMatrix,
        x: DenseVector,
        beta: Double,
        y: DenseVector,
        transpose: Boolean = false,
        scratch: Scratch? = null,
    ) {
        multiplyMatrixVector(alpha, a, x, beta, y, transpose, scratch)
    }

    /**
     * `y = alpha * op(A) * x + beta * y`. Views retain their offsets and strides; aliases are staged.
     * A zero [alpha] reads neither matrix nor input vector, and a zero [beta] overwrites [y] without reading it.
     * [transpose] selects the transposed matrix.
     */
    public fun gemv(
        alpha: Double,
        a: SparseMatrix,
        x: DenseVector,
        beta: Double,
        y: DenseVector,
        transpose: Boolean = false,
        scratch: Scratch? = null,
    ) {
        requireGemvOperands(a, transpose, x.size, y.size)
        multiplySparseMatrixVector(alpha, a, x, beta, y, transpose, scratch)
    }

    /**
     * `y = alpha * A * x + beta * y`. Views retain their offsets and strides; aliases are staged.
     * A zero [alpha] reads neither matrix nor input vector, and a zero [beta] overwrites [y] without reading it.
     * [lower] selects the stored triangle of the symmetric matrix.
     */
    public fun symv(
        alpha: Double,
        a: DenseMatrix,
        x: DenseVector,
        beta: Double,
        y: DenseVector,
        lower: Boolean = true,
        scratch: Scratch? = null,
    ) {
        multiplySymmetricVector(alpha, a, x, beta, y, lower, scratch)
    }

    /**
     * `y = alpha * A * x + beta * y`. Views retain their offsets and strides; aliases are staged.
     * A zero [alpha] reads neither matrix nor input vector, and a zero [beta] overwrites [y] without reading it.
     * [lower] selects the stored triangle of the symmetric matrix.
     */
    public fun symv(
        alpha: Double,
        a: SparseMatrix,
        x: DenseVector,
        beta: Double,
        y: DenseVector,
        lower: Boolean = true,
        scratch: Scratch? = null,
    ) {
        requireSymvOperands(a, x.size, y.size)
        multiplySparseSymmetricVector(alpha, a, x, beta, y, lower, scratch)
    }

    /** Adds `alpha * x * yᵀ` to [a], requiring matching logical dimensions and staging aliased inputs. */
    public fun ger(alpha: Double, x: DenseVector, y: DenseVector, a: DenseMatrix, scratch: Scratch? = null) {
        updateDenseRank(alpha, x, y, a, scratch)
    }

    /** Adds `alpha * x * xᵀ` to the selected triangle of square [a]. Aliased inputs are staged. */
    public fun syr(alpha: Double, x: DenseVector, a: DenseMatrix, lower: Boolean = true, scratch: Scratch? = null) {
        updateSymmetricRank(alpha, x, a, lower, scratch)
    }

    /** Adds `alpha * (x * yᵀ + y * xᵀ)` to the selected triangle of square [a]. Aliased inputs are staged. */
    public fun syr2(
        alpha: Double,
        x: DenseVector,
        y: DenseVector,
        a: DenseMatrix,
        lower: Boolean = true,
        scratch: Scratch? = null,
    ) {
        updateSymmetricRankTwo(alpha, x, y, a, lower, scratch)
    }

    /**
     * Solves `op(A) * x = b` in place using the selected triangle. [transpose] transposes it and [unitDiag] assumes a unit diagonal.
     * Views preserve their addressing and aliased matrix entries are staged. No singularity check is performed.
     */
    public fun trsv(
        a: DenseMatrix,
        x: DenseVector,
        lower: Boolean,
        transpose: Boolean = false,
        unitDiag: Boolean = false,
        scratch: Scratch? = null,
    ) {
        applyTriangularVector(a, x, lower, transpose, unitDiag, true, scratch)
    }

    /**
     * Solves `op(A) * x = b` in place using the selected triangle. [transpose] transposes it and [unitDiag] assumes a unit diagonal.
     * Views preserve their addressing and aliased matrix entries are staged. No singularity check is performed.
     */
    public fun trsv(
        a: SparseMatrix,
        x: DenseVector,
        lower: Boolean,
        transpose: Boolean = false,
        unitDiag: Boolean = false,
        scratch: Scratch? = null,
    ) {
        requireTriangularVectorOperands(a, x.size, "trsv")
        applySparseTriangularVector(a, x, lower, transpose, unitDiag, true, scratch)
    }

    /**
     * Multiplies `x = op(A) * x` in place using the selected triangle. [transpose] transposes it and [unitDiag] assumes a unit diagonal.
     * Views preserve their addressing and aliased matrix entries are staged. No singularity check is performed.
     */
    public fun trmv(
        a: DenseMatrix,
        x: DenseVector,
        lower: Boolean,
        transpose: Boolean = false,
        unitDiag: Boolean = false,
        scratch: Scratch? = null,
    ) {
        applyTriangularVector(a, x, lower, transpose, unitDiag, false, scratch)
    }

    /**
     * Multiplies `x = op(A) * x` in place using the selected triangle. [transpose] transposes it and [unitDiag] assumes a unit diagonal.
     * Views preserve their addressing and aliased matrix entries are staged. No singularity check is performed.
     */
    public fun trmv(
        a: SparseMatrix,
        x: DenseVector,
        lower: Boolean,
        transpose: Boolean = false,
        unitDiag: Boolean = false,
        scratch: Scratch? = null,
    ) {
        requireTriangularVectorOperands(a, x.size, "trmv")
        applySparseTriangularVector(a, x, lower, transpose, unitDiag, false, scratch)
    }

    /** Dot product of [column] with equally sized [dense]. Only stored matrix entries participate, including stored zeros. */
    public fun dotColumn(matrix: SparseMatrix, column: Int, dense: DenseVector): Double {
        requireIndex(column in 0 until matrix.cols) { "column $column is outside [0, ${matrix.cols})" }
        requireSameSize(matrix.rows, dense.size, "dotColumn")
        val start = matrix.colPointers[column]
        val count = matrix.colPointers[column + 1] - start
        return if (dense.isWholeBuffer) {
            kernels.indexedKernels.dot(matrix.rowIndices, start, matrix.values, start, count, dense.values)
        } else {
            com.eignex.koblas.internal.kernels.scalar.sparse.indexedDotDense(
                matrix.rowIndices,
                start,
                matrix.values,
                start,
                count,
                dense.values,
                dense.offset,
                dense.stride,
            )
        }
    }

    /** Copies equally shaped matrices, staging destructive aliases and leaving destination padding untouched. */
    public fun copy(a: DenseMatrix, b: DenseMatrix): Unit = copyIntoMatrix(a, b)

    /** Copies equally shaped matrices into CSC storage, retaining stored nonzero entries and negative zeros. */
    public fun copy(a: DenseMatrix, b: SparseMatrix): Unit = copyIntoMatrix(a, b)

    /** Copies equally shaped matrices, preserving stored zeros and overwriting absent positions with zero. */
    public fun copy(a: SparseMatrix, b: DenseMatrix): Unit = copyIntoMatrix(a, b)

    /** Copies equally shaped matrices, preserving the source pattern and stored zeros and staging destructive aliases. */
    public fun copy(a: SparseMatrix, b: SparseMatrix): Unit = copyIntoMatrix(a, b)

    // Dense matrix products and triangular operations.

    /**
     * `C = alpha · op(A) · op(B) + beta · C` (BLAS `dgemm`), with shapes `op(A): m×k`, `op(B): k×n`, `C: m×n`.
     *
     * An input that shares [c]'s storage is snapshotted first. A zero [alpha] or an empty shared dimension
     * scales [c] and reads no operand; a zero [beta] overwrites [c] without reading it.
     *
     * Scaling placement and accumulation order depend on the selected implementation, including whether
     * [alpha] scales operand entries or partial sums, so rounding, overflow and non-finite results may differ
     * between implementations and transpose modes.
     */
    public fun gemm(
        alpha: Double,
        a: DenseMatrix,
        transposeA: Boolean,
        b: DenseMatrix,
        transposeB: Boolean,
        beta: Double,
        c: DenseMatrix,
        scratch: Scratch? = null,
    ): Unit = multiplyDenseMatrices(alpha, a, transposeA, b, transposeB, beta, c, scratch)

    /**
     * `C = alpha · op(A) · op(B) + beta · C` in only the selected triangle (Netlib `GEMMTR`, commonly exposed as
     * `gemmt`). `op(A)` is `n×k`, `op(B)` is `k×n`, and [c] is `n×n`. The opposite triangle is neither read nor
     * written. Overlap and multipliers follow [gemm].
     */
    public fun gemmt(
        alpha: Double,
        a: DenseMatrix,
        transposeA: Boolean,
        b: DenseMatrix,
        transposeB: Boolean,
        beta: Double,
        c: DenseMatrix,
        lower: Boolean = true,
        scratch: Scratch? = null,
    ): Unit = multiplyDenseMatricesInTriangle(alpha, a, transposeA, b, transposeB, beta, c, lower, scratch)

    /**
     * `C = alpha · A · B + beta · C`, or `C = alpha · B · A + beta · C` when [right] (BLAS `dsymm`). Only the
     * [lower] or upper triangle of the symmetric [a] is read. Overlap and multipliers follow [gemm].
     */
    public fun symm(
        alpha: Double,
        a: DenseMatrix,
        b: DenseMatrix,
        beta: Double,
        c: DenseMatrix,
        lower: Boolean = true,
        right: Boolean = false,
        scratch: Scratch? = null,
    ): Unit = multiplySymmetricMatrices(alpha, a, b, beta, c, lower, right, scratch)

    /**
     * `C = alpha · A·Aᵀ + beta · C`, or `alpha · Aᵀ·A + beta · C` when [transpose] (BLAS `dsyrk`). Only the
     * [lower] or upper triangle is written. One product, so [alpha] and the accumulation order carry the
     * latitude [gemm] describes.
     */
    public fun syrk(
        alpha: Double,
        a: DenseMatrix,
        transpose: Boolean,
        beta: Double,
        c: DenseMatrix,
        lower: Boolean = true,
        scratch: Scratch? = null,
    ): Unit = updateSymmetricRankK(alpha, a, transpose, beta, c, lower, scratch)

    /**
     * `C = alpha · (op(A) · op(B)ᵀ + op(B) · op(A)ᵀ) + beta · C` (BLAS `dsyr2k`), where `op` transposes when
     * [transpose]. Only the [lower] or upper triangle is written. The implementation may accumulate the two
     * products separately or in one traversal, with the rounding differences [gemm] describes.
     */
    public fun syr2k(
        alpha: Double,
        a: DenseMatrix,
        b: DenseMatrix,
        transpose: Boolean,
        beta: Double,
        c: DenseMatrix,
        lower: Boolean = true,
        scratch: Scratch? = null,
    ): Unit = updateSymmetricRankTwoK(alpha, a, b, transpose, beta, c, lower, scratch)

    /**
     * `B = alpha · op(T)⁻¹ · B` in place, or `B = alpha · B · op(T)⁻¹` when [right] (BLAS `dtrsm`). Flags follow
     * [trsv]; the right-hand sides are the columns of [b] from the left and its rows from the right.
     */
    public fun trsm(
        a: DenseMatrix,
        b: DenseMatrix,
        lower: Boolean,
        transpose: Boolean = false,
        unitDiag: Boolean = false,
        right: Boolean = false,
        alpha: Double = 1.0,
        scratch: Scratch? = null,
    ): Unit = applyDenseTriangularMatrix(a, b, lower, transpose, unitDiag, right, alpha, true, scratch)

    /** `B = alpha · op(T) · B`, or `B = alpha · B · op(T)` when [right] (BLAS `dtrmm`), the counterpart of [trsm]. */
    public fun trmm(
        a: DenseMatrix,
        b: DenseMatrix,
        lower: Boolean,
        transpose: Boolean = false,
        unitDiag: Boolean = false,
        right: Boolean = false,
        alpha: Double = 1.0,
        scratch: Scratch? = null,
    ): Unit = applyDenseTriangularMatrix(a, b, lower, transpose, unitDiag, right, alpha, false, scratch)

    // Sparse matrix operations over validated CSC storage.

    /**
     * `C = alpha · A · B + beta · C`, or `C = alpha · B · A + beta · C` when [right], interpreting the square
     * sparse [a] as symmetric from exactly its selected [lower] or upper triangle. A zero [alpha] reads neither
     * input and a zero [beta] does not read [c]. Shared input and destination storage is staged.
     */
    public fun symm(
        alpha: Double,
        a: SparseMatrix,
        b: DenseMatrix,
        beta: Double,
        c: DenseMatrix,
        lower: Boolean = true,
        right: Boolean = false,
        scratch: Scratch? = null,
    ): Unit = multiplySymmetricMatrices(alpha, a, b, beta, c, lower, right, scratch)

    /**
     * `C = alpha · op(A) · op(B) + beta · C` (Sparse BLAS `usmm`) for a sparse [a] against a dense [b], or
     * `C = alpha · op(B) · op(A) + beta · C` when [right]. A zero [beta] overwrites [c] without reading it.
     *
     * [right] exists because [a] is distinguished by being the sparse operand and cannot be swapped, so without a
     * side the product of a dense matrix by a sparse one would only be reachable by transposing the result.
     */
    public fun gemm(
        alpha: Double,
        a: SparseMatrix,
        transposeA: Boolean,
        b: DenseMatrix,
        transposeB: Boolean,
        beta: Double,
        c: DenseMatrix,
        right: Boolean = false,
        scratch: Scratch? = null,
    ): Unit = multiplySparseMatrix(alpha, a, transposeA, b, transposeB, beta, c, right, scratch)

    /**
     * Dense selected-triangle `C = alpha · op(A) · op(A)ᵀ + beta · C` for a sparse [a]. Only the [lower] or upper
     * triangle of [c] is read or written, and products involving implicit zeros are not evaluated.
     */
    public fun syrk(
        alpha: Double,
        a: SparseMatrix,
        transpose: Boolean,
        beta: Double,
        c: DenseMatrix,
        lower: Boolean = true,
        scratch: Scratch? = null,
    ): Unit = updateSymmetricRankK(alpha, a, transpose, beta, c, lower, scratch)

    /**
     * `B = alpha · op(T)⁻¹ · B` in place, or `B = alpha · B · op(T)⁻¹` when [right] (Sparse BLAS `ussm`), with the
     * flags of the sparse [trsv]. A missing diagonal entry behaves as zero and singularity is not reported. From
     * the right a stored zero off the diagonal is skipped, as reference `dtrsm` skips a zero coefficient.
     */
    public fun trsm(
        a: SparseMatrix,
        b: DenseMatrix,
        lower: Boolean,
        transpose: Boolean = false,
        unitDiag: Boolean = false,
        right: Boolean = false,
        alpha: Double = 1.0,
        scratch: Scratch? = null,
    ): Unit = sparseTriangularMatrix(a, b, lower, transpose, unitDiag, right, alpha, solve = true, scratch)

    /**
     * `B = alpha · op(T) · B` in place, or `B = alpha · B · op(T)` when [right]. Zero or missing diagonal entries
     * participate normally. From the right a stored zero off the diagonal is skipped, as reference `dtrmm` skips
     * a zero coefficient.
     */
    public fun trmm(
        a: SparseMatrix,
        b: DenseMatrix,
        lower: Boolean,
        transpose: Boolean = false,
        unitDiag: Boolean = false,
        right: Boolean = false,
        alpha: Double = 1.0,
        scratch: Scratch? = null,
    ): Unit = sparseTriangularMatrix(a, b, lower, transpose, unitDiag, right, alpha, solve = false, scratch)
}

/**
 * The shared BLAS engine used by convenience operations and libraries using this Koblas instance.
 *
 * Initialized from `koblas.engine` on JVM, then `KOBLAS_ENGINE`, or else the owned kernels under the
 * platform's measured cutoffs. A host library is looked up only when a setting names one or asks for `auto`.
 * Applications may assign an engine during startup, before libraries use Koblas or concurrent work begins.
 * Callers own startup order and safe publication; reads and writes are unsynchronized.
 *
 * The initial default is constructed before an assignment, so launch settings must be valid even when
 * overridden programmatically. Assigned engines are used as supplied, including any unsupported operations.
 */
@get:kotlin.jvm.JvmName("getDefault")
@set:kotlin.jvm.JvmName("setDefault")
public var koblas: KoblasEngine = engineFromSetting(platformEngineSetting()).asEngine()
