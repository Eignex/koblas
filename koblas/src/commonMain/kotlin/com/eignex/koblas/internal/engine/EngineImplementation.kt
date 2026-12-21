package com.eignex.koblas.internal.engine

/** Arithmetic capabilities supplied by a kernel leaf or host library. */
internal enum class EngineImplementation(
    /** Unsuffixed LP64 CBLAS entry point. */
    val entryPoint: String,
    val level: Int = 1,
) {
    /** Dense dot product. */
    Dot("cblas_ddot"),

    /** Dense rescaled norm. */
    Nrm2("cblas_dnrm2"),

    /** Dense maximum magnitude index. */
    Iamax("cblas_idamax"),

    /** Dense absolute sum. */
    Asum("cblas_dasum"),

    /** Dense scaled addition. */
    Axpy("cblas_daxpy"),

    /** Dense scaling. */
    Scale("cblas_dscal"),

    /** Dense exchange. */
    Swap("cblas_dswap"),

    /** Dense rotation. */
    Rot("cblas_drot"),

    /** Dense storage copy. */
    Copy("cblas_dcopy"),

    /** Whole matrix vector product. */
    Gemv("cblas_dgemv", level = 2),

    /** Whole transposed matrix vector product. */
    GemvTransposed("cblas_dgemv", level = 2),

    /** Whole symmetric matrix vector product. */
    Symv("cblas_dsymv", level = 2),

    /** Whole rank one update. */
    Ger("cblas_dger", level = 2),

    /** Whole symmetric rank one update. */
    Syr("cblas_dsyr", level = 2),

    /** Whole symmetric rank two update. */
    Syr2("cblas_dsyr2", level = 2),

    /** Whole triangular matrix vector product. */
    Trmv("cblas_dtrmv", level = 2),

    /** Whole transposed triangular matrix vector product. */
    TrmvTransposed("cblas_dtrmv", level = 2),

    /** Whole triangular vector substitution. */
    Trsv("cblas_dtrsv", level = 2),

    /** Whole transposed triangular vector substitution. */
    TrsvTransposed("cblas_dtrsv", level = 2),

    /** Whole matrix product. */
    Gemm("cblas_dgemm", level = 3),

    /** Whole selected triangle product. */
    Gemmt("cblas_dgemmt", level = 3),

    /** Whole symmetric product. */
    Symm("cblas_dsymm", level = 3),

    /** Whole symmetric rank k update. */
    Syrk("cblas_dsyrk", level = 3),

    /** Whole symmetric rank two k update. */
    Syr2k("cblas_dsyr2k", level = 3),

    /** Whole triangular matrix product. */
    Trmm("cblas_dtrmm", level = 3),

    /** Whole triangular matrix substitution. */
    Trsm("cblas_dtrsm", level = 3),
    ;

    val vector: Boolean get() = level == 1

    companion object {
        /** Number of Level 1 vector entries at the front of this enum (ordinals `0 until VECTOR_COUNT`). */
        const val VECTOR_COUNT: Int = 9
    }
}
