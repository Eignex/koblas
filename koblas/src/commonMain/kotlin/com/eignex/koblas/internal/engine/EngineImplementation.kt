package com.eignex.koblas.internal.engine

internal enum class EngineImplementation(
    /** Unsuffixed LP64 CBLAS entry point. */
    val entryPoint: String,
    val level: Int = 1,
) {
    Dot("cblas_ddot"),
    Nrm2("cblas_dnrm2"),
    Iamax("cblas_idamax"),
    Asum("cblas_dasum"),
    Axpy("cblas_daxpy"),
    Scale("cblas_dscal"),
    Swap("cblas_dswap"),
    Rot("cblas_drot"),
    Copy("cblas_dcopy"),

    Gemv("cblas_dgemv", level = 2),
    GemvTransposed("cblas_dgemv", level = 2),
    Symv("cblas_dsymv", level = 2),
    Ger("cblas_dger", level = 2),
    Syr("cblas_dsyr", level = 2),
    Syr2("cblas_dsyr2", level = 2),
    Trmv("cblas_dtrmv", level = 2),
    TrmvTransposed("cblas_dtrmv", level = 2),
    Trsv("cblas_dtrsv", level = 2),
    TrsvTransposed("cblas_dtrsv", level = 2),

    Gemm("cblas_dgemm", level = 3),
    Gemmt("cblas_dgemmt", level = 3),
    Symm("cblas_dsymm", level = 3),
    Syrk("cblas_dsyrk", level = 3),
    Syr2k("cblas_dsyr2k", level = 3),
    Trmm("cblas_dtrmm", level = 3),
    Trsm("cblas_dtrsm", level = 3),
    ;

    val vector: Boolean get() = level == 1

    companion object {
        // Level 1 operations must occupy the first VECTOR_COUNT ordinals.
        const val VECTOR_COUNT: Int = 9
    }
}
