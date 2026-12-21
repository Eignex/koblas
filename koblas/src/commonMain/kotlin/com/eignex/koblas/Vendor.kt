package com.eignex.koblas

/**
 * BLAS libraries supported by [KoblasEngine.vendor]. Bindings check the integer ABI and configure
 * single-threaded execution. Thread settings can affect other callers of the same library in this process.
 */
public enum class Vendor(
    /** Name accepted by [KoblasEngine.select]. */
    public val vendorName: String,
) {
    /**
     * Apple's system BLAS on macOS. Koblas requests one thread through `VECLIB_MAXIMUM_THREADS` because
     * Accelerate exposes no thread-count query.
     */
    Accelerate("Accelerate"),

    /** Intel oneAPI Math Kernel Library through its dispatching runtime. */
    OneMkl("oneMKL"),

    /** AMD Optimizing CPU Libraries with the BLIS CBLAS interface. */
    Aocl("AOCL"),

    /** Arm Performance Libraries, in its LP64 form. */
    ArmPl("ArmPL"),

    /** OpenBLAS on Linux and Windows. */
    OpenBlas("OpenBLAS"),
}
