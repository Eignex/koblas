package com.eignex.koblas

/**
 * The closed set of BLAS libraries Koblas can bind.
 *
 * The supported library bindings are fixed at compile time. Internal tuning chooses among
 * available bindings; explicit selection opens one named vendor.
 */
public enum class Vendor(
    /** Name used in reports and route descriptions. */
    public val vendorName: String,
) {
    /**
     * Apple's system BLAS, supplied by macOS and installed with it.
     *
     * Accelerate exports no thread-count entry point, so single-thread execution is requested through
     * `VECLIB_MAXIMUM_THREADS` rather than confirmed through a library query.
     */
    Accelerate("Accelerate"),

    /**
     * Intel oneAPI Math Kernel Library, reached through its single dispatching runtime.
     */
    OneMkl("oneMKL"),

    /**
     * AMD Optimizing CPU Libraries, whose BLAS is BLIS with the CBLAS interface compiled in.
     */
    Aocl("AOCL"),

    /** Arm Performance Libraries, in its LP64 form. */
    ArmPl("ArmPL"),

    /**
     * Distribution BLAS fallback on Linux and Windows. Default engines retain portable BLAS without any library.
     * A binding must pass the integer-ABI probe and single-thread controls before selection; those controls
     * also affect other callers of the same loaded library in this process.
     */
    OpenBlas("OpenBLAS"),
}
