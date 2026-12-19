package com.eignex.koblas.internal.kernels

/**
 * The logical panel shapes a matrix algorithm asks a backend for.
 *
 * Each names work, not an instruction: how many values are reduced or updated together is the backend's
 * answer to [PanelKernels.executionGroup], and a caller that hard-coded four columns would be writing
 * one machine's geometry into an algorithm every machine runs.
 */
internal enum class PanelWork {
    /** Several logical columns reduced against one vector, producing one value per column. */
    MultiDot,

    /** Several logical columns accumulated with their coefficients into one destination window. */
    ColumnUpdate,

    /** One pass that both updates a destination window and reduces the same columns against a vector. */
    CoupledDotUpdate,

    /** One source window accumulated with its coefficients into several destination columns. */
    RankUpdate,
}
