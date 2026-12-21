@file:Suppress("LongParameterList")

package com.eignex.koblas.internal.scheduling

// Pack rows of op(A), padding incomplete groups with positive zero. For the right operand, pack columns as
// rows of op(B)ᵀ by inverting the transpose flag.
internal fun packLeftPanel(
    source: DoubleArray,
    sourceOffset: Int,
    lda: Int,
    transpose: Boolean,
    rowStart: Int,
    depthStart: Int,
    rows: Int,
    depth: Int,
    destination: DoubleArray,
    destinationOffset: Int,
    group: Int,
) {
    if (rows <= 0 || depth <= 0) return
    var target = destinationOffset
    var row = 0
    val fullRows = rows - rows % group
    if (transpose) {
        while (row < fullRows) {
            var base = sourceOffset + depthStart + (rowStart + row) * lda
            var step = 0
            while (step < depth) {
                var lane = 0
                var from = base
                while (lane < group) {
                    destination[target + lane] = source[from]
                    from += lda
                    lane++
                }
                target += group
                base++
                step++
            }
            row += group
        }
        val present = rows - fullRows
        if (present > 0) {
            var base = sourceOffset + depthStart + (rowStart + row) * lda
            var step = 0
            while (step < depth) {
                var lane = 0
                var from = base
                while (lane < present) {
                    destination[target + lane] = source[from]
                    from += lda
                    lane++
                }
                destination.fill(0.0, target + present, target + group)
                target += group
                base++
                step++
            }
        }
    } else {
        while (row < fullRows) {
            var base = sourceOffset + rowStart + row + depthStart * lda
            var step = 0
            while (step < depth) {
                var lane = 0
                while (lane < group) {
                    destination[target + lane] = source[base + lane]
                    lane++
                }
                target += group
                base += lda
                step++
            }
            row += group
        }
        val present = rows - fullRows
        if (present > 0) {
            var base = sourceOffset + rowStart + row + depthStart * lda
            var step = 0
            while (step < depth) {
                var lane = 0
                while (lane < present) {
                    destination[target + lane] = source[base + lane]
                    lane++
                }
                destination.fill(0.0, target + present, target + group)
                target += group
                base += lda
                step++
            }
        }
    }
}
