@file:Suppress("LongParameterList") // a packing call carries its source window, its extents and its group

package com.eignex.koblas.internal.scheduling

/**
 * Copies the `rows` by `depth` window of `op(A)` starting at ([rowStart], [depthStart]) into left groups.
 *
 * [lda] is the stored leading dimension of the source, before [transpose] is considered, so an untransposed
 * operand's rows are adjacent and a transposed one's are [lda] apart. [sourceOffset] is where the operand's
 * own logical origin sits in [source]. A group the window does not fill is padded with positive zero.
 *
 * The columns of `op(B)` are the rows of `op(B)ᵀ`, so the same packer groups a right operand with its
 * transpose flag inverted and its row and depth roles exchanged.
 */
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
