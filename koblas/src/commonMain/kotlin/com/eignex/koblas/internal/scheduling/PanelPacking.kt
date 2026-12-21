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
    val fullRows = rows - rows % group
    val target = if (transpose) {
        when (group) {
            3 -> packTransposed3(
                source, sourceOffset, lda, rowStart, depthStart, fullRows, depth, destination, destinationOffset,
            )

            4 -> packTransposed4(
                source, sourceOffset, lda, rowStart, depthStart, fullRows, depth, destination, destinationOffset,
            )

            6 -> packTransposed6(
                source, sourceOffset, lda, rowStart, depthStart, fullRows, depth, destination, destinationOffset,
            )

            8 -> packTransposed8(
                source, sourceOffset, lda, rowStart, depthStart, fullRows, depth, destination, destinationOffset,
            )

            else -> packTransposedGeneric(
                source, sourceOffset, lda, rowStart, depthStart, fullRows, depth, destination, destinationOffset, group,
            )
        }
    } else {
        when (group) {
            3 -> packDirect3(
                source, sourceOffset, lda, rowStart, depthStart, fullRows, depth, destination, destinationOffset,
            )

            4 -> packDirect4(
                source, sourceOffset, lda, rowStart, depthStart, fullRows, depth, destination, destinationOffset,
            )

            6 -> packDirect6(
                source, sourceOffset, lda, rowStart, depthStart, fullRows, depth, destination, destinationOffset,
            )

            8 -> packDirect8(
                source, sourceOffset, lda, rowStart, depthStart, fullRows, depth, destination, destinationOffset,
            )

            else -> packDirectGeneric(
                source, sourceOffset, lda, rowStart, depthStart, fullRows, depth, destination, destinationOffset, group,
            )
        }
    }
    val present = rows - fullRows
    if (present > 0) {
        packRemainder(
            source, sourceOffset, lda, transpose, rowStart + fullRows, depthStart,
            present, depth, destination, target, group,
        )
    }
}

private fun packTransposed3(
    source: DoubleArray,
    sourceOffset: Int,
    lda: Int,
    rowStart: Int,
    depthStart: Int,
    fullRows: Int,
    depth: Int,
    destination: DoubleArray,
    destinationOffset: Int,
): Int {
    var target = destinationOffset
    var row = 0
    while (row < fullRows) {
        val b0 = sourceOffset + depthStart + (rowStart + row) * lda
        val b1 = b0 + lda
        val b2 = b1 + lda
        var step = 0
        while (step < depth) {
            destination[target] = source[b0 + step]
            destination[target + 1] = source[b1 + step]
            destination[target + 2] = source[b2 + step]
            target += 3
            step++
        }
        row += 3
    }
    return target
}

private fun packTransposed4(
    source: DoubleArray,
    sourceOffset: Int,
    lda: Int,
    rowStart: Int,
    depthStart: Int,
    fullRows: Int,
    depth: Int,
    destination: DoubleArray,
    destinationOffset: Int,
): Int {
    var target = destinationOffset
    var row = 0
    while (row < fullRows) {
        val b0 = sourceOffset + depthStart + (rowStart + row) * lda
        val b1 = b0 + lda
        val b2 = b1 + lda
        val b3 = b2 + lda
        var step = 0
        while (step + 4 <= depth) {
            val s0 = step
            val s1 = step + 1
            val s2 = step + 2
            val s3 = step + 3
            destination[target] = source[b0 + s0]
            destination[target + 1] = source[b1 + s0]
            destination[target + 2] = source[b2 + s0]
            destination[target + 3] = source[b3 + s0]
            destination[target + 4] = source[b0 + s1]
            destination[target + 5] = source[b1 + s1]
            destination[target + 6] = source[b2 + s1]
            destination[target + 7] = source[b3 + s1]
            destination[target + 8] = source[b0 + s2]
            destination[target + 9] = source[b1 + s2]
            destination[target + 10] = source[b2 + s2]
            destination[target + 11] = source[b3 + s2]
            destination[target + 12] = source[b0 + s3]
            destination[target + 13] = source[b1 + s3]
            destination[target + 14] = source[b2 + s3]
            destination[target + 15] = source[b3 + s3]
            target += 16
            step += 4
        }
        while (step < depth) {
            destination[target] = source[b0 + step]
            destination[target + 1] = source[b1 + step]
            destination[target + 2] = source[b2 + step]
            destination[target + 3] = source[b3 + step]
            target += 4
            step++
        }
        row += 4
    }
    return target
}

private fun packTransposed6(
    source: DoubleArray,
    sourceOffset: Int,
    lda: Int,
    rowStart: Int,
    depthStart: Int,
    fullRows: Int,
    depth: Int,
    destination: DoubleArray,
    destinationOffset: Int,
): Int {
    var target = destinationOffset
    var row = 0
    while (row < fullRows) {
        val b0 = sourceOffset + depthStart + (rowStart + row) * lda
        val b1 = b0 + lda
        val b2 = b1 + lda
        val b3 = b2 + lda
        val b4 = b3 + lda
        val b5 = b4 + lda
        var step = 0
        while (step + 2 <= depth) {
            val s1 = step + 1
            destination[target] = source[b0 + step]
            destination[target + 1] = source[b1 + step]
            destination[target + 2] = source[b2 + step]
            destination[target + 3] = source[b3 + step]
            destination[target + 4] = source[b4 + step]
            destination[target + 5] = source[b5 + step]
            destination[target + 6] = source[b0 + s1]
            destination[target + 7] = source[b1 + s1]
            destination[target + 8] = source[b2 + s1]
            destination[target + 9] = source[b3 + s1]
            destination[target + 10] = source[b4 + s1]
            destination[target + 11] = source[b5 + s1]
            target += 12
            step += 2
        }
        if (step < depth) {
            destination[target] = source[b0 + step]
            destination[target + 1] = source[b1 + step]
            destination[target + 2] = source[b2 + step]
            destination[target + 3] = source[b3 + step]
            destination[target + 4] = source[b4 + step]
            destination[target + 5] = source[b5 + step]
            target += 6
        }
        row += 6
    }
    return target
}

private fun packTransposed8(
    source: DoubleArray,
    sourceOffset: Int,
    lda: Int,
    rowStart: Int,
    depthStart: Int,
    fullRows: Int,
    depth: Int,
    destination: DoubleArray,
    destinationOffset: Int,
): Int {
    var target = destinationOffset
    var row = 0
    while (row < fullRows) {
        val b0 = sourceOffset + depthStart + (rowStart + row) * lda
        val b1 = b0 + lda
        val b2 = b1 + lda
        val b3 = b2 + lda
        val b4 = b3 + lda
        val b5 = b4 + lda
        val b6 = b5 + lda
        val b7 = b6 + lda
        var step = 0
        while (step < depth) {
            destination[target] = source[b0 + step]
            destination[target + 1] = source[b1 + step]
            destination[target + 2] = source[b2 + step]
            destination[target + 3] = source[b3 + step]
            destination[target + 4] = source[b4 + step]
            destination[target + 5] = source[b5 + step]
            destination[target + 6] = source[b6 + step]
            destination[target + 7] = source[b7 + step]
            target += 8
            step++
        }
        row += 8
    }
    return target
}

private fun packTransposedGeneric(
    source: DoubleArray,
    sourceOffset: Int,
    lda: Int,
    rowStart: Int,
    depthStart: Int,
    fullRows: Int,
    depth: Int,
    destination: DoubleArray,
    destinationOffset: Int,
    group: Int,
): Int {
    var target = destinationOffset
    var row = 0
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
    return target
}

private fun packDirect3(
    source: DoubleArray,
    sourceOffset: Int,
    lda: Int,
    rowStart: Int,
    depthStart: Int,
    fullRows: Int,
    depth: Int,
    destination: DoubleArray,
    destinationOffset: Int,
): Int {
    var target = destinationOffset
    var row = 0
    while (row < fullRows) {
        var base = sourceOffset + rowStart + row + depthStart * lda
        var step = 0
        while (step < depth) {
            destination[target] = source[base]
            destination[target + 1] = source[base + 1]
            destination[target + 2] = source[base + 2]
            target += 3
            base += lda
            step++
        }
        row += 3
    }
    return target
}

private fun packDirect4(
    source: DoubleArray,
    sourceOffset: Int,
    lda: Int,
    rowStart: Int,
    depthStart: Int,
    fullRows: Int,
    depth: Int,
    destination: DoubleArray,
    destinationOffset: Int,
): Int {
    var target = destinationOffset
    var row = 0
    while (row < fullRows) {
        var base = sourceOffset + rowStart + row + depthStart * lda
        var step = 0
        while (step < depth) {
            destination[target] = source[base]
            destination[target + 1] = source[base + 1]
            destination[target + 2] = source[base + 2]
            destination[target + 3] = source[base + 3]
            target += 4
            base += lda
            step++
        }
        row += 4
    }
    return target
}

private fun packDirect6(
    source: DoubleArray,
    sourceOffset: Int,
    lda: Int,
    rowStart: Int,
    depthStart: Int,
    fullRows: Int,
    depth: Int,
    destination: DoubleArray,
    destinationOffset: Int,
): Int {
    var target = destinationOffset
    var row = 0
    while (row < fullRows) {
        var base = sourceOffset + rowStart + row + depthStart * lda
        var step = 0
        while (step < depth) {
            destination[target] = source[base]
            destination[target + 1] = source[base + 1]
            destination[target + 2] = source[base + 2]
            destination[target + 3] = source[base + 3]
            destination[target + 4] = source[base + 4]
            destination[target + 5] = source[base + 5]
            target += 6
            base += lda
            step++
        }
        row += 6
    }
    return target
}

private fun packDirect8(
    source: DoubleArray,
    sourceOffset: Int,
    lda: Int,
    rowStart: Int,
    depthStart: Int,
    fullRows: Int,
    depth: Int,
    destination: DoubleArray,
    destinationOffset: Int,
): Int {
    var target = destinationOffset
    var row = 0
    while (row < fullRows) {
        var base = sourceOffset + rowStart + row + depthStart * lda
        var step = 0
        while (step < depth) {
            destination[target] = source[base]
            destination[target + 1] = source[base + 1]
            destination[target + 2] = source[base + 2]
            destination[target + 3] = source[base + 3]
            destination[target + 4] = source[base + 4]
            destination[target + 5] = source[base + 5]
            destination[target + 6] = source[base + 6]
            destination[target + 7] = source[base + 7]
            target += 8
            base += lda
            step++
        }
        row += 8
    }
    return target
}

private fun packDirectGeneric(
    source: DoubleArray,
    sourceOffset: Int,
    lda: Int,
    rowStart: Int,
    depthStart: Int,
    fullRows: Int,
    depth: Int,
    destination: DoubleArray,
    destinationOffset: Int,
    group: Int,
): Int {
    var target = destinationOffset
    var row = 0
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
    return target
}

private fun packRemainder(
    source: DoubleArray,
    sourceOffset: Int,
    lda: Int,
    transpose: Boolean,
    rowOrigin: Int,
    depthStart: Int,
    present: Int,
    depth: Int,
    destination: DoubleArray,
    destinationOffset: Int,
    group: Int,
) {
    var target = destinationOffset
    if (transpose) {
        var base = sourceOffset + depthStart + rowOrigin * lda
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
    } else {
        var base = sourceOffset + rowOrigin + depthStart * lda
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
