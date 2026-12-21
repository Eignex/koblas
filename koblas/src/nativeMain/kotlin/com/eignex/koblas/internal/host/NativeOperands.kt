@file:OptIn(kotlinx.cinterop.ExperimentalForeignApi::class)

package com.eignex.koblas.internal.host

import com.eignex.koblas.internal.storage.requireVectorWindow
import kotlinx.cinterop.CPointer
import kotlinx.cinterop.DoubleVar
import kotlinx.cinterop.Pinned
import kotlinx.cinterop.addressOf
import kotlinx.cinterop.usePinned

/** Pinned in place of an operand with no entries, so a zero extent has an address to carry. */
private val EMPTY_OPERAND = DoubleArray(1)

/** Pin [values] in place and pass the pointer to its lowest vector entry (or a placeholder when empty). */
internal inline fun <T> withPinnedVector(
    values: DoubleArray,
    offset: Int,
    size: Int,
    stride: Int,
    block: (CPointer<DoubleVar>) -> T,
): T {
    val storage = if (values.isEmpty()) EMPTY_OPERAND else values
    val index = if (storage === values && size > 0) baseIndex(offset, stride, size) else 0
    return storage.usePinned { pinned -> block(pinned.addressOf(index)) }
}

/** Pin [values] in place and pass the pointer to its first matrix entry and effective leading dimension. */
@Suppress("LongParameterList")
internal inline fun <T> withPinnedMatrix(
    values: DoubleArray,
    offset: Int,
    rows: Int,
    columns: Int,
    leadingDimension: Int,
    block: (CPointer<DoubleVar>, Int) -> T,
): T {
    val storage = if (values.isEmpty()) EMPTY_OPERAND else values
    val index = if (storage === values && rows > 0 && columns > 0) offset else 0
    return storage.usePinned { pinned -> block(pinned.addressOf(index), maxOf(1, leadingDimension)) }
}

/** The address of a raw run's lowest entry, once the whole run is checked to lie inside the pinned array. */
internal fun Pinned<DoubleArray>.runAddress(offset: Int, stride: Int, size: Int): CPointer<DoubleVar> {
    requireVectorWindow(get().size, offset, size, stride, "vector")
    return addressOf(baseIndex(offset, stride, size))
}
