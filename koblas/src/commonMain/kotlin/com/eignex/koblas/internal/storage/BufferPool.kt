package com.eignex.koblas.internal.storage

/**
 * Call-local temporary [DoubleArray] buffers lent by exact length and retained under a bound on idle lengths.
 *
 * [MAX_IDLE_LENGTHS] accommodates repeated shapes within one blocked Level 3 routine; evicting the least
 * recently returned length bounds retention across changing shapes.
 */
internal class BufferPool {
    private val idle = ArrayList<DoubleArray>()

    inline fun <T> withBuffer(size: Int, block: (DoubleArray) -> T): T {
        val index = idleWithSize(size)
        val buffer = if (index >= 0) idle.removeAt(index) else DoubleArray(size)
        try {
            return block(buffer)
        } finally {
            makeRoomFor(size)
            idle += buffer
        }
    }

    fun available(size: Int): Int {
        var count = 0
        for (i in idle.indices) if (idle[i].size == size) count++
        return count
    }

    fun idleLengths(): Int {
        var count = 0
        for (i in idle.indices) if (isLastReturn(i)) count++
        return count
    }

    /** Only the last buffer of each length determines its position in eviction order. */
    private fun isLastReturn(index: Int): Boolean {
        val size = idle[index].size
        for (i in index + 1 until idle.size) if (idle[i].size == size) return false
        return true
    }

    private fun makeRoomFor(size: Int) {
        if (idle.size < MAX_IDLE_LENGTHS || idleWithSize(size) >= 0 || idleLengths() < MAX_IDLE_LENGTHS) return
        var first = 0
        while (!isLastReturn(first)) first++
        val oldest = idle[first].size
        for (i in idle.lastIndex downTo 0) if (idle[i].size == oldest) idle.removeAt(i)
    }

    /** Search from the end for LIFO cache warmth and minimal list shifting. */
    private fun idleWithSize(size: Int): Int {
        for (i in idle.lastIndex downTo 0) if (idle[i].size == size) return i
        return -1
    }
}

/** Distinct idle lengths retained per pool. */
internal const val MAX_IDLE_LENGTHS = 8

private val EMPTY_BUFFER = DoubleArray(0)

/** One-off windows allocate directly. A zero extent skips both allocation and pooling. */
internal inline fun <T> BufferPool?.borrow(size: Int, block: (DoubleArray) -> T): T = when {
    size == 0 -> block(EMPTY_BUFFER)
    this == null -> block(DoubleArray(size))
    else -> withBuffer(size, block)
}
