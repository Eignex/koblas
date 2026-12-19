package com.eignex.koblas.internal.storage

import kotlin.test.Test
import kotlin.test.assertEquals

class PooledBuffersTest {
    @Test
    fun `eviction uses the most recent return of each length`() {
        val pool = BufferPool()
        val first = pool.take(1)
        val second = pool.take(1)
        pool.release(first)
        pool.release(second)
        for (length in 2..MAX_IDLE_LENGTHS) pool.release(pool.take(length))
        pool.release(pool.take(1))

        pool.release(pool.take(MAX_IDLE_LENGTHS + 1))

        assertEquals(2, pool.available(1), "a recently returned length was evicted")
        assertEquals(0, pool.available(2), "the least recently returned length was retained")
        assertEquals(MAX_IDLE_LENGTHS, pool.idleLengths())
    }
}
