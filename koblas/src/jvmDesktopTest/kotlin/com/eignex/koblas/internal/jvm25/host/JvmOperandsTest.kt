package com.eignex.koblas.internal.jvm25.host

import com.eignex.koblas.*
import java.lang.foreign.Arena
import java.lang.foreign.ValueLayout.JAVA_DOUBLE
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals

class JvmOperandsTest {
    @Test
    fun `matrix staging omits unstored entries and implicit diagonals`() {
        for ((label, lower, unitDiag) in matrixShapes) {
            for ((rows, columns) in listOf(0 to 3, 3 to 0, 2 to 4, 4 to 2)) {
                val offset = 2
                val lda = rows + 2
                val values = DoubleArray(offset + lda * columns) { Double.NaN }
                val expected = DoubleArray(maxOf(1, rows * columns))
                for (j in 0 until columns) {
                    for (i in 0 until rows) {
                        if (stored(lower, unitDiag, i, j)) {
                            val value = 1.0 + i + j * rows
                            values[offset + i + j * lda] = value
                            expected[i + j * rows] = value
                        }
                    }
                }

                Arena.ofConfined().use { arena ->
                    val native = arena.stageMatrix(values, offset, rows, columns, lda, lower, unitDiag)

                    assertContentEquals(expected, native.segment.toArray(JAVA_DOUBLE), "$label ${rows}x$columns")
                }
            }
        }
    }

    @Test
    fun `matrix writeback preserves unstored entries implicit diagonals and padding`() {
        for ((label, lower, unitDiag) in matrixShapes) {
            for ((rows, columns) in listOf(0 to 3, 3 to 0, 2 to 4, 4 to 2)) {
                val offset = 2
                val lda = rows + 2
                val values = DoubleArray(offset + lda * columns) { -0.0 }
                val expected = values.copyOf()
                for (j in 0 until columns) {
                    for (i in 0 until rows) {
                        if (stored(lower, unitDiag, i, j)) expected[offset + i + j * lda] = 1.0 + i + j * rows
                    }
                }

                Arena.ofConfined().use { arena ->
                    val native = arena.stageMatrix(values, offset, rows, columns, lda, lower, unitDiag, read = false)
                    for (index in 0 until rows * columns) {
                        native.segment.setAtIndex(JAVA_DOUBLE, index.toLong(), 1.0 + index)
                    }
                    native.writeBack()
                }

                assertContentEquals(expected, values, "$label ${rows}x$columns")
            }
        }
    }

    private val matrixShapes = listOf(
        Triple("General", null, false),
        Triple("Lower", true, false),
        Triple("Upper", false, false),
        Triple("UnitLower", true, true),
        Triple("UnitUpper", false, true),
    )

    private fun stored(lower: Boolean?, unitDiag: Boolean, row: Int, column: Int): Boolean = when {
        lower == null -> true
        lower && unitDiag -> row > column
        !lower && unitDiag -> row < column
        lower -> row >= column
        else -> row <= column
    }

    @Test
    fun `overwrite staging omits old vector entries`() {
        for (stride in listOf(1, -1, 3, -3)) {
            val vector = DenseVector.wrap(DoubleArray(12) { Double.NaN }, if (stride > 0) 1 else 7, 3, stride)

            Arena.ofConfined().use { arena ->
                val native = arena.stageVector(vector.values, vector.offset, vector.size, vector.stride, read = false)

                assertContentEquals(DoubleArray(3), native.segment.toArray(JAVA_DOUBLE), "stride $stride")
            }
        }
    }

    @Test
    fun `native allocation counts entries instead of the physical span`() {
        val storage = DoubleArray(2_005)
        for (stride in listOf(1_000, -1_000)) {
            val vector = DenseVector.wrap(storage, if (stride > 0) 2 else 2_002, 3, stride)

            Arena.ofConfined().use { arena ->
                val native = arena.stageVector(vector.values, vector.offset, vector.size, vector.stride)

                assertEquals(3L * JAVA_DOUBLE.byteSize(), native.segment.byteSize(), "stride $stride")
            }
        }
    }

    @Test
    fun `staging gathers entries in physical order and preserves traversal direction`() {
        for (stride in listOf(1, -1, 3, -3)) {
            val step = abs(stride)
            val storage = DoubleArray(2 * step + 5) { Double.NaN }
            val entries = doubleArrayOf(2.0, -5.0, 7.0)
            entries.forEachIndexed { index, value -> storage[2 + index * step] = value }
            val vector = DenseVector.wrap(storage, if (stride > 0) 2 else 2 + 2 * step, entries.size, stride)

            Arena.ofConfined().use { arena ->
                val native = arena.stageVector(vector.values, vector.offset, vector.size, vector.stride)

                assertContentEquals(entries, native.segment.toArray(JAVA_DOUBLE), "stride $stride")
                assertEquals(if (stride > 0) 1 else -1, native.increment, "stride $stride")
            }
        }
    }

    @Test
    fun `writeback scatters packed entries without changing gaps or padding`() {
        for (stride in listOf(1, -1, 3, -3)) {
            val step = abs(stride)
            val storage = DoubleArray(2 * step + 5) { it.toDouble() }
            val expected = storage.copyOf()
            val entries = doubleArrayOf(20.0, -50.0, 70.0)
            entries.forEachIndexed { index, value -> expected[2 + index * step] = value }
            val vector = DenseVector.wrap(storage, if (stride > 0) 2 else 2 + 2 * step, entries.size, stride)

            Arena.ofConfined().use { arena ->
                val native = arena.stageVector(vector.values, vector.offset, vector.size, vector.stride)
                entries.forEachIndexed { index, value -> native.segment.setAtIndex(JAVA_DOUBLE, index.toLong(), value) }
                native.writeBack()
            }

            assertContentEquals(expected, storage, "stride $stride")
        }
    }

    @Test
    fun `interleaved writebacks preserve both staged results`() {
        val storage = DoubleArray(12) { it.toDouble() }
        val expected = storage.copyOf()
        val first = DenseVector.wrap(storage, 1, 3, 3)
        val second = DenseVector.wrap(storage, 8, 3, -3)
        val firstEntries = doubleArrayOf(20.0, 30.0, 40.0)
        val secondEntries = doubleArrayOf(50.0, 60.0, 70.0)
        for (index in firstEntries.indices) {
            expected[1 + index * 3] = firstEntries[index]
            expected[2 + index * 3] = secondEntries[index]
        }

        Arena.ofConfined().use { arena ->
            val nativeFirst = arena.stageVector(first.values, first.offset, first.size, first.stride)
            val nativeSecond = arena.stageVector(second.values, second.offset, second.size, second.stride)
            for (index in firstEntries.indices) {
                nativeFirst.segment.setAtIndex(JAVA_DOUBLE, index.toLong(), firstEntries[index])
                nativeSecond.segment.setAtIndex(JAVA_DOUBLE, index.toLong(), secondEntries[index])
            }
            nativeFirst.writeBack()
            nativeSecond.writeBack()
        }

        assertContentEquals(expected, storage)
    }

    @Test
    fun `singletons normalize untraversed strides and write only their entry`() {
        for (stride in listOf(1, -1, Int.MAX_VALUE, Int.MIN_VALUE)) {
            val storage = doubleArrayOf(2.0, 3.0, 4.0)
            val vector = DenseVector.wrap(storage, 1, 1, stride)

            Arena.ofConfined().use { arena ->
                val native = arena.stageVector(vector.values, vector.offset, vector.size, vector.stride)
                assertEquals(JAVA_DOUBLE.byteSize(), native.segment.byteSize(), "stride $stride")
                assertEquals(1, native.increment, "stride $stride")
                assertEquals(3.0, native.segment.getAtIndex(JAVA_DOUBLE, 0L), "stride $stride")
                native.segment.setAtIndex(JAVA_DOUBLE, 0L, 5.0)
                native.writeBack()
            }

            assertContentEquals(doubleArrayOf(2.0, 5.0, 4.0), storage, "stride $stride")
        }
    }

    @Test
    fun `empty staging keeps a dummy allocation without touching storage`() {
        for (stride in listOf(1, -1, Int.MAX_VALUE, Int.MIN_VALUE)) {
            val storage = doubleArrayOf(2.0, 3.0, 4.0)
            val expected = storage.copyOf()
            val vector = DenseVector.wrap(storage, storage.size, 0, stride)

            Arena.ofConfined().use { arena ->
                val native = arena.stageVector(vector.values, vector.offset, vector.size, vector.stride)
                assertEquals(JAVA_DOUBLE.byteSize(), native.segment.byteSize(), "stride $stride")
                native.segment.setAtIndex(JAVA_DOUBLE, 0L, 5.0)
                native.writeBack()
            }

            assertContentEquals(expected, storage, "stride $stride")
        }
    }
}
