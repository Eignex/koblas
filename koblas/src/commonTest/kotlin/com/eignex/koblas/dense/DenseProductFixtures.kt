package com.eignex.koblas.dense

import com.eignex.koblas.internal.kernels.*
import com.eignex.koblas.koblas

// Leave a partial tile regardless of the backend width.
internal fun blockedOrder(products: PackedProductKernels): Int = 4 * maxOf(products.tileRows, products.tileColumns) + 1

internal fun blockedDepth(products: PackedProductKernels, order: Int): Int {
    var depth = 8
    while (depth < MAXIMUM_FIXTURE_DEPTH && !products.packsProduct(order, order, depth)) {
        depth *= 2
    }
    return depth
}

// Bound the search in case a backend never packs.
private const val MAXIMUM_FIXTURE_DEPTH = 4096

internal fun packedSquareOrder(products: PackedProductKernels): Int {
    var order = blockedOrder(products)
    while (order < MAXIMUM_FIXTURE_ORDER && !products.packsProduct(order, order, order)) {
        order += products.tileRows
    }
    return order
}

private const val MAXIMUM_FIXTURE_ORDER = 512
