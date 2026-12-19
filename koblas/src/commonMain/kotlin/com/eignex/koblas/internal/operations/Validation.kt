@file:Suppress("LongParameterList") // Primitive BLAS extents.

package com.eignex.koblas.internal.operations

import com.eignex.koblas.internal.storage.requireShape

internal fun requireNonNegative(value: Int, what: String) {
    requireShape(value >= 0) { "$what must be nonnegative, got $value" }
}
