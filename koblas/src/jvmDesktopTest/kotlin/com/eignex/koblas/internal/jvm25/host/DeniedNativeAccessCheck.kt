package com.eignex.koblas.internal.jvm25.host

import com.eignex.koblas.KoblasEngine
import com.eignex.koblas.Vendor
import kotlin.test.assertFailsWith
import kotlin.test.assertNull

/** Runs with native access denied, independently of the vendor tests that enable it. */
internal object DeniedNativeAccessCheck {
    @JvmStatic
    fun main(args: Array<String>) {
        for (vendor in Vendor.entries) {
            assertNull(KoblasEngine.vendor(vendor))
            assertNull(KoblasEngine.exactVendor(vendor))
            assertFailsWith<IllegalStateException> { KoblasEngine.select(vendor.vendorName) }
        }
    }
}
