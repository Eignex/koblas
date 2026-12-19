package com.eignex.koblas;

final class JavaInteropSmoke {
    private JavaInteropSmoke() {}

    static void run() {
        double[] matrix = new double[] {2.0, 1.0, 1.0, 3.0};
        double[] identity = new double[] {1.0, 0.0, 0.0, 1.0};
        double[] vector = new double[] {3.0, 5.0};

        double[] product = new double[4];
        Koblas.getDefault().gemm(2, 2, 2, 1.0, matrix, false, identity, false, 0.0, product, 0, 2, 0, 2, 0, 2);
        double[] result = new double[2];
        Koblas.getDefault().gemv(2, 2, 1.0, product, vector, 0.0, result, false, 0, 2, 0, 1, 0, 1);
        assertArrayEquals(new double[] {11.0, 18.0}, result);
        assertEquals(34.0, Koblas.getDefault().dot(2, vector, vector, 0, 1, 0, 1));
        assertEquals(8.0, Koblas.getDefault().asum(2, vector, 0, 1));

        Koblas.getDefault().scale(2, 2.0, vector, 0, 1);
        assertArrayEquals(new double[] {6.0, 10.0}, vector);

        KoblasEngine engine = KoblasEngine.getScalar();
        double[] padded = new double[25];
        engine.gemm(2, 2, 2, 1.0, matrix, false, identity, false, 0.0, padded, 0, 2, 0, 2, 6, 5);
        assertEquals(2.0, padded[6]);
        assertEquals(3.0, padded[12]);

        double[] reverseInput = new double[] {5.0, 0.0, 3.0};
        double[] outputBuffer = new double[] {-7.0, -7.0, -7.0, -7.0, -7.0};
        engine.gemv(2, 2, 1.0, matrix, reverseInput, 0.0, outputBuffer, false, 0, 2, 2, -2, 3, -2);
        assertArrayEquals(new double[] {-7.0, 18.0, -7.0, 11.0, -7.0}, outputBuffer);

        double[] rotatedX = new double[] {3.0};
        double[] rotatedY = new double[] {4.0};
        // The rotation that takes (3, 4) to (5, 0); only the first is exact in binary, and this asserts bits.
        engine.rot(1, rotatedX, rotatedY, 0.6, 0.8, 0, 1, 0, 1);
        assertEquals(5.0, rotatedX[0]);

        if (Koblas.getDefault() == null || KoblasEngine.getScalar() == null) {
            throw new AssertionError("Java engine accessors must return engines");
        }
        if (Koblas.getDefault().getProviders().isEmpty()) {
            throw new AssertionError("Java engine inspection must report providers");
        }
    }

    private static void assertArrayEquals(double[] expected, double[] actual) {
        if (expected.length != actual.length) {
            throw new AssertionError("array lengths differ");
        }
        for (int index = 0; index < expected.length; index++) {
            assertEquals(expected[index], actual[index]);
        }
    }

    private static void assertEquals(double expected, double actual) {
        if (Double.doubleToLongBits(expected) != Double.doubleToLongBits(actual)) {
            throw new AssertionError("expected " + expected + ", got " + actual);
        }
    }
}
