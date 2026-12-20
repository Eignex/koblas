package com.eignex.koblas

/** Thrown when an operand has invalid dimensions or its window exceeds the array bounds. */
public class DimensionMismatch(message: String) : IllegalArgumentException(message)
