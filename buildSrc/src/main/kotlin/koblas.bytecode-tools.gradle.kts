plugins { java }

repositories { mavenCentral() }

java { toolchain.languageVersion.set(JavaLanguageVersion.of(25)) }

// Keep JDK 25 classes off the Gradle daemon's classpath when it runs on an older JDK.
sourceSets {
    main { java.setSrcDirs(listOf("buildSrc/src/bytecode/java")) }
    test { java.setSrcDirs(listOf("buildSrc/src/bytecodeTest/java")) }
}

tasks.jar { archiveBaseName.set("bytecode-tools") }

dependencies {
    testImplementation("org.junit.jupiter:junit-jupiter:6.1.3")
    testImplementation("org.jetbrains.kotlin:kotlin-stdlib:2.4.21")
    testRuntimeOnly("org.junit.platform:junit-platform-launcher:6.1.3")
}

tasks.test { useJUnitPlatform() }
