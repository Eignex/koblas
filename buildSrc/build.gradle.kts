plugins { `kotlin-dsl` }

val kbuildVersion = "1.4.0"

repositories {
    ivy {
        url = uri("https://github.com/Eignex/kbuild/releases/download")
        patternLayout { artifact("v[revision]/[artifact]-[revision](-[classifier]).[ext]") }
        metadataSources { gradleMetadata() }
        content { includeModule("com.eignex", "kbuild") }
    }
    gradlePluginPortal()
    mavenCentral()
}

dependencies {
    // Request runtimeElements so kbuild's plugin dependencies (e.g. kotlin-gradle-plugin) are visible to convention scripts.
    implementation("com.eignex:kbuild:$kbuildVersion") {
        attributes {
            attribute(Usage.USAGE_ATTRIBUTE, objects.named(Usage.JAVA_RUNTIME))
        }
    }
}
