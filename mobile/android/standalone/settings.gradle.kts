// Extract sample/ alongside ai/ in the verified Maven snapshot.
pluginManagement {
    repositories {
        google()
        mavenCentral()
        gradlePluginPortal()
    }
    plugins {
        id("com.android.application") version "8.10.1"
        id("org.jetbrains.kotlin.android") version "2.2.21"
        id("org.jetbrains.kotlin.plugin.compose") version "2.2.21"
    }
}
dependencyResolutionManagement {
    repositories {
        exclusiveContent {
            forRepository { maven { url = uri(rootDir.resolve("../../..")) } }
            filter { includeGroup("ai.nxrt") }
        }
        google()
        mavenCentral()
    }
}
rootProject.name = "Playground"
