pluginManagement {
    repositories {
        google()
        mavenCentral()
        gradlePluginPortal()
    }
}
dependencyResolutionManagement {
    repositories {
        exclusiveContent {
            forRepository { maven { url = uri(providers.gradleProperty("sdkRepo").get()) } }
            filter { includeGroup("ai.nxrt") }
        }
        google()
        mavenCentral()
    }
}
rootProject.name = "consumer"
