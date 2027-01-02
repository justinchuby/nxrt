plugins {
    `maven-publish`
    id("com.android.application") version "8.10.1" apply false
    id("org.jetbrains.kotlin.plugin.compose") version "2.2.21" apply false
    id("com.android.library") version "8.10.1"
    id("org.jetbrains.kotlin.android") version "2.2.21"
}

kotlin {
    compilerOptions.jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17)
}

android {
    namespace = "ai.nxrt"
    compileSdk = 35
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    ndkVersion = "28.2.13676358"
    defaultConfig {
        minSdk = 26
        ndk { abiFilters += "arm64-v8a" }
        externalNativeBuild {
            cmake { arguments += "-DANDROID_STL=c++_static" }
        }
        consumerProguardFiles("consumer-rules.pro")
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }
    flavorDimensions += "capabilities"
    productFlavors {
        create("core") { dimension = "capabilities" }
        create("hub") {
            dimension = "capabilities"
            externalNativeBuild { cmake { arguments += "-DNXRT_HUB=ON" } }
        }
        create("text") {
            dimension = "capabilities"
            externalNativeBuild { cmake { arguments += "-DNXRT_TEXT=ON" } }
        }
        create("hubText") {
            dimension = "capabilities"
            externalNativeBuild { cmake { arguments += listOf("-DNXRT_TEXT=ON", "-DNXRT_HUB=ON") } }
        }
        create("workflow") {
            dimension = "capabilities"
            externalNativeBuild { cmake { arguments += "-DNXRT_WORKFLOW=ON" } }
        }
        create("hubTextWorkflow") {
            dimension = "capabilities"
            externalNativeBuild {
                cmake { arguments += listOf("-DNXRT_TEXT=ON", "-DNXRT_HUB=ON", "-DNXRT_WORKFLOW=ON") }
            }
        }
    }
    sourceSets["hubTextWorkflow"].java.srcDirs("src/hub/kotlin", "src/text/kotlin", "src/workflow/kotlin")
    sourceSets["hubText"].java.srcDirs("src/hub/kotlin", "src/text/kotlin")
    externalNativeBuild {
        cmake {
            path = file("CMakeLists.txt")
            version = "3.22.1"
        }
    }
    publishing {
        singleVariant("workflowRelease") { withSourcesJar() }
        singleVariant("hubTextWorkflowRelease") { withSourcesJar() }
        singleVariant("coreRelease") { withSourcesJar() }
        singleVariant("hubRelease") { withSourcesJar() }
        singleVariant("textRelease") { withSourcesJar() }
        singleVariant("hubTextRelease") { withSourcesJar() }
    }
    sourceSets["androidTest"].apply {
        java.srcDir("src/check/kotlin")
        assets.srcDir("../native")
    }
}

dependencies {
    add("hubImplementation", "org.jetbrains.kotlinx:kotlinx-coroutines-core:1.10.2")
    add("hubTextImplementation", "org.jetbrains.kotlinx:kotlinx-coroutines-core:1.10.2")
    add("workflowApi", "org.jetbrains.kotlinx:kotlinx-coroutines-core:1.10.2")
    add("hubTextWorkflowApi", "org.jetbrains.kotlinx:kotlinx-coroutines-core:1.10.2")
    androidTestImplementation("androidx.test:runner:1.6.2")
    androidTestImplementation("androidx.test.ext:junit:1.2.1")
}

// Stage only into this build's output. No remote repository or credentials.
val sdkVersion = providers.gradleProperty("nxrtVersion")
if (sdkVersion.isPresent) {
    publishing {
        repositories {
            maven {
                name = "staging"
                url = layout.buildDirectory.dir("maven").get().asFile.toURI()
            }
        }
    }
    afterEvaluate {
        listOf("core", "hub", "text", "hubText", "workflow", "hubTextWorkflow").forEach { variant ->
            publishing.publications.create<MavenPublication>(variant) {
                groupId = "ai.nxrt"
                artifactId = "nxrt-" + variant.replace("hubText", "hub-text").replace("Workflow", "-workflow")
                version = sdkVersion.get()
                from(components["${variant}Release"])
                pom {
                    name.set("NXRT Android $variant")
                    description.set("In-process Native ONNX inference for Android arm64-v8a")
                    url.set("https://github.com/justinchuby/nxrt")
                    licenses {
                        license {
                            name.set("MIT")
                            url.set("https://opensource.org/license/mit/")
                        }
                    }
                }
            }
        }
    }
}
