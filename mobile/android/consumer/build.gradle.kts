plugins {
    id("com.android.application") version "8.10.1"
    id("org.jetbrains.kotlin.android") version "2.2.21"
}

kotlin {
    compilerOptions.jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17)
}

android {
    namespace = "ai.nxrt.consumer"
    compileSdk = 35
    defaultConfig {
        minSdk = 26
        targetSdk = 35
        applicationId = "ai.nxrt.consumer"
        buildConfigField("String", "SDK_VERSION", "\"${providers.gradleProperty("sdkVersion").get()}\"")
    }
    buildFeatures { buildConfig = true }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    flavorDimensions += "sdk"
    productFlavors {
        create("missingJni") { dimension = "sdk" }
        create("empty") { dimension = "sdk" }
        create("workflow") { dimension = "sdk" }
        create("hubTextWorkflow") { dimension = "sdk" }
        create("core") { dimension = "sdk" }
        create("hub") { dimension = "sdk" }
        create("text") { dimension = "sdk" }
        create("hubText") { dimension = "sdk" }
    }
    listOf("core", "hub", "text", "hubText", "workflow", "hubTextWorkflow").forEach { variant ->
        sourceSets[variant].apply {
            java.srcDir("src/sdkChecks/kotlin")
            assets.srcDir("src/sdkChecks/assets")
        }
    }
    for (variant in listOf("hub", "hubTextWorkflow")) {
        sourceSets[variant].java.srcDir("src/packageChecks/kotlin")
    }
    sourceSets["hub"].java.srcDir("src/hubChecks/kotlin")
    sourceSets["text"].java.srcDir("src/textChecks/kotlin")
    listOf("workflow", "hubTextWorkflow").forEach { variant ->
        sourceSets[variant].apply {
            if (variant == "workflow") manifest.srcFile("src/workflowChecks/AndroidManifest.xml")
            java.srcDir("src/workflowChecks/kotlin")
            assets.srcDir("src/workflowChecks/assets")
        }
    }
    sourceSets["hubTextWorkflow"].apply {
        java.srcDirs("src/hubChecks/kotlin", "src/textChecks/kotlin")
        assets.srcDir("src/hub/assets")
    }
    sourceSets["hubText"].apply {
        java.srcDirs("src/hubChecks/kotlin", "src/textChecks/kotlin")
        assets.srcDir("src/hub/assets")
    }
    // The AAR is already stripped. No app-side CMake or NDK build.
    packaging.jniLibs.keepDebugSymbols += "**/libnxrt_jni.so"
    buildTypes {
        release {
            isMinifyEnabled = true
            signingConfig = signingConfigs.getByName("debug")
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"))
        }
    }
}

androidComponents.onVariants(androidComponents.selector().withFlavor("sdk" to "missingJni")) {
    it.packaging.jniLibs.excludes.add("**/libnxrt_jni.so")
}

dependencies {
    val version = providers.gradleProperty("sdkVersion").get()
    add("missingJniImplementation", "ai.nxrt:nxrt-hub-text-workflow:$version")
    add("workflowImplementation", "ai.nxrt:nxrt-workflow:$version")
    add("hubTextWorkflowImplementation", "ai.nxrt:nxrt-hub-text-workflow:$version")
    add("coreImplementation", "ai.nxrt:nxrt-core:$version")
    add("textImplementation", "ai.nxrt:nxrt-text:$version")
    add("hubTextImplementation", "ai.nxrt:nxrt-hub-text:$version")
    add("hubImplementation", "ai.nxrt:nxrt-hub:$version")
    add("hubImplementation", "org.jetbrains.kotlinx:kotlinx-coroutines-core:1.10.2")
}

// Check the standalone app's complete resolved graph, including transitive
// modules that never appear in the SDK's POM. Record exact selected versions.
tasks.register("verifySdkDependencies") {
    val version = providers.gradleProperty("sdkVersion").get()
    val variants = android.productFlavors.names - setOf("empty", "missingJni")
    val report = layout.buildDirectory.file("sdk-dependencies.txt")
    doLast {
        val lines = mutableListOf<String>()
        for (variant in variants.sorted()) {
            val artifact = variant.replace("hubText", "hub-text").replace("Workflow", "-workflow")
            val expected = mutableSetOf(
                "ai.nxrt:nxrt-$artifact:$version",
                "org.jetbrains.kotlin:kotlin-stdlib",
                "org.jetbrains:annotations",
            )
            if ("hub" in artifact || "workflow" in artifact) {
                for (module in listOf("core", "core-jvm", "bom")) {
                    expected.add("org.jetbrains.kotlinx:kotlinx-coroutines-$module")
                }
            }
            val runtime = configurations.getByName("${variant}ReleaseRuntimeClasspath")
            val graph = runtime.incoming.resolutionResult
            val modules = graph.allComponents.filter { it.id != graph.root.id }.map {
                val id = it.id
                check(id is org.gradle.api.artifacts.component.ModuleComponentIdentifier) {
                    "$variant contains an unexpected project dependency $id"
                }
                id
            }
            val actual = modules.map {
                if (it.group == "ai.nxrt") it.displayName else "${it.group}:${it.module}"
            }.toSet()
            check(actual == expected) {
                "$variant runtime dependencies changed. Added ${actual - expected}, missing ${expected - actual}"
            }
            lines.addAll(modules.map { "$variant ${it.displayName}" }.sorted())
        }
        report.get().asFile.apply {
            parentFile.mkdirs()
            writeText(lines.joinToString("\n", postfix = "\n"))
        }
        lines.forEach { logger.lifecycle(it) }
    }
}
