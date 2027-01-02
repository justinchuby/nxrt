plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

kotlin {
    compilerOptions.jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17)
}

val driftDir = providers.gradleProperty("nxrtDriftDir")

android {
    namespace = "ai.nxrt.playground"
    compileSdk = 35
    if (project == rootProject) {
        // The published AAR already contains the stripped JNI library.
        packaging.jniLibs.keepDebugSymbols += "**/libnxrt_jni.so"
    } else {
        ndkVersion = "28.2.13676358"
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    defaultConfig {
        applicationId = "ai.nxrt.playground"
        missingDimensionStrategy("capabilities", "hubTextWorkflow")
        minSdk = 26
        ndk { abiFilters += "arm64-v8a" }
        targetSdk = 35
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        buildConfigField("boolean", "BUNDLED_DRIFT_GLES", driftDir.isPresent.toString())
        versionCode = 1
        versionName = "0.1"
    }
    buildFeatures {
        compose = true
        buildConfig = true
    }
    androidResources { noCompress += "wav" }
    sourceSets["androidTest"].assets.srcDir("../../native/tests")
    sourceSets["main"].assets.srcDir(layout.buildDirectory.dir("fixture"))
    sourceSets["main"].resources.srcDir("../../catalog/workflows")
}

// Bundle only these three trusted native libraries, never an arbitrary download tree.
if (driftDir.isPresent) {
    val libs = listOf("libnxrt_ep_drift.so", "libnxrt_drift_opengl_es.so", "libc++_shared.so")
        .map { file(driftDir.get()).resolve(it) }
    val checkDrift by tasks.registering(Exec::class) {
        inputs.files(libs)
        commandLine("python3", "../android_elf.py", *libs.toTypedArray())
    }
    val bundleDrift by tasks.registering(Sync::class) {
        dependsOn(checkDrift)
        from(libs)
        into(layout.buildDirectory.dir("drift/arm64-v8a"))
    }
    android.sourceSets["main"].jniLibs.srcDir(layout.buildDirectory.dir("drift"))
    tasks.named("preBuild") { dependsOn(bundleDrift) }
}

val copyFixture by tasks.registering(Sync::class) {
    from("../../native/relu.onnx.textproto")
    from("../../native/chat.nxrtpackage")
    from("../../native/external.nxrtpackage")
    from("../../native/accumulator.onnx.textproto")
    from("../../native/history.onnx.textproto")
    from("../../catalog/mnist.json")
    from("../../catalog") {
        include("mms.json", "mms_vocab.json", "mnli.json", "mnli_tokenizer.json", "kolam.json", "u2netp.json", "tiny.json", "tiny_tokenizer.json")
        include("cohere.json", "cohere_features.onnx.textproto")
        include("replay_cases.json", "starling.json", "starling_features.onnx.textproto")
        include("nemo.json", "nemo_features.onnx.textproto", "nemo_tokens.txt", "brother.wav", "Speech-Credits.txt")
    }
    from("../../catalog/mobilenet.json", "../../catalog/mobilenet_input.onnx.textproto", "../../catalog/synset.txt",
         "../../catalog/chelsea.png", "../../catalog/ONNX-Models-LICENSE.txt")
    into(layout.buildDirectory.dir("fixture"))
}
tasks.named("preBuild") { dependsOn(copyFixture) }

dependencies {
    androidTestImplementation(platform("androidx.compose:compose-bom:2025.05.01"))
    androidTestImplementation("androidx.compose.ui:ui-test-junit4")
    androidTestImplementation("androidx.test:runner:1.6.2")
    androidTestImplementation("androidx.test.ext:junit:1.2.1")
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.json:json:20250517")
    if (project == rootProject) {
        implementation("ai.nxrt:nxrt-hub-text-workflow:${providers.gradleProperty("nxrtVersion").get()}")
    } else {
        implementation(project(":"))
    }
    implementation("androidx.camera:camera-camera2:1.4.2")
    implementation("androidx.camera:camera-lifecycle:1.4.2")
    implementation("androidx.activity:activity-compose:1.10.1")
    implementation(platform("androidx.compose:compose-bom:2025.05.01"))
    implementation("androidx.compose.material3:material3")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.10.2")
}

tasks.withType<Test>().configureEach {
    if (System.getenv("NXRT_MNIST_MODEL") != null || System.getenv("NXRT_CATALOG_ROOT") != null) {
        outputs.upToDateWhen { false }
        jvmArgs("-Xcheck:jni", "-Djava.library.path=" + file("../../../target/debug").absolutePath)
    }
    inputs.file("../../catalog/mnist.json")
}
