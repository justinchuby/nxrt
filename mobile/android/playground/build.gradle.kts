plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    namespace = "ai.nxrt.playground"
    compileSdk = 35
    defaultConfig {
        applicationId = "ai.nxrt.playground"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "0.1"
    }
    buildFeatures { compose = true }
    sourceSets["main"].assets.srcDir(layout.buildDirectory.dir("fixture"))
}

val copyFixture by tasks.registering(Sync::class) {
    from("../../native/relu.onnx.textproto")
    into(layout.buildDirectory.dir("fixture"))
}
tasks.named("preBuild") { dependsOn(copyFixture) }

dependencies {
    implementation(project(":"))
    implementation("androidx.activity:activity-compose:1.10.1")
    implementation(platform("androidx.compose:compose-bom:2025.05.01"))
    implementation("androidx.compose.material3:material3")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.10.2")
}
