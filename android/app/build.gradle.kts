plugins {
    alias(libs.plugins.android.application)
}
kotlin {
    compilerOptions {
        freeCompilerArgs.add("-Xskip-metadata-version-check")
    }
}

android {
    packaging {
        jniLibs { useLegacyPackaging = true }
    }
    dynamicFeatures.add(":litert_npu_runtime_libraries:qualcomm_runtime_common")
    dynamicFeatures.add(":litert_npu_runtime_libraries:qualcomm_runtime_htp")
    dynamicFeatures.add(":litert_npu_runtime_libraries:qualcomm_runtime_v79")

    androidResources{
        noCompress += "tflite"
        ignoreAssetsPatterns += "*.pt"
    }
    namespace = "com.example.myapplication"
    compileSdk {
        version = release(37)
    }

    defaultConfig {
        ndk { abiFilters += "arm64-v8a" }
        applicationId = "com.example.myapplication"
        minSdk = 31
        targetSdk = 37
        versionCode = 1
        versionName = "1.0"

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }

    buildTypes {
        release {
            optimization {
                enable = true
                packageScope = setOf("androidx.**", "kotlin.**", "kotlinx.**")
            }
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_11
        targetCompatibility = JavaVersion.VERSION_11
    }
}

dependencies {
    val cameraxVersion = "1.3.4"
    implementation(project(":litert_npu_runtime_libraries:runtime_strings"))
    implementation("androidx.camera:camera-view:${cameraxVersion}")
    implementation("com.google.ai.edge.litert:litert:2.3.0")
    implementation("com.google.ai.edge.litert:litert-gpu:2.3.0")
    implementation("androidx.camera:camera-core:$cameraxVersion")
    implementation("androidx.camera:camera-camera2:$cameraxVersion")
    implementation("androidx.camera:camera-lifecycle:$cameraxVersion")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.8.7")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.8.1")
    implementation(libs.androidx.activity.ktx)
    implementation(libs.androidx.appcompat)
    implementation(libs.androidx.constraintlayout)
    implementation(libs.androidx.core.ktx)
    implementation(libs.material)
    testImplementation(libs.junit)
    androidTestImplementation(libs.androidx.espresso.core)
    androidTestImplementation(libs.androidx.junit)
}