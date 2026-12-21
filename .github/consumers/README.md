# Published consumers

These independent Gradle builds resolve staged Maven publications from `koblas/build/staging-repo`
rather than project sources. Both share [ConsumerCheck.kt](shared/com/eignex/koblas/consumer/ConsumerCheck.kt),
exercising repeated transpose products, reused buffers, padded submatrices, and negative strides on
both `koblas` and `KoblasEngine.scalar`.

## Android

The library publishes one JVM target; the Android application validates AGP resolution, ordinary D8
and shrinking R8 builds at minSdk 24, and ART execution with no native code.

From the repository root, with an Android SDK configured:

```sh
./gradlew :koblas:publishJvmPublicationToLocalStagingRepository \
  :koblas:publishKotlinMultiplatformPublicationToLocalStagingRepository -PciVersion=0.0.0-consumer
./gradlew -p .github/consumers/android --refresh-dependencies assembleDebug assembleRelease
./gradlew -p .github/consumers/android connectedDebugAndroidTest
./gradlew -p .github/consumers/android connectedReleaseAndroidTest -Pconsumer.buildType=release
bash .github/scripts/verify-test-results.sh \
  .github/consumers/android/build/outputs/androidTest-results/connected/debug \
  .github/consumers/android/build/outputs/androidTest-results/connected/release
```

Device tests use Java method names so their test APK remains compatible with API 24 DEX.

## iOS

Links static frameworks for arm64 device and simulator and runs the shared check on an arm64 iOS
simulator (requires macOS and Xcode):

```sh
./gradlew :koblas:publishKotlinMultiplatformPublicationToLocalStagingRepository \
  :koblas:publishIosArm64PublicationToLocalStagingRepository \
  :koblas:publishIosSimulatorArm64PublicationToLocalStagingRepository -PciVersion=0.0.0-consumer
./gradlew -p .github/consumers/ios --refresh-dependencies iosSimulatorArm64Test \
  linkDebugFrameworkIosArm64 linkDebugFrameworkIosSimulatorArm64
bash .github/scripts/verify-test-results.sh .github/consumers/ios/build/test-results/iosSimulatorArm64Test
```

Pass `-PiosSimulatorDevice=<simulator-uuid>` to select an installed simulator. CI passes its staged
version with `-Pconsumer.version=VERSION` instead of refreshing dependencies.
