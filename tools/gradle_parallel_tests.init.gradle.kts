/*
 * Parallel Gradle Test Init Script for SlimeVR-Server (SHARK workflow)
 *
 * Keeps SlimeVR-Server/server/core/build.gradle.kts untouched while executing
 * JUnit test classes across parallel JVM forks.
 *
 * Hardware headroom standard (1 physical core free):
 *   - x86/SMT hosts: ceiling is (availableProcessors / 2 - 1), capped at 14
 *     (leaving >= 1 physical core / 2 SMT threads free for OS & audio/tools).
 *   - ARM64 hosts (no SMT, e.g. DGX Spark GB10): ceiling is (availableProcessors - 1),
 *     capped at 14 for JVM forks (leaving >= 1 core free, keeping :8002 untouched).
 *   - Default forks cap at 8 (matching the current critical-path floor while
 *     avoiding 15-JVM JIT/GC contention on inline latency assertions); pass
 *     -PtestForks=N (up to ceiling, e.g. -PtestForks=14) to scale further.
 *
 * Usage (Tier 1 cached incremental dev / pre-gate run - default):
 *   ./gradlew --init-script "E:\Development\SlimeVR\Inverse Kinematic Heading Recovery\tools\gradle_parallel_tests.init.gradle.kts" :server:core:test :server:desktop:test -PexcludeSoak
 *
 * Force re-run of tests ONLY without recompiling Kotlin/Java:
 *   ./gradlew --init-script "E:\Development\SlimeVR\Inverse Kinematic Heading Recovery\tools\gradle_parallel_tests.init.gradle.kts" :server:core:test --rerun :server:desktop:test --rerun -PexcludeSoak
 *
 * Options:
 *   -PtestForks=N      Override maxParallelForks (integer >= 1; respects your override)
 *   -PexcludeSoak      Exclude PerformanceAndLeakSoakTest (also accepts -PexcludeSoak=true;
 *                      pass -PexcludeSoak=false or omit to include soak).
 *
 * Tier 2 standalone timing / soak run (isolated on a quiet CPU):
 *   ./gradlew :server:core:test --rerun --tests "*PerformanceAndLeakSoakTest" --no-daemon
 */

import org.gradle.api.tasks.testing.Test

val logicalCpus = Runtime.getRuntime().availableProcessors()
val arch = System.getProperty("os.arch", "").lowercase()
val isArm = arch.contains("aarch64") || arch.contains("arm")
val physicalCeiling = if (isArm) {
    (logicalCpus - 1).coerceAtLeast(1)
} else {
    ((logicalCpus / 2) - 1).coerceAtLeast(1)
}
val defaultForks = physicalCeiling.coerceIn(1, 8)

allprojects {
    val forksProp = providers.gradleProperty("testForks").orNull?.trim()
    val resolvedForks = if (forksProp.isNullOrEmpty()) {
        defaultForks
    } else {
        val parsed = forksProp.toIntOrNull()
            ?: throw IllegalArgumentException(
                "Invalid -PtestForks value '$forksProp': expected an integer >= 1."
            )
        parsed.coerceAtLeast(1)
    }

    val excludeSoakProp = providers.gradleProperty("excludeSoak").orNull
    val excludeSoak = excludeSoakProp != null &&
        !excludeSoakProp.trim().equals("false", ignoreCase = true) &&
        excludeSoakProp.trim() != "0"

    tasks.withType(Test::class.java).configureEach {
        maxParallelForks = resolvedForks
        if (excludeSoak) {
            exclude("**/PerformanceAndLeakSoakTest*")
        }
    }
}
