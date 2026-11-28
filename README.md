# r8x

Rust-native Android shrinker, optimizer, obfuscator, and DEX compiler — a drop-in replacement for Android Gradle Plugin's `R8Task`.

## Workspace Layout

- `crates/r8x-cli` — Native CLI binary (`r8x`)
- `crates/r8x-driver` — End-to-end compilation pipeline
- `crates/r8x-classfile` — JVM `.class` / JAR / AAR reader
- `crates/r8x-proguard` — ProGuard / R8 keep-rule parser and matcher
- `crates/r8x-ir` — Tree shaking, IR lowering, desugaring, optimizations, obfuscation, Kotlin metadata rewriting, and ART baseline profile rewriting
- `crates/r8x-dex` — Register allocator, DEX codegen, multi-DEX partitioning, and DEX writer
- `crates/r8x-artifacts` — ProGuard mapping (`mapping.txt` / `mapping.prt`), resource shrinking, and auxiliary outputs
- `crates/r8x-protocol` / `crates/r8x-symbols` — Shared request schema and symbol/MUTF-8 primitives
- `gradle-plugin` — Gradle plugin (`dev.ujhhgtg.r8x`) and platform native binary packaging (`natives-linux-x86_64`)

## Gradle Usage

Add the Maven repository in `settings.gradle.kts`:

```kotlin
pluginManagement {
    repositories {
        maven("https://mvn.pkgs.ujhhgtg.dev/") {
            content {
                includeGroupByRegex("dev\\.ujhhgtg(\\..*)?")
            }
        }
        google()
        mavenCentral()
        gradlePluginPortal()
    }
}
```

Apply the plugin to Android application/library modules (or the root project):

```kotlin
plugins {
    id("dev.ujhhgtg.r8x") version "0.1.0"
}
```

### Properties

- `-Pr8x.enabled=true|false` — Enable/disable `r8x` (default: `true`)
- `-Pr8x.useUpstreamR8=true` — Fall back to upstream R8
- `-Pr8x.variants=Release,LocalRelease` — Restrict interception to specific variant names
- `-Pr8x.binary=/path/to/r8x` — Override the bundled native executable
- `-Pr8x.rootDir=/path/to/r8x` — Use a local `r8x` Cargo workspace (with `-Pr8x.autoBuild=true|false`)
- `-Pr8x.captureRequest=true` — Dump `CompileRequest` JSON files
- `-Pr8x.timing=true|false` — Log phase timing and DEX size summaries

## Building & Publishing

```bash
# Rust tests & release binary
cargo test --workspace
cargo build --release -p r8x-cli

# Gradle plugin checks & publish to mvn.pkgs.ujhhgtg.dev
cd gradle-plugin
./gradlew check publishAllPublicationsToUjhhgtgMvnRepository
```

## License

Apache-2.0
