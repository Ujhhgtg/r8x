import org.gradle.api.publish.PublishingExtension
import org.gradle.api.publish.maven.MavenPublication
import org.gradle.api.publish.maven.tasks.AbstractPublishToMaven
import org.gradle.plugins.signing.SigningExtension
import org.jetbrains.kotlin.gradle.dsl.JvmTarget
import org.jetbrains.kotlin.gradle.tasks.KotlinCompile

plugins {
    `kotlin-dsl`
    `maven-publish`
    signing
}

repositories {
    google()
    mavenCentral()
}

java {
    sourceCompatibility = JavaVersion.VERSION_17
    targetCompatibility = JavaVersion.VERSION_17
    withSourcesJar()
    withJavadocJar()
}

tasks.withType<KotlinCompile>().configureEach {
    compilerOptions {
        jvmTarget.set(JvmTarget.JVM_17)
    }
}

dependencies {
    compileOnly("com.android.tools.build:gradle:9.5.2")
    compileOnly("com.android.tools.build:builder:9.5.2")
    compileOnly("com.android.tools:common:32.5.2")

    runtimeOnly(project(":natives-linux-x86_64"))

    testImplementation("org.junit.jupiter:junit-jupiter:6.1.3")
    testRuntimeOnly("org.junit.platform:junit-platform-launcher")
}

tasks.withType<Test>().configureEach {
    useJUnitPlatform()
}

gradlePlugin {
    plugins {
        create("r8x") {
            id = "dev.ujhhgtg.r8x"
            displayName = "r8x Gradle Plugin"
            description =
                "Rust-native Android shrinker, optimizer, obfuscator, and DEX compiler plugin replacing R8."
            implementationClass = "dev.ujhhgtg.r8x.gradle.R8xPlugin"
        }
    }
}

allprojects {
    group = providers.gradleProperty("GROUP").orElse("dev.ujhhgtg.r8x").get()
    version = providers.gradleProperty("VERSION_NAME").orElse("0.1.1").get()

    plugins.withId("maven-publish") {
        extensions.configure<PublishingExtension> {
            publications {
                withType<MavenPublication>().configureEach {
                    pom {
                        name.convention("r8x")
                        description.convention(
                            "Rust-native Android shrinker, optimizer, obfuscator, and DEX compiler."
                        )
                        url.convention("https://github.com/Ujhhgtg/r8x")
                        licenses {
                            license {
                                name.set("The Apache Software License, Version 2.0")
                                url.set("https://www.apache.org/licenses/LICENSE-2.0.txt")
                            }
                        }
                        developers {
                            developer {
                                id.set("Ujhhgtg")
                                name.set("Ujhhgtg")
                                url.set("https://github.com/Ujhhgtg")
                            }
                        }
                        scm {
                            connection.set("scm:git:https://github.com/Ujhhgtg/r8x.git")
                            developerConnection.set("scm:git:ssh://git@github.com/Ujhhgtg/r8x.git")
                            url.set("https://github.com/Ujhhgtg/r8x")
                        }
                    }
                }
            }
            repositories {
                mavenLocal()
                maven {
                    name = "ujhhgtgMvn"
                    url = uri("https://mvn.pkgs.ujhhgtg.dev/")
                    credentials {
                        username =
                            providers
                                .gradleProperty("ujhhgtgMvnUsername")
                                .orElse(providers.environmentVariable("UJHHGTG_MVN_USERNAME"))
                                .orNull
                        password =
                            providers
                                .gradleProperty("ujhhgtgMvnPassword")
                                .orElse(providers.environmentVariable("UJHHGTG_MVN_PASSWORD"))
                                .orNull
                    }
                }
            }
        }

        plugins.withId("signing") {
            extensions.configure<SigningExtension> {
                if (findProperty("signing.gnupg.keyName") != null) {
                    useGpgCmd()
                    extensions.configure<PublishingExtension> {
                        publications {
                            withType<MavenPublication>().configureEach {
                                val pub = this
                                val signingTasks = sign(pub)
                                tasks.withType<AbstractPublishToMaven>()
                                    .matching { it.publication == pub }
                                    .configureEach { dependsOn(signingTasks) }
                            }
                        }
                    }
                }
            }
        }
    }
}
