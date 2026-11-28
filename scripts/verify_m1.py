#!/usr/bin/env python3
"""M1 E2E differential verification across Java 21 and Kotlin 2.4.21 fixtures."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from _common import DEVICE_DIR, detect_adb_serial

ADB_SERIAL = detect_adb_serial()

R8X_DIR = Path("/home/ujhhgtg/coding/r8x")
R8X_BIN = R8X_DIR / "target" / "release" / "r8x"
WORK_DIR = R8X_DIR / "work" / "m1-verify"
DEXDUMP = Path("/home/ujhhgtg/android-sdk/build-tools/37.0.0-rc2/dexdump")
D8 = Path("/home/ujhhgtg/android-sdk/build-tools/37.0.0-rc2/d8")
ANDROID_JAR = Path("/home/ujhhgtg/android-sdk/platforms/android-35/android.jar")
KOTLINC_JAR = Path(
    "/home/ujhhgtg/.gradle/caches/modules-2/files-2.1/org.jetbrains.kotlin/"
    "kotlin-compiler-embeddable/2.4.21/3cd9c37c505fb9879e03ebeaf91d9c9500ab6eca/"
    "kotlin-compiler-embeddable-2.4.21.jar"
)
KOTLIN_STDLIB_JAR = Path(
    "/home/ujhhgtg/.gradle/caches/modules-2/files-2.1/org.jetbrains.kotlin/"
    "kotlin-stdlib/2.4.21/c343e135bd1e7dd94b7ed76b4159068d888d09db/"
    "kotlin-stdlib-2.4.21.jar"
)
KOTLINC_CP = [
    KOTLINC_JAR,
    KOTLIN_STDLIB_JAR,
    Path(
        "/home/ujhhgtg/.gradle/caches/modules-2/files-2.1/org.jetbrains.kotlin/"
        "kotlin-script-runtime/2.4.21/abc7ff9f7e229cb6bdfadad81e93c871e6cdde41/"
        "kotlin-script-runtime-2.4.21.jar"
    ),
    Path(
        "/home/ujhhgtg/.gradle/caches/modules-2/files-2.1/org.jetbrains.kotlin/"
        "kotlin-reflect/1.6.10/1cbe9c92c12a94eea200d23c2bbaedaf3daf5132/"
        "kotlin-reflect-1.6.10.jar"
    ),
    Path(
        "/home/ujhhgtg/.gradle/caches/modules-2/files-2.1/org.jetbrains.kotlin/"
        "kotlin-daemon-embeddable/2.4.21/5d9b0394b3ff65cd3dd33c6c31a2956b1d59885a/"
        "kotlin-daemon-embeddable-2.4.21.jar"
    ),
    Path(
        "/home/ujhhgtg/.gradle/caches/modules-2/files-2.1/org.jetbrains.kotlin/"
        "kotlin-build-tools-api/2.4.21/f5fd68c20ba38519b91ab2411b004a1730453d6f/"
        "kotlin-build-tools-api-2.4.21.jar"
    ),
    Path(
        "/home/ujhhgtg/.gradle/caches/modules-2/files-2.1/org.jetbrains.kotlinx/"
        "kotlinx-coroutines-core-jvm/1.8.0/ac1dc37a30a93150b704022f8d895ee1bd3a36b3/"
        "kotlinx-coroutines-core-jvm-1.8.0.jar"
    ),
    Path(
        "/home/ujhhgtg/.gradle/caches/modules-2/files-2.1/org.jetbrains/"
        "annotations/23.0.0/8cc20c07506ec18e0834947b84a864bfc094484e/"
        "annotations-23.0.0.jar"
    ),
]


def run_cmd(cmd: list[str], cwd: Path | None = None) -> str:
    res = subprocess.run(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"command failed (rc={res.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return res.stdout


def package_classes_jar(classes_dir: Path, out_jar: Path) -> None:
    with zipfile.ZipFile(out_jar, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(classes_dir.rglob("*.class")):
            zf.write(path, path.relative_to(classes_dir).as_posix())


def package_dex_jar(dex_dir: Path, out_jar: Path) -> list[Path]:
    dex_files = sorted(
        dex_dir.glob("*.dex"),
        key=lambda p: (0 if p.name == "classes.dex" else 1, p.name),
    )
    if not dex_files:
        raise RuntimeError(f"no .dex files emitted in {dex_dir}")
    with zipfile.ZipFile(out_jar, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for df in dex_files:
            zf.write(df, df.name)
    return dex_files


def write_request(
    name: str,
    program_jars: list[Path],
    keep_file: Path,
    out_dir: Path,
) -> Path:
    dex_dir = out_dir / "dex"
    dex_dir.mkdir(parents=True, exist_ok=True)
    req = {
        "schema_version": 1,
        "task_path": f":m1:{name}",
        "project_path": ":m1",
        "variant_name": "release",
        "tool_config": {
            "min_sdk_version": 29,
            "debuggable": False,
            "full_mode": True,
            "strict_full_mode_for_keep_rules": True,
            "disable_tree_shaking": False,
            "disable_minification": False,
            "disable_desugaring": False,
            "output_type": "dex",
            "legacy_multi_dex": False,
            "main_dex_list_disallowed": True,
        },
        "inputs": {
            "program_classes": [str(p) for p in program_jars],
            "referenced_classes": [],
            "boot_classpath": [str(ANDROID_JAR)],
            "resources_jar": None,
            "keep_rule_files": [
                {
                    "path": str(keep_file),
                    "origin_kind": "local_project",
                    "origin_label": f"fixture:{name}",
                }
            ],
            "inline_proguard_configurations": [],
            "aapt_rules_file": None,
            "input_proguard_mapping": None,
            "input_art_profile": None,
            "input_startup_profile": None,
            "resource_shrinking": None,
        },
        "outputs": {
            "output_dex_dir": str(dex_dir),
            "output_classes_jar": None,
            "output_resources_jar": str(out_dir / "base.jar"),
            "mapping_file": str(out_dir / "mapping.txt"),
            "mapping_partition_file": None,
            "seeds_file": None,
            "usage_file": None,
            "configuration_file": None,
            "missing_keep_rules_file": None,
            "r8_metadata_file": None,
            "output_art_profile": None,
        },
    }
    req_path = out_dir / "request.json"
    req_path.write_text(json.dumps(req, indent=2) + "\n", encoding="utf-8")
    return req_path


def verify_fixture(
    name: str,
    main_class: str,
    program_jars: list[Path],
    runtime_cp: list[Path],
    keep_rules_text: str,
    dead_symbols: list[str],
    max_ids_per_dex: int | None = None,
    min_dex_files: int = 1,
) -> None:
    print(f"\n=== Verifying fixture: {name} ===", flush=True)
    fdir = WORK_DIR / name
    keep_file = fdir / "keep.pro"
    keep_file.write_text(keep_rules_text, encoding="utf-8")
    out_dir = fdir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Host JVM golden stdout
    cp_str = os.pathsep.join(str(p) for p in runtime_cp)
    jvm_out = run_cmd(["java", "-cp", cp_str, main_class])

    # 2. Compile with r8x
    req_path = write_request(name, program_jars, keep_file, out_dir)
    r8x_cmd = [str(R8X_BIN), "--request", str(req_path)]
    if max_ids_per_dex is not None:
        r8x_cmd.extend(["--max-ids-per-dex", str(max_ids_per_dex)])
    run_cmd(r8x_cmd)

    dex_jar = out_dir / "app.jar"
    dex_files = package_dex_jar(out_dir / "dex", dex_jar)
    assert len(dex_files) >= min_dex_files, (
        f"{name}: expected >= {min_dex_files} DEX files, got {len(dex_files)}"
    )
    print(f"  emitted {len(dex_files)} DEX file(s): {[p.name for p in dex_files]}")

    # 3. dexdump validation & dead-code check
    dump_text = ""
    for df in dex_files:
        dump_text += run_cmd([str(DEXDUMP), "-d", "-f", "-h", str(df)])
    for dead in dead_symbols:
        if dead in dump_text:
            raise AssertionError(f"{name}: dead symbol '{dead}' leaked into DEX!")

    # 4. Host d8 DEX format validation
    d8_out = out_dir / "d8_check"
    if d8_out.exists():
        shutil.rmtree(d8_out)
    d8_out.mkdir(parents=True, exist_ok=True)
    run_cmd([str(D8), "--min-api", "29", "--output", str(d8_out), *[str(df) for df in dex_files]])
    emitted_d8 = list(d8_out.glob("*.dex"))
    assert emitted_d8, f"{name}: d8 produced no .dex files in {d8_out}"

    # 5. Device ART strict verification + differential execution (interpreter + optimizing JIT)
    remote_jar = f"{DEVICE_DIR}/{name}.jar"
    run_cmd(["adb", "-s", ADB_SERIAL, "push", str(dex_jar), remote_jar])
    jvm_norm = jvm_out.replace("\r\n", "\n")
    for mode_label, flags in (
        ("Xint", "-Xverify:all -Xint"),
        ("JIT", "-Xverify:all -Xusejit:true -Xjitthreshold:0 -Xjitblocking"),
    ):
        art_out = run_cmd(
            [
                "adb",
                "-s",
                ADB_SERIAL,
                "shell",
                f"/apex/com.android.art/bin/dalvikvm64 {flags} -cp {remote_jar} {main_class}",
            ]
        )
        # Normalize CRLF from adb PTY if any
        art_norm = art_out.replace("\r\n", "\n")
        if art_norm != jvm_norm:
            raise AssertionError(
                f"{name} ({mode_label}): stdout mismatch!\n--- JVM ---\n{jvm_norm}\n--- ART ---\n{art_norm}"
            )
    print(f"  PASS ({name}): dexdump, d8, dalvikvm64(-Xverify:all int+jit) exact match!")


def build_java_fixture(name: str, sources: dict[str, str]) -> Path:
    fdir = WORK_DIR / name
    src_dir = fdir / "src"
    cls_dir = fdir / "classes"
    src_dir.mkdir(parents=True, exist_ok=True)
    cls_dir.mkdir(parents=True, exist_ok=True)
    src_paths = []
    for rel, code in sources.items():
        p = src_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(code, encoding="utf-8")
        src_paths.append(str(p))
    run_cmd(["javac", "--release", "21", "-d", str(cls_dir), *src_paths])
    jar = fdir / "input.jar"
    package_classes_jar(cls_dir, jar)
    return jar


def main() -> int:
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    run_cmd(["adb", "-s", ADB_SERIAL, "shell", f"mkdir -p {DEVICE_DIR}"])

    try:
        # Fixture 1: Inheritance, default methods, arrays, long/double, switches, synchronized, constants, dead code
        f1_jar = build_java_fixture(
            "inheritance",
            {
                "test/DeadClass.java": """
                    package test;
                    public class DeadClass {
                        public static void unused() {
                            System.out.println("SHOULD NOT EXIST");
                        }
                    }
                """,
                "test/Greeter.java": """
                    package test;
                    public interface Greeter {
                        String greet(String name);
                        default String shout(String name) {
                            return greet(name).toUpperCase();
                        }
                    }
                """,
                "test/BaseGreeter.java": """
                    package test;
                    public abstract class BaseGreeter implements Greeter {
                        private final String prefix;
                        protected BaseGreeter(String prefix) { this.prefix = prefix; }
                        @Override public String greet(String name) { return prefix + ":" + name; }
                    }
                """,
                "test/Main.java": """
                    package test;
                    public class Main extends BaseGreeter {
                        static final boolean FLAG = true;
                        static final byte BCONST = -5;
                        static final short SCONST = 1234;
                        static final char CCONST = 'Z';
                        static final long LCONST = 1234567890123L;
                        static final float FCONST = 1.5f;
                        static final double DCONST = 3.25;
                        static final String STR = "const-ok";

                        public Main() { super("hi"); }

                        @Override
                        public synchronized String greet(String name) {
                            return super.greet(name) + "!";
                        }

                        static int tableSwitch(int x) {
                            switch (x) {
                                case 0: return 10;
                                case 1: return 20;
                                case 2: return 30;
                                default: return -1;
                            }
                        }

                        static int lookupSwitch(int x) {
                            switch (x) {
                                case 10: return 100;
                                case 1000: return 200;
                                case -500: return 300;
                                default: return 0;
                            }
                        }

                        public static void main(String[] args) {
                            Greeter g = new Main();
                            boolean[] bools = new boolean[] { FLAG, false };
                            byte[] bytes = new byte[] { BCONST, 12 };
                            long l = LCONST + 7L;
                            double d = DCONST * 2.0 + FCONST;
                            System.out.println(g.shout("wekit"));
                            System.out.println(bools[0] + "," + bools[1] + "," + bytes[0] + "," + bytes[1]);
                            System.out.println(SCONST + "," + CCONST + "," + l + "," + d + "," + STR);
                            System.out.println(tableSwitch(1) + "," + tableSwitch(9) + "," + lookupSwitch(1000) + "," + lookupSwitch(-500));
                        }
                    }
                """,
            },
        )
        verify_fixture(
            "inheritance",
            "test.Main",
            [f1_jar],
            [f1_jar],
            "-keep class test.Main { public static void main(java.lang.String[]); }",
            ["DeadClass"],
        )

        # Fixture 2: Lambdas (stateless & capturing), method refs, StringConcatFactory
        f2_jar = build_java_fixture(
            "lambdas",
            {
                "test/Main.java": """
                    package test;
                    import java.util.function.*;

                    public class Main {
                        private final String tag = "TAG";

                        static class Box {
                            final int v;
                            Box(int v) { this.v = v; }
                            String format(int add) { return "box=" + (v + add); }
                        }

                        private String combine(int a, long b, String s) {
                            return tag + ":" + a + ":" + b + ":" + s;
                        }

                        public static void main(String[] args) {
                            Runnable stateless = () -> System.out.println("stateless-run");
                            stateless.run();

                            Main m = new Main();
                            int capInt = 17;
                            long capLong = 9000000000L;
                            String capStr = "ok";
                            Supplier<String> cap = () -> m.combine(capInt, capLong, capStr);
                            System.out.println(cap.get());

                            Function<String, Integer> parser = Integer::parseInt;
                            Function<Integer, Box> ctor = Box::new;
                            BiFunction<Box, Integer, String> unbound = Box::format;
                            Box box = ctor.apply(parser.apply("40"));
                            System.out.println(unbound.apply(box, 2));
                        }
                    }
                """,
            },
        )
        verify_fixture(
            "lambdas",
            "test.Main",
            [f2_jar],
            [f2_jar],
            "-keep class test.Main { public static void main(java.lang.String[]); }",
            [],
        )

        # Fixture 3: Exceptions, nested try/catch/finally, local mutation inside try
        f3_jar = build_java_fixture(
            "exceptions",
            {
                "test/Main.java": """
                    package test;
                    public class Main {
                        static int div(int a, int b) { return a / b; }

                        static String flow(boolean failInner, boolean failOuter) {
                            String state = "init";
                            try {
                                state = "before-inner";
                                try {
                                    state = "in-inner";
                                    if (failInner) {
                                        throw new IllegalStateException("inner");
                                    }
                                    state = "after-inner";
                                } catch (IllegalStateException e) {
                                    state = state + "+caught(" + e.getMessage() + ")";
                                    if (failOuter) {
                                        throw new IllegalArgumentException("rethrow", e);
                                    }
                                } finally {
                                    state = state + "+finally1";
                                }
                                int q = div(10, failOuter ? 0 : 2);
                                state = state + "+q=" + q;
                            } catch (ArithmeticException | IllegalArgumentException ex) {
                                state = state + "+outer(" + ex.getClass().getSimpleName() + ")";
                            } finally {
                                state = state + "+finally2";
                            }
                            return state;
                        }

                        public static void main(String[] args) {
                            System.out.println(flow(false, false));
                            System.out.println(flow(true, false));
                            System.out.println(flow(true, true));
                            System.out.println(flow(false, true));
                        }
                    }
                """,
            },
        )
        verify_fixture(
            "exceptions",
            "test.Main",
            [f3_jar],
            [f3_jar],
            "-keep class test.Main { public static void main(java.lang.String[]); }",
            [],
        )

        # Fixture 4: Multidex across classes.dex + classes2.dex
        f4_jar = build_java_fixture(
            "multidex",
            {
                "test/HelperA.java": """
                    package test;
                    public class HelperA {
                        public static String msgA() { return "A-" + HelperB.msgB(); }
                    }
                """,
                "test/HelperB.java": """
                    package test;
                    public class HelperB {
                        public static String msgB() { return "B42"; }
                    }
                """,
                "test/Main.java": """
                    package test;
                    public class Main {
                        public static void main(String[] args) {
                            System.out.println(HelperA.msgA());
                        }
                    }
                """,
            },
        )
        verify_fixture(
            "multidex",
            "test.Main",
            [f4_jar],
            [f4_jar],
            "-dontoptimize\n-keep class test.Main { public static void main(java.lang.String[]); }",
            [],
            max_ids_per_dex=8,
            min_dex_files=2,
        )

        # Fixture 5: Kotlin 2.4.21 (data class, lambdas, when, string templates, try/catch, dead class)
        kdir = WORK_DIR / "kotlin_basic"
        ksrc = kdir / "src"
        kcls = kdir / "classes"
        ksrc.mkdir(parents=True, exist_ok=True)
        kcls.mkdir(parents=True, exist_ok=True)
        kt_file = ksrc / "Main.kt"
        kt_file.write_text(
            """
            package test

            class DeadKotlinHelper {
                fun dead(): String = "DEAD"
            }

            data class Item(val name: String, val score: Int)

            open class Base(private val tag: String) {
                open fun label(item: Item): String = "$tag:${item.name}=${item.score}"
            }

            class Derived : Base("K") {
                override fun label(item: Item): String = super.label(item) + "!"
            }

            fun classify(n: Int): String = when (n) {
                0 -> "zero"
                1, 2 -> "small"
                else -> "many"
            }

            fun main() {
                val d = Derived()
                val item = Item("alpha", 7)
                val stateless: () -> String = { "stateless" }
                val bonus = 3
                val capturing: (Int) -> Int = { x -> x + bonus }
                val msg = try {
                    if (bonus > 0) "ok" else "no"
                } catch (e: Exception) {
                    "err"
                }
                println("${d.label(item)}|${stateless()}|${capturing(10)}|${classify(2)}|$msg")
            }
            """,
            encoding="utf-8",
        )
        run_cmd(
            [
                "java",
                "-cp",
                os.pathsep.join(str(p) for p in KOTLINC_CP),
                "org.jetbrains.kotlin.cli.jvm.K2JVMCompiler",
                "-no-stdlib",
                "-no-reflect",
                "-jvm-target",
                "21",
                str(kt_file),
                "-d",
                str(kcls),
                "-classpath",
                str(KOTLIN_STDLIB_JAR),
            ]
        )
        k_jar = kdir / "input.jar"
        package_classes_jar(kcls, k_jar)
        verify_fixture(
            "kotlin_basic",
            "test.MainKt",
            [k_jar, KOTLIN_STDLIB_JAR],
            [k_jar, KOTLIN_STDLIB_JAR],
            "-keep class test.MainKt { public static void main(java.lang.String[]); }",
            ["DeadKotlinHelper"],
        )

    finally:
        subprocess.run(
            ["adb", "-s", ADB_SERIAL, "shell", f"rm -rf {DEVICE_DIR}"],
            check=False,
        )

    print("\nALL 5 M1 E2E FIXTURES PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
