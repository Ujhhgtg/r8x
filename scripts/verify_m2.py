#!/usr/bin/env python3
"""M2 verification: real WeKit ProGuard rule sets, fail-fast errors, and 5 Java 21 / resource E2E micro-tests."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import zipfile
from pathlib import Path

from _common import DEVICE_DIR, detect_adb_serial

R8X_DIR = Path("/home/ujhhgtg/coding/r8x")
R8X_BIN = R8X_DIR / "target" / "release" / "r8x"
WORK_DIR = R8X_DIR / "work" / "m2-verify"
DEXDUMP = Path("/home/ujhhgtg/android-sdk/build-tools/37.0.0-rc2/dexdump")
D8 = Path("/home/ujhhgtg/android-sdk/build-tools/37.0.0-rc2/d8")
ANDROID_JAR = Path("/home/ujhhgtg/android-sdk/platforms/android-35/android.jar")
ADB_SERIAL = detect_adb_serial()


def run_cmd(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )


def must_run(cmd: list[str], cwd: Path | None = None) -> str:
    res = run_cmd(cmd, cwd=cwd)
    if res.returncode != 0:
        raise RuntimeError(
            f"command failed (rc={res.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return res.stdout


def package_classes_jar(
    classes_dir: Path,
    out_jar: Path,
    extra_entries: dict[str, bytes] | None = None,
) -> None:
    with zipfile.ZipFile(out_jar, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(classes_dir.rglob("*.class")):
            zf.write(path, path.relative_to(classes_dir).as_posix())
        if extra_entries:
            for name, data in extra_entries.items():
                zf.writestr(name, data)


def package_runtime_jar(dex_dir: Path, res_jar: Path, out_jar: Path) -> list[Path]:
    dex_files = sorted(
        dex_dir.glob("*.dex"),
        key=lambda p: (0 if p.name == "classes.dex" else 1, p.name),
    )
    if not dex_files:
        raise RuntimeError(f"no .dex files emitted in {dex_dir}")
    with zipfile.ZipFile(out_jar, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for df in dex_files:
            zf.write(df, df.name)
        if res_jar.is_file():
            with zipfile.ZipFile(res_jar, "r") as rzf:
                for info in rzf.infolist():
                    if not info.is_dir():
                        zf.writestr(info.filename, rzf.read(info.filename))
    return dex_files


def write_request(
    name: str,
    program_jars: list[Path],
    keep_file: Path,
    resources_jar: Path | None,
    out_dir: Path,
) -> Path:
    dex_dir = out_dir / "dex"
    dex_dir.mkdir(parents=True, exist_ok=True)
    req = {
        "schema_version": 1,
        "task_path": f":m2:{name}",
        "project_path": ":m2",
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
            "resources_jar": str(resources_jar) if resources_jar else None,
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


def build_java_fixture(
    name: str,
    sources: dict[str, str],
    extra_entries: dict[str, bytes] | None = None,
) -> Path:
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
    must_run(["javac", "--release", "21", "-d", str(cls_dir), *src_paths])
    jar = fdir / "input.jar"
    package_classes_jar(cls_dir, jar, extra_entries=extra_entries)
    return jar


def verify_fixture(
    name: str,
    main_class: str,
    program_jars: list[Path],
    runtime_cp: list[Path],
    keep_rules_text: str,
    dead_symbols: list[str],
    live_symbols: list[str] | None = None,
    resources_jar: Path | None = None,
) -> Path:
    print(f"\n=== Verifying M2 fixture: {name} ===", flush=True)
    fdir = WORK_DIR / name
    keep_file = fdir / "keep.pro"
    keep_file.write_text(keep_rules_text, encoding="utf-8")
    out_dir = fdir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Host JVM golden stdout
    cp_str = os.pathsep.join(str(p) for p in runtime_cp)
    jvm_out = must_run(["java", "-cp", cp_str, main_class])

    # 2. Compile with r8x
    req_path = write_request(name, program_jars, keep_file, resources_jar, out_dir)
    must_run([str(R8X_BIN), "--request", str(req_path)])

    out_res_jar = out_dir / "base.jar"
    dex_jar = out_dir / "app.jar"
    dex_files = package_runtime_jar(out_dir / "dex", out_res_jar, dex_jar)
    print(f"  emitted {len(dex_files)} DEX file(s): {[p.name for p in dex_files]}")

    # 3. dexdump validation & live/dead symbol check
    dump_text = ""
    for df in dex_files:
        dump_text += must_run([str(DEXDUMP), "-d", "-f", "-h", str(df)])
    for dead in dead_symbols:
        if dead in dump_text:
            raise AssertionError(f"{name}: dead symbol '{dead}' leaked into DEX!")
    for live in live_symbols or []:
        if live not in dump_text:
            raise AssertionError(f"{name}: expected live symbol '{live}' missing from DEX!")

    # 4. Host d8 validation
    d8_out = out_dir / "d8_check"
    if d8_out.exists():
        shutil.rmtree(d8_out)
    d8_out.mkdir(parents=True, exist_ok=True)
    must_run([str(D8), "--min-api", "29", "--output", str(d8_out), *[str(df) for df in dex_files]])
    assert list(d8_out.glob("*.dex")), f"{name}: d8 produced no .dex files in {d8_out}"

    # 5. Device ART strict verification + differential execution (int + optimizing JIT)
    remote_jar = f"{DEVICE_DIR}/{name}.jar"
    must_run(["adb", "-s", ADB_SERIAL, "push", str(dex_jar), remote_jar])
    jvm_norm = jvm_out.replace("\r\n", "\n")
    for mode_label, flags in (
        ("Xint", "-Xverify:all -Xint"),
        ("JIT", "-Xverify:all -Xusejit:true -Xjitthreshold:0 -Xjitblocking"),
    ):
        art_out = must_run(
            [
                "adb",
                "-s",
                ADB_SERIAL,
                "shell",
                f"/apex/com.android.art/bin/dalvikvm64 {flags} -cp {remote_jar} {main_class}",
            ]
        )
        art_norm = art_out.replace("\r\n", "\n")
        if art_norm != jvm_norm:
            raise AssertionError(
                f"{name} ({mode_label}): stdout mismatch!\n--- JVM ---\n{jvm_norm}\n--- ART ---\n{art_norm}"
            )
    print(f"  PASS ({name}): dexdump, d8, dalvikvm64(-Xverify:all int+jit) exact match!")
    return out_res_jar


def check_wekit_rules() -> None:
    print("\n=== Verifying WeKit ProGuard rule sets via --check-rules ===", flush=True)
    targets = [
        (
            Path("/home/ujhhgtg/coding/WeKit/app/build/outputs/mapping/localRelease/configuration.txt"),
            {"if_rules": 10, "assume_no_side_effects": 14, "assume_values": 3},
        ),
        (R8X_DIR / "work/captured-requests/app-localRelease.request.json", {"if_rules": 10}),
        (R8X_DIR / "work/captured-requests/app-payloadRelease.request.json", {"if_rules": 10}),
        (R8X_DIR / "work/captured-requests/bootstrap-release.request.json", {"if_rules": 11}),
    ]
    for path, expected in targets:
        out = must_run([str(R8X_BIN), "--check-rules", str(path)])
        report = json.loads(out)
        for k, v in expected.items():
            assert report[k] == v, f"{path}: expected {k}={v}, got {report[k]}"
        print(
            f"  PASS ({path.name}): keep={report['keep_rules']}, if={report['if_rules']}, "
            f"assume_nse={report['assume_no_side_effects']}, assume_val={report['assume_values']}, "
            f"attrs={report['keep_attributes']}"
        )

    bad_pro = WORK_DIR / "bad-directive.pro"
    bad_pro.write_text("-keep class Foo\n\n-unknownDirective bar\n", encoding="utf-8")
    res = run_cmd([str(R8X_BIN), "--check-rules", str(bad_pro)])
    assert res.returncode != 0, "expected unknown directive to fail loudly"
    assert "bad-directive.pro:3:" in res.stderr and "-unknownDirective" in res.stderr, (
        f"unexpected fail-fast message:\n{res.stderr}"
    )
    print("  PASS (fail-fast): unknown directive reported with exact file origin & line number")


def main() -> int:
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    must_run(["adb", "-s", ADB_SERIAL, "shell", f"mkdir -p {DEVICE_DIR}"])

    try:
        check_wekit_rules()

        # Fixture 1: Java 21 SwitchBootstraps.typeSwitch (patterns, null, array, String, Int, when guard, default)
        f1_jar = build_java_fixture(
            "type_switch",
            {
                "test/Main.java": """
                    package test;
                    public class Main {
                        static String classify(Object obj) {
                            return switch (obj) {
                                case null -> "null";
                                case Integer i when i > 100 -> "big-int:" + i;
                                case Integer i -> "small-int:" + i;
                                case String s when s.isEmpty() -> "empty-str";
                                case String s -> "str:" + s;
                                case Object[] arr -> "arr:" + arr.length;
                                default -> "other:" + obj.getClass().getSimpleName();
                            };
                        }

                        public static void main(String[] args) {
                            System.out.println(classify(null));
                            System.out.println(classify(250));
                            System.out.println(classify(42));
                            System.out.println(classify(""));
                            System.out.println(classify("wekit"));
                            System.out.println(classify(new String[] { "a", "b", "c" }));
                            System.out.println(classify(3.14));
                        }
                    }
                """,
            },
        )
        verify_fixture(
            "type_switch",
            "test.Main",
            [f1_jar],
            [f1_jar],
            "-keep class test.Main { public static void main(java.lang.String[]); }",
            [],
        )

        # Fixture 2: Java 21 records (ObjectMethods.bootstrap + java/lang/Record -> Object for minSdk < 34)
        f2_jar = build_java_fixture(
            "records",
            {
                "test/Main.java": """
                    package test;
                    public class Main {
                        record Item(boolean ok, byte b, short s, char c, int i, long j, float f, double d, String name) {}
                        record Empty() {}
                        record Wrapper(Item item, String tag) {}

                        public static void main(String[] args) {
                            Item a = new Item(true, (byte) -5, (short) 300, 'Z', 123, 9999999999L, Float.NaN, -0.0, "alpha");
                            Item b = new Item(true, (byte) -5, (short) 300, 'Z', 123, 9999999999L, Float.NaN, -0.0, "alpha");
                            Item diff = new Item(true, (byte) -5, (short) 300, 'Z', 124, 9999999999L, Float.NaN, 0.0, "alpha");
                            Empty e1 = new Empty();
                            Empty e2 = new Empty();
                            Wrapper w1 = new Wrapper(a, null);
                            Wrapper w2 = new Wrapper(b, null);

                            System.out.println(a.toString());
                            System.out.println(e1.toString());
                            System.out.println(w1.toString());
                            System.out.println(a.equals(b) + "," + a.equals(a) + "," + a.equals(diff) + "," + a.equals(null) + "," + a.equals("x"));
                            System.out.println((a.hashCode() == b.hashCode()) + "," + e1.equals(e2) + "," + (e1.hashCode() == e2.hashCode()) + "," + w1.equals(w2));
                        }
                    }
                """,
            },
        )
        verify_fixture(
            "records",
            "test.Main",
            [f2_jar],
            [f2_jar],
            "-dontobfuscate\n-keepattributes InnerClasses,EnclosingMethod\n-keep class test.Main { public static void main(java.lang.String[]); }",
            ["Ljava/lang/Record;"],
        )

        # Fixture 3: Java 21 nestmates (private ctor/field/static + override-collision private instance method)
        f3_jar = build_java_fixture(
            "nestmates",
            {
                "test/Main.java": """
                    package test;
                    public class Main {
                        private int count;

                        private Main(int count) {
                            this.count = count;
                        }

                        private static String secretStatic(String x) {
                            return "st:" + x;
                        }

                        private String collide() {
                            return "main-private:" + count;
                        }

                        public static class Inner {
                            public static void test() {
                                Main m = new Main(10);
                                m.count += 5;
                                Main sub = new Sub(99);
                                System.out.println(Main.secretStatic("ok") + "|" + m.collide() + "|" + sub.collide());
                            }
                        }

                        public static class Sub extends Main {
                            public Sub(int c) {
                                super(c);
                            }

                            public String collide() {
                                return "sub-public";
                            }
                        }

                        public static void main(String[] args) {
                            Inner.test();
                            Sub s = new Sub(1);
                            System.out.println(s.collide());
                        }
                    }
                """,
            },
        )
        verify_fixture(
            "nestmates",
            "test.Main",
            [f3_jar],
            [f3_jar],
            "-keep class test.Main { public static void main(java.lang.String[]); }",
            [],
        )

        # Fixture 4: Full ProGuard rules (-if backrefs <2>$<3>, @Keep, -keepclasseswithmembers, ! negation)
        f4_jar = build_java_fixture(
            "rules_if_and_keep",
            {
                "test/Ann.java": """
                    package test;
                    import java.lang.annotation.Retention;
                    import java.lang.annotation.RetentionPolicy;
                    public class Ann {
                        @Retention(RetentionPolicy.RUNTIME)
                        public @interface MyKeep {}
                        @Retention(RetentionPolicy.RUNTIME)
                        public @interface Marker {}
                    }
                """,
                "test/LiveDto.java": """
                    package test;
                    @Ann.Marker
                    public class LiveDto {
                        public static LiveDto$Companion Companion = new LiveDto$Companion();
                    }
                """,
                "test/LiveDto$Companion.java": """
                    package test;
                    public class LiveDto$Companion {
                        public String serializer() { return "live-ser"; }
                    }
                """,
                "test/DeadDto.java": """
                    package test;
                    @Ann.Marker
                    public class DeadDto {
                        public static DeadDto$Companion Companion = new DeadDto$Companion();
                    }
                """,
                "test/DeadDto$Companion.java": """
                    package test;
                    public class DeadDto$Companion {
                        public String serializer() { return "dead-ser"; }
                    }
                """,
                "test/HasBoth.java": """
                    package test;
                    public class HasBoth {
                        int magicField = 77;
                        void magicMethod() {}
                    }
                """,
                "test/MissingField.java": """
                    package test;
                    public class MissingField {
                        void magicMethod() {}
                    }
                """,
                "test/IncludeMe.java": """
                    package test;
                    @Ann.MyKeep
                    public class IncludeMe {
                        public static String hello() { return "inc"; }
                    }
                """,
                "test/ExcludedTarget.java": """
                    package test;
                    @Ann.MyKeep
                    public class ExcludedTarget {
                        public static String secret() { return "exc"; }
                    }
                """,
                "test/Main.java": """
                    package test;
                    public class Main {
                        public static void main(String[] args) throws Exception {
                            System.out.println(LiveDto.Companion != null);
                            Object comp = Class.forName("test.LiveDto$Companion").getDeclaredConstructor().newInstance();
                            System.out.println(comp.getClass().getDeclaredMethod("serializer").invoke(comp));
                            System.out.println(Class.forName("test.IncludeMe").getDeclaredMethod("hello").invoke(null));
                            HasBoth hb = (HasBoth) Class.forName("test.HasBoth").getDeclaredConstructor().newInstance();
                            System.out.println(hb.magicField);
                        }
                    }
                """,
            },
        )
        verify_fixture(
            "rules_if_and_keep",
            "test.Main",
            [f4_jar],
            [f4_jar],
            """
            -keep class test.Main { public static void main(java.lang.String[]); }
            -keep @test.Ann$MyKeep class !test.ExcludedTarget, test.* { *; }
            -keepclasseswithmembers class * {
                int magicField;
                void magicMethod();
                <init>();
            }
            -if @test.Ann$Marker class ** {
                static **$* *;
            }
            -keepclassmembers class <2>$<3> {
                public <init>();
                public java.lang.String serializer();
            }
            """,
            dead_symbols=["DeadDto", "MissingField", "ExcludedTarget"],
            live_symbols=["Ltest/IncludeMe;", "Ltest/HasBoth;", "Ltest/LiveDto$Companion;"],
        )

        # Fixture 5: ServiceLoader + META-INF/services rewriting/pruning + .kotlin_module + Zygisk/Xposed
        f5_dir = WORK_DIR / "services_and_resources"
        f5_dir.mkdir(parents=True, exist_ok=True)
        res_in = f5_dir / "input-res.jar"
        with zipfile.ZipFile(res_in, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("META-INF/services/test.LiveService", "# live provider\ntest.LiveServiceImpl\n")
            zf.writestr("META-INF/services/test.DeadService", "test.DeadServiceImpl\n")
            zf.writestr("META-INF/xposed/module.prop", "id=wekit\n")
            zf.writestr("action.sh", "#!/system/bin/sh\necho wekit\n")

        f5_jar = build_java_fixture(
            "services_and_resources",
            {
                "test/LiveService.java": """
                    package test;
                    public interface LiveService {
                        String name();
                    }
                """,
                "test/LiveServiceImpl.java": """
                    package test;
                    public class LiveServiceImpl implements LiveService {
                        @Override public String name() { return "svc-live-ok"; }
                    }
                """,
                "test/DeadService.java": """
                    package test;
                    public interface DeadService {
                        String dead();
                    }
                """,
                "test/DeadServiceImpl.java": """
                    package test;
                    public class DeadServiceImpl implements DeadService {
                        @Override public String dead() { return "svc-dead"; }
                    }
                """,
                "test/Main.java": """
                    package test;
                    import java.util.ServiceLoader;
                    public class Main {
                        public static void main(String[] args) {
                            StringBuilder sb = new StringBuilder();
                            for (LiveService s : ServiceLoader.load(LiveService.class)) {
                                sb.append(s.name());
                            }
                            System.out.println(sb.toString());
                        }
                    }
                """,
            },
            extra_entries={
                "META-INF/sample.kotlin_module": (
                    b"\x00\x00\x00\x03\x00\x00\x00\x02\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"
                    + (lambda pp: bytes([0x0A, len(pp)]) + pp)(
                        b"\x0a\x04test\x12\x0fLiveServiceImpl\x12\x0fDeadServiceImpl"
                    )
                )
            },
        )
        out_res = verify_fixture(
            "services_and_resources",
            "test.Main",
            [f5_jar],
            [f5_jar, res_in],
            "-dontobfuscate\n-keep class test.Main { public static void main(java.lang.String[]); }",
            dead_symbols=["DeadServiceImpl"],
            live_symbols=["Ltest/LiveServiceImpl;"],
            resources_jar=res_in,
        )
        with zipfile.ZipFile(out_res, "r") as zf:
            names = set(zf.namelist())
            assert "META-INF/services/test.LiveService" in names, f"missing LiveService file in {names}"
            assert "META-INF/services/test.DeadService" not in names, "DeadService file was not pruned"
            assert "META-INF/sample.kotlin_module" in names, "missing .kotlin_module"
            assert "META-INF/xposed/module.prop" in names, "missing xposed prop"
            assert "action.sh" in names, "missing Zygisk action.sh"
            assert zf.read("META-INF/services/test.LiveService").decode().strip() == "test.LiveServiceImpl"
            kmod_out = zf.read("META-INF/sample.kotlin_module")
            assert b"LiveServiceImpl" in kmod_out and b"DeadServiceImpl" not in kmod_out, (
                f"unexpected pruned/rewritten .kotlin_module payload: {kmod_out!r}"
            )
        print("  PASS (resources assertions): services pruned/preserved, .kotlin_module & Zygisk/Xposed intact!")

    finally:
        run_cmd(["adb", "-s", ADB_SERIAL, "shell", f"rm -rf {DEVICE_DIR}"])

    print("\nALL M2 CHECKS & 5 E2E FIXTURES PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
