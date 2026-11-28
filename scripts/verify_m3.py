#!/usr/bin/env python3
"""M3 verification: Option-A optimizer, access modification, obfuscation/repackaging,
Kotlin metadata policy, obfuscated ServiceLoader, and Google Retrace round-trip checks."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

from _common import DEVICE_DIR, detect_adb_serial

R8X_DIR = Path("/home/ujhhgtg/coding/r8x")
R8X_BIN = R8X_DIR / "target" / "release" / "r8x"
WORK_DIR = R8X_DIR / "work" / "m3-verify"
DEXDUMP = Path("/home/ujhhgtg/android-sdk/build-tools/37.0.0-rc2/dexdump")
D8 = Path("/home/ujhhgtg/android-sdk/build-tools/37.0.0-rc2/d8")
R8_JAR = Path("/home/ujhhgtg/android-sdk/build-tools/37.0.0-rc2/lib/d8.jar")
ANDROID_JAR = Path("/home/ujhhgtg/android-sdk/platforms/android-35/android.jar")
ADB_SERIAL = detect_adb_serial()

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


def run_cmd(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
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


def build_java_fixture(
    name: str,
    sources: dict[str, str],
    extra_cp: list[Path] | None = None,
    extra_entries: dict[str, bytes] | None = None,
) -> tuple[Path, dict[str, list[str]]]:
    fdir = WORK_DIR / name
    src_dir = fdir / "src"
    cls_dir = fdir / "classes"
    src_dir.mkdir(parents=True, exist_ok=True)
    cls_dir.mkdir(parents=True, exist_ok=True)

    src_files: list[str] = []
    line_map: dict[str, list[str]] = {}
    for rel, code in sources.items():
        p = src_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        text = code.lstrip("\n")
        p.write_text(text, encoding="utf-8")
        src_files.append(str(p))
        line_map[rel] = text.splitlines()

    cmd = ["javac", "--release", "21", "-g", "-d", str(cls_dir)]
    if extra_cp:
        cmd.extend(["-cp", os.pathsep.join(str(x) for x in extra_cp)])
    cmd.extend(src_files)
    must_run(cmd)
    out_jar = fdir / "input.jar"
    package_classes_jar(cls_dir, out_jar, extra_entries)
    return out_jar, line_map


def find_line(lines: list[str], needle: str) -> int:
    for idx, line in enumerate(lines, start=1):
        if needle in line:
            return idx
    raise AssertionError(f"needle {needle!r} not found in lines")


def write_request(
    name: str,
    program_jars: list[Path],
    referenced_jars: list[Path],
    keep_file: Path,
    resources_jar: Path | None,
    out_dir: Path,
) -> Path:
    dex_dir = out_dir / "dex"
    dex_dir.mkdir(parents=True, exist_ok=True)
    req = {
        "schema_version": 1,
        "task_path": f":m3:{name}",
        "project_path": ":m3",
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
            "referenced_classes": [str(p) for p in referenced_jars],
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
            "art_profile_out": None,
            "startup_profile_out": None,
        },
    }
    req_path = out_dir / "request.json"
    req_path.write_text(json.dumps(req, indent=2), encoding="utf-8")
    return req_path


def package_runtime_jar(dex_dir: Path, res_jar: Path, out_jar: Path) -> list[Path]:
    dex_files = sorted(
        dex_dir.glob("*.dex"),
        key=lambda p: (0, "") if p.name == "classes.dex" else (1, p.name),
    )
    assert dex_files, f"no dex files emitted in {dex_dir}"
    with zipfile.ZipFile(out_jar, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for df in dex_files:
            zf.write(df, df.name)
        if res_jar.is_file():
            with zipfile.ZipFile(res_jar, "r") as rzf:
                for info in rzf.infolist():
                    if not info.is_dir():
                        zf.writestr(info.filename, rzf.read(info.filename))
    return dex_files


def run_retrace(mapping_file: Path, trace_text: str, out_dir: Path) -> str:
    trace_file = out_dir / "art_trace.txt"
    trace_file.write_text(trace_text, encoding="utf-8")
    return must_run(
        ["java", "-cp", str(R8_JAR), "com.android.tools.r8.retrace.Retrace", str(mapping_file), str(trace_file)]
    )


def compile_and_verify(
    name: str,
    main_class: str,
    program_jars: list[Path],
    runtime_cp: list[Path],
    keep_rules_text: str,
    referenced_jars: list[Path] | None = None,
    resources_jar: Path | None = None,
    expected_art_stdout: str | None = None,
    compare_first_line_only: bool = False,
    dead_symbols: list[str] | None = None,
    live_symbols: list[str] | None = None,
) -> tuple[str, str, Path, Path, Path]:
    print(f"\n=== Verifying M3 fixture: {name} ===", flush=True)
    fdir = WORK_DIR / name
    keep_file = fdir / "keep.pro"
    keep_file.write_text(keep_rules_text, encoding="utf-8")
    out_dir = fdir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    if expected_art_stdout is None:
        cp_str = os.pathsep.join(str(p) for p in runtime_cp)
        golden = must_run(["java", "-cp", cp_str, main_class]).replace("\r\n", "\n")
    else:
        golden = expected_art_stdout

    req_path = write_request(
        name,
        program_jars,
        referenced_jars or [],
        keep_file,
        resources_jar,
        out_dir,
    )
    must_run([str(R8X_BIN), "--request", str(req_path)])

    out_res_jar = out_dir / "base.jar"
    dex_jar = out_dir / "app.jar"
    dex_files = package_runtime_jar(out_dir / "dex", out_res_jar, dex_jar)
    print(f"  emitted {len(dex_files)} DEX file(s): {[p.name for p in dex_files]}")

    dump_text = ""
    for df in dex_files:
        dump_text += must_run([str(DEXDUMP), "-a", "-d", "-f", "-h", str(df)])

    for dead in dead_symbols or []:
        if dead in dump_text:
            raise AssertionError(f"{name}: dead symbol '{dead}' leaked into DEX!")
    for live in live_symbols or []:
        if live not in dump_text:
            raise AssertionError(f"{name}: expected live symbol '{live}' missing from DEX!")

    d8_out = out_dir / "d8_check"
    if d8_out.exists():
        shutil.rmtree(d8_out)
    d8_out.mkdir(parents=True, exist_ok=True)
    must_run([str(D8), "--min-api", "29", "--output", str(d8_out), *[str(df) for df in dex_files]])

    remote_jar = f"{DEVICE_DIR}/{name}.jar"
    must_run(["adb", "-s", ADB_SERIAL, "push", str(dex_jar), remote_jar])
    art_out = ""
    for mode_label, flags in (
        ("Xint", "-Xverify:all -Xint"),
        ("JIT", "-Xverify:all -Xusejit:true -Xjitthreshold:0 -Xjitblocking"),
    ):
        cur_out = must_run(
            [
                "adb",
                "-s",
                ADB_SERIAL,
                "shell",
                f"/apex/com.android.art/bin/dalvikvm64 {flags} -cp {remote_jar} {main_class}",
            ]
        ).replace("\r\n", "\n")
        if compare_first_line_only:
            g0 = golden.splitlines()[0] if golden.splitlines() else ""
            a0 = cur_out.splitlines()[0] if cur_out.splitlines() else ""
            if g0 != a0:
                raise AssertionError(
                    f"{name} ({mode_label}): header line mismatch!\n--- EXPECTED ---\n{g0}\n--- ART ---\n{a0}"
                )
        elif cur_out != golden:
            raise AssertionError(
                f"{name} ({mode_label}): stdout mismatch!\n--- EXPECTED ---\n{golden}\n--- ART ---\n{cur_out}"
            )
        art_out = cur_out

    print(f"  PASS ({name}): dexdump, d8, dalvikvm64(-Xverify:all int+jit) verified!")
    return dump_text, art_out, out_res_jar, out_dir / "mapping.txt", out_dir


def main() -> int:
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    must_run(["adb", "-s", ADB_SERIAL, "shell", f"mkdir -p {DEVICE_DIR}"])

    try:
        # Stub jar for @androidx.annotation.DoNotInline
        ann_jar, _ = build_java_fixture(
            "ann_stub",
            {
                "androidx/annotation/DoNotInline.java": """
                    package androidx.annotation;
                    import java.lang.annotation.*;
                    @Retention(RetentionPolicy.CLASS)
                    @Target({ElementType.METHOD})
                    public @interface DoNotInline {}
                """,
            },
        )

        # Fixture 1: -assumenosideeffects / -assumevalues / constant folding / dead branch & class DCE
        f1_jar, _ = build_java_fixture(
            "assume_and_const_dce",
            {
                "androidx/startup/StartupLogger.java": """
                    package androidx.startup;
                    public class StartupLogger {
                        public static void i(String msg) {
                            System.out.println("SHOULD_BE_STRIPPED:" + msg);
                        }
                    }
                """,
                "kotlinx/coroutines/DebugKt.java": """
                    package kotlinx.coroutines;
                    public class DebugKt {
                        public static boolean DEBUG = true;
                        public static boolean getDEBUG() { return true; }
                    }
                """,
                "androidx/compose/runtime/tooling/ComposeStackTraceMode.java": """
                    package androidx.compose.runtime.tooling;
                    public class ComposeStackTraceMode {
                        private static boolean isMinified = false;
                        public static boolean getMinified() { return isMinified; }
                    }
                """,
                "test/ConstCalc.java": """
                    package test;
                    public class ConstCalc {
                        public static final int BASE = 10;
                        public static int compute() {
                            int x = BASE * 4 + 2;
                            if (x > 100) {
                                return deadBranchValue();
                            }
                            return x;
                        }
                        private static int deadBranchValue() {
                            System.out.println("DEAD_BRANCH_MARKER");
                            return -999;
                        }
                    }
                """,
                "test/Main.java": """
                    package test;
                    import androidx.startup.StartupLogger;
                    import kotlinx.coroutines.DebugKt;
                    import androidx.compose.runtime.tooling.ComposeStackTraceMode;
                    public class Main {
                        public static void main(String[] args) {
                            StartupLogger.i("boot");
                            String dbg = DebugKt.getDEBUG() ? "DEAD_DEBUG_STR" : "release";
                            boolean mini = ComposeStackTraceMode.getMinified();
                            System.out.println(dbg + "|" + mini + "|" + ConstCalc.compute());
                        }
                    }
                """,
            },
        )
        compile_and_verify(
            "assume_and_const_dce",
            "test.Main",
            [f1_jar],
            [f1_jar],
            """
            -keep class test.Main { public static void main(java.lang.String[]); }
            -assumenosideeffects class androidx.startup.StartupLogger { void i(...); }
            -assumevalues class kotlinx.coroutines.DebugKt { boolean getDEBUG() return false; }
            -assumevalues class androidx.compose.runtime.tooling.ComposeStackTraceMode { boolean isMinified return true; }
            """,
            expected_art_stdout="release|true|42\n",
            dead_symbols=[
                "StartupLogger",
                "SHOULD_BE_STRIPPED",
                "DEAD_DEBUG_STR",
                "DEAD_BRANCH_MARKER",
            ],
        )

        # Fixture 2: Devirtualization, nested inlining, @DoNotInline, repackaging, & Google Retrace
        f2_jar, f2_lines = build_java_fixture(
            "devirt_inline_and_retrace",
            {
                "test/ServiceApi.java": """
                    package test;
                    public interface ServiceApi {
                        int compute(int x);
                    }
                """,
                "test/ServiceImpl.java": """
                    package test;
                    class ServiceImpl implements ServiceApi {
                        public int compute(int x) {
                            return x * 2 + 1;
                        }
                    }
                """,
                "test/Leaf.java": """
                    package test;
                    public class Leaf {
                        public static int boom(int a, int b) {
                            if (a == 0) {
                                throw new IllegalStateException("leaf-boom");
                            }
                            return a + b;
                        }
                    }
                """,
                "test/Mid.java": """
                    package test;
                    public class Mid {
                        public static int callLeaf(int x) {
                            return Leaf.boom(x, 7);
                        }
                    }
                """,
                "test/RepackagedHelper.java": """
                    package test;
                    import androidx.annotation.DoNotInline;
                    public class RepackagedHelper {
                        @DoNotInline
                        public static String tag(int v) {
                            return "h" + v;
                        }
                    }
                """,
                "test/Main.java": """
                    package test;
                    import java.io.PrintWriter;
                    import java.io.StringWriter;
                    import androidx.annotation.DoNotInline;
                    public class Main {
                        static int callApi(ServiceApi api, int v) {
                            return api.compute(v);
                        }
                        @DoNotInline
                        static int keepSeparate(int v) {
                            return v + 100;
                        }
                        public static void main(String[] args) {
                            ServiceApi api = new ServiceImpl();
                            System.out.println("api=" + callApi(api, 5) + ",sep=" + keepSeparate(3) + ",tag=" + RepackagedHelper.tag(2));
                            try {
                                Mid.callLeaf(args.length);
                            } catch (IllegalStateException ex) {
                                StringWriter sw = new StringWriter();
                                ex.printStackTrace(new PrintWriter(sw));
                                for (String line : sw.toString().split("\\n")) {
                                    if (line.trim().startsWith("at ")) {
                                        System.out.println(line.trim());
                                        break;
                                    }
                                }
                            }
                        }
                    }
                """,
            },
            extra_cp=[ann_jar],
        )
        leaf_line = find_line(f2_lines["test/Leaf.java"], "throw new IllegalStateException")
        mid_line = find_line(f2_lines["test/Mid.java"], "Leaf.boom")
        main_call_line = find_line(f2_lines["test/Main.java"], "Mid.callLeaf")

        dump2, art2, _, map2, out2 = compile_and_verify(
            "devirt_inline_and_retrace",
            "test.Main",
            [f2_jar],
            [f2_jar, ann_jar],
            """
            -keep class test.Main { public static void main(java.lang.String[]); }
            -allowaccessmodification
            -repackageclasses 'o'
            -keepattributes SourceFile,LineNumberTable
            -renamesourcefileattribute SourceFile
            """,
            referenced_jars=[ann_jar],
            compare_first_line_only=True,
            dead_symbols=[
                "Ltest/Leaf;",
                "Ltest/Mid;",
                "Ltest/ServiceImpl;",
                "Ltest/ServiceApi;",
                "Ltest/RepackagedHelper;",
            ],
        )
        assert re.search(r"Class descriptor\s*:\s*'Ltest/Main;'", dump2)
        assert re.search(r"Class descriptor\s*:\s*'Lo/", dump2), "expected repackaged classes in o/"
        map2_txt = map2.read_text(encoding="utf-8")
        sep_match = re.search(r"int keepSeparate\(int\)[^->]*->\s*(\w+)", map2_txt)
        assert sep_match, f"keepSeparate missing from mapping.txt:\n{map2_txt}"
        sep_obf = sep_match.group(1)
        assert f"Ltest/Main;.{sep_obf}:(I)I" in dump2, f"@DoNotInline method {sep_obf} was unexpectedly inlined!"
        art_frame = [l for l in art2.splitlines() if l.startswith("at ")][0]
        retraced2 = run_retrace(map2, f"java.lang.IllegalStateException: leaf-boom\n\t{art_frame}\n", out2)
        assert f"test.Leaf.boom(Leaf.java:{leaf_line})" in retraced2, retraced2
        assert f"test.Mid.callLeaf(Mid.java:{mid_line})" in retraced2, retraced2
        assert f"test.Main.main(Main.java:{main_call_line})" in retraced2, retraced2
        print(f"  PASS (devirt_inline_and_retrace): Google Retrace verified multi-level inline stack!")

        # Fixture 3: Stateless lambda dedup & switch-group merging
        f3_jar, _ = build_java_fixture(
            "lambda_dedup_and_merge",
            {
                "test/StrOp.java": """
                    package test;
                    public interface StrOp {
                        String apply(int v);
                    }
                """,
                "test/Main.java": """
                    package test;
                    import androidx.annotation.DoNotInline;
                    public class Main {
                        @DoNotInline
                        static String tag(String s, int v) {
                            return s + "#" + v;
                        }
                        @DoNotInline
                        static StrOp[] buildOps() {
                            return new StrOp[] {
                                x -> tag("alpha", x),
                                x -> tag("alpha", x),
                                x -> tag("beta", x),
                                x -> tag("gamma", x),
                                x -> tag("delta", x)
                            };
                        }
                        public static void main(String[] args) {
                            StrOp[] ops = buildOps();
                            StringBuilder sb = new StringBuilder();
                            for (int i = 0; i < ops.length; i++) {
                                if (i > 0) sb.append(",");
                                sb.append(ops[i].apply(i));
                            }
                            System.out.println(sb.toString());
                        }
                    }
                """,
            },
            extra_cp=[ann_jar],
        )
        dump3, _, _, _, _ = compile_and_verify(
            "lambda_dedup_and_merge",
            "test.Main",
            [f3_jar],
            [f3_jar, ann_jar],
            """
            -keep class test.Main { public static void main(java.lang.String[]); }
            -allowaccessmodification
            -repackageclasses 'o'
            """,
            referenced_jars=[ann_jar],
            dead_symbols=["$$r8x$Lambda$", "ExternalSyntheticLambda"],
        )
        class_defs_count = len(re.findall(r"Class descriptor\s*:", dump3))
        assert class_defs_count == 3, f"expected 3 classes (Main + StrOp + 1 LambdaGroup), got {class_defs_count}"
        assert "packed-switch" in dump3, "expected packed-switch in merged LambdaGroup SAM dispatcher"
        print(f"  PASS (lambda_dedup_and_merge): 5 stateless lambdas reduced to 1 group (total classes={class_defs_count})!")

        # Fixture 4: Virtual congruence, external pinning, obfuscated ServiceLoader, @kotlin.Metadata policy
        f4_dir = WORK_DIR / "obfuscate_hierarchy_services_kotlin"
        f4_src = f4_dir / "src"
        f4_cls = f4_dir / "classes"
        f4_src.mkdir(parents=True, exist_ok=True)
        f4_cls.mkdir(parents=True, exist_ok=True)
        kt_path = f4_src / "KtModels.kt"
        kt_path.write_text(
            """
            package test

            interface LiveSvc {
                fun id(): String
            }

            class LiveSvcImpl : LiveSvc {
                override fun id(): String = "svc-obf-ok"
            }

            class DeadSvcImpl : LiveSvc {
                override fun id(): String = "dead-svc"
            }

            open class BaseWorker {
                open fun step(x: Int): Int = x + 10
                override fun toString(): String = "base"
            }

            class SubWorker : BaseWorker(), Runnable {
                override fun step(x: Int): Int = x + 20
                override fun toString(): String = "sub"
                override fun run() {
                    println("run:" + step(5))
                }
            }

            class PinnedKotlin(val label: String)
            class RenamedKotlin(val code: Int)
            """.lstrip("\n"),
            encoding="utf-8",
        )
        main_java = f4_src / "test" / "Main.java"
        main_java.parent.mkdir(parents=True, exist_ok=True)
        main_java.write_text(
            """
            package test;
            import java.util.ServiceLoader;
            public class Main {
                public static void main(String[] args) {
                    BaseWorker w = args.length == 0 ? new SubWorker() : new BaseWorker();
                    System.out.println(w.step(1) + "|" + w.toString());
                    ((Runnable) w).run();
                    PinnedKotlin pk = new PinnedKotlin("pk-ok");
                    RenamedKotlin rk = new RenamedKotlin(99);
                    System.out.println(pk.getLabel() + "|" + rk.getCode());
                    for (LiveSvc svc : ServiceLoader.load(LiveSvc.class)) {
                        System.out.println(svc.id());
                    }
                }
            }
            """.lstrip("\n"),
            encoding="utf-8",
        )
        must_run(
            [
                "java",
                "-cp",
                os.pathsep.join(str(p) for p in KOTLINC_CP),
                "org.jetbrains.kotlin.cli.jvm.K2JVMCompiler",
                "-no-stdlib",
                "-no-reflect",
                "-jvm-target",
                "21",
                str(kt_path),
                str(main_java),
                "-d",
                str(f4_cls),
                "-classpath",
                str(KOTLIN_STDLIB_JAR),
            ]
        )
        must_run(
            ["javac", "--release", "21", "-g", "-cp", f"{f4_cls}{os.pathsep}{KOTLIN_STDLIB_JAR}", "-d", str(f4_cls), str(main_java)]
        )
        res4_in = f4_dir / "input-res.jar"
        with zipfile.ZipFile(res4_in, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("META-INF/services/test.LiveSvc", "test.LiveSvcImpl\n")
            zf.writestr("META-INF/services/test.UnusedSvc", "test.DeadSvcImpl\n")
        f4_jar = f4_dir / "input.jar"
        package_classes_jar(f4_cls, f4_jar)

        dump4, _, res4_out, _, _ = compile_and_verify(
            "obfuscate_hierarchy_services_kotlin",
            "test.Main",
            [f4_jar, KOTLIN_STDLIB_JAR],
            [f4_jar, KOTLIN_STDLIB_JAR, res4_in],
            """
            -dontoptimize
            -allowaccessmodification
            -repackageclasses 'o'
            -keepattributes *Annotation*
            -keep class kotlin.Metadata { *; }
            -keep class test.Main { public static void main(java.lang.String[]); }
            -keep class test.PinnedKotlin { *; }
            """,
            resources_jar=res4_in,
            dead_symbols=["DeadSvcImpl", "UnusedSvc", "Ltest/LiveSvcImpl;", "Ltest/RenamedKotlin;"],
            live_symbols=["Ltest/PinnedKotlin;"],
        )
        with zipfile.ZipFile(res4_out, "r") as zf:
            svc_entries = [n for n in zf.namelist() if n.startswith("META-INF/services/")]
            assert len(svc_entries) == 1, f"expected 1 rewritten service file, got {svc_entries}"
            assert svc_entries[0] != "META-INF/services/test.LiveSvc", f"service interface was not renamed: {svc_entries}"
            impl_line = zf.read(svc_entries[0]).decode().strip()
            assert impl_line.startswith("o."), f"expected obfuscated service impl in o.*, got {impl_line}"

        # Check @kotlin.Metadata policy via dexdump Class #N annotation sections:
        pinned_m = re.search(r"Class #(\d+)\s*-\n\s*Class descriptor\s*:\s*'Ltest/PinnedKotlin;'", dump4)
        assert pinned_m, "Ltest/PinnedKotlin; class entry not found"
        pinned_id = pinned_m.group(1)
        pinned_ann_sec = re.search(
            rf"Class #{pinned_id} annotations:.*?Class #{pinned_id}\s*-",
            dump4,
            re.DOTALL,
        )
        assert pinned_ann_sec and "Lkotlin/Metadata;" in pinned_ann_sec.group(0), (
            f"PinnedKotlin (Class #{pinned_id}) missing @kotlin.Metadata!"
        )
        checked_obf = 0
        for m in re.finditer(r"Class #(\d+)\s*-\n\s*Class descriptor\s*:\s*'Lo/[^']+;'", dump4):
            checked_obf += 1
            oid = m.group(1)
            sec = re.search(rf"Class #{oid} annotations:.*?Class #{oid}\s*-", dump4, re.DOTALL)
            if sec:
                assert "Lkotlin/Metadata;" not in sec.group(0), (
                    f"obfuscated Class #{oid} leaked stale @kotlin.Metadata!"
                )
        assert checked_obf > 0, "expected at least one obfuscated Lo/...; class to check"
        print("  PASS (obfuscate_hierarchy_services_kotlin): ServiceLoader, virtual congruence, & Kotlin Metadata policy verified!")

        # Fixture 5: WeKit-named Retrace smoke test
        f5_jar, f5_lines = build_java_fixture(
            "wekit_retrace_smoke",
            {
                "androidx/compose/runtime/ComposerKt.java": """
                    package androidx.compose.runtime;
                    public class ComposerKt {
                        public static void sourceInformation(String info) {
                            System.out.println("SHOULD_NOT_PRINT:" + info);
                        }
                    }
                """,
                "dev/wekit/internal/Detail.java": """
                    package dev.wekit.internal;
                    public class Detail {
                        public static void fail(int code) {
                            if (code == 0) {
                                throw new IllegalArgumentException("wekit-detail:" + code);
                            }
                        }
                    }
                """,
                "dev/wekit/internal/HookEngine.java": """
                    package dev.wekit.internal;
                    public class HookEngine {
                        public static void runHook(int x) {
                            Detail.fail(x);
                        }
                    }
                """,
                "dev/wekit/core/BridgeMain.java": """
                    package dev.wekit.core;
                    import androidx.compose.runtime.ComposerKt;
                    import dev.wekit.internal.HookEngine;
                    import java.io.PrintWriter;
                    import java.io.StringWriter;
                    public class BridgeMain {
                        public static void main(String[] args) {
                            ComposerKt.sourceInformation("compose-src");
                            System.out.println("wekit-ok");
                            try {
                                HookEngine.runHook(args.length);
                            } catch (IllegalArgumentException ex) {
                                StringWriter sw = new StringWriter();
                                ex.printStackTrace(new PrintWriter(sw));
                                for (String l : sw.toString().split("\\n")) {
                                    if (l.trim().startsWith("at ")) {
                                        System.out.println(l.trim());
                                        break;
                                    }
                                }
                            }
                        }
                    }
                """,
            },
        )
        detail_line = find_line(f5_lines["dev/wekit/internal/Detail.java"], "throw new IllegalArgumentException")
        hook_line = find_line(f5_lines["dev/wekit/internal/HookEngine.java"], "Detail.fail")
        bridge_line = find_line(f5_lines["dev/wekit/core/BridgeMain.java"], "HookEngine.runHook")

        _, art5, _, map5, out5 = compile_and_verify(
            "wekit_retrace_smoke",
            "dev.wekit.core.BridgeMain",
            [f5_jar],
            [f5_jar],
            """
            -keep class dev.wekit.core.BridgeMain { public static void main(java.lang.String[]); }
            -assumenosideeffects public class androidx.compose.runtime.ComposerKt { void sourceInformation(...); }
            -allowaccessmodification
            -repackageclasses 'w'
            -keepattributes SourceFile,LineNumberTable
            -renamesourcefileattribute SourceFile
            """,
            expected_art_stdout="wekit-ok\n",
            compare_first_line_only=True,
            dead_symbols=["ComposerKt", "SHOULD_NOT_PRINT", "Ldev/wekit/internal/Detail;", "Ldev/wekit/internal/HookEngine;"],
        )
        assert "SHOULD_NOT_PRINT" not in art5
        art5_frame = [l for l in art5.splitlines() if l.startswith("at ")][0]
        retraced5 = run_retrace(map5, f"java.lang.IllegalArgumentException: wekit-detail:0\n\t{art5_frame}\n", out5)
        assert f"dev.wekit.internal.Detail.fail(Detail.java:{detail_line})" in retraced5, retraced5
        assert f"dev.wekit.internal.HookEngine.runHook(HookEngine.java:{hook_line})" in retraced5, retraced5
        assert f"dev.wekit.core.BridgeMain.main(BridgeMain.java:{bridge_line})" in retraced5, retraced5
        print("  PASS (wekit_retrace_smoke): Compose sourceInformation stripped & WeKit Retrace verified!")

        f6_jar, _ = build_java_fixture(
            "loop_parallel_copy_and_catch",
            {
                "p6/ChainNode.java": """
                    package p6;
                    public class ChainNode {
                        public final String tag;
                        public ChainNode parent;
                        public ChainNode(String tag, ChainNode parent) {
                            this.tag = tag;
                            this.parent = parent;
                        }
                        public static ChainNode findRootChain(ChainNode tail) {
                            ChainNode current = tail;
                            ChainNode root = tail;
                            while (current != null) {
                                root = current;
                                current = current.parent;
                            }
                            return root;
                        }
                        public String getNodes() {
                            return "nodes:" + tag;
                        }
                    }
                """,
                "p6/LoopStress.java": """
                    package p6;
                    public class LoopStress {
                        public static String swapAndRotate(int rounds) {
                            int a = 11, b = 22;
                            int x = 1, y = 2, z = 3;
                            for (int i = 0; i < rounds; i++) {
                                int t2 = a;
                                a = b;
                                b = t2 + 1;
                                int t3 = x;
                                x = y;
                                y = z;
                                z = t3 + i;
                            }
                            return a + "," + b + "|" + x + "," + y + "," + z;
                        }
                        private static int maybeThrow(int i) {
                            if (i % 2 == 1) {
                                throw new IllegalStateException("boom-" + i);
                            }
                            return i * 10;
                        }
                        public static String nestedTryLoop(int rounds) {
                            int acc = 100;
                            StringBuilder sb = new StringBuilder();
                            for (int i = 0; i < rounds; i++) {
                                int snapshot = acc + i;
                                try {
                                    int v = maybeThrow(i);
                                    snapshot = v + 999; // redefined after throwing call
                                    acc += v;
                                } catch (IllegalStateException ex) {
                                    try {
                                        int inner = snapshot;
                                        if (i == 3) {
                                            maybeThrow(i);
                                        }
                                        snapshot = -1;
                                        acc += inner;
                                    } catch (IllegalStateException ex2) {
                                        sb.append('[').append(snapshot).append(']');
                                        acc += snapshot;
                                    }
                                    sb.append('(').append(ex.getMessage()).append(':').append(snapshot).append(')');
                                }
                            }
                            return acc + ":" + sb;
                        }
                        public static void main(String[] args) {
                            ChainNode n1 = new ChainNode("ROOT", null);
                            ChainNode n2 = new ChainNode("C2", n1);
                            ChainNode n3 = new ChainNode("C3", n2);
                            ChainNode n4 = new ChainNode("LEAF", n3);
                            ChainNode solo = new ChainNode("SOLO", null);
                            System.out.println("chain4=" + ChainNode.findRootChain(n4).getNodes());
                            System.out.println("chain1=" + ChainNode.findRootChain(solo).getNodes());
                            System.out.println("rot=" + swapAndRotate(5) + ";" + swapAndRotate(6));
                            System.out.println("try=" + nestedTryLoop(5));
                        }
                    }
                """,
            },
        )
        compile_and_verify(
            "loop_parallel_copy_and_catch",
            "p6.LoopStress",
            [f6_jar],
            [f6_jar],
            """
            -keep class p6.LoopStress { public static void main(java.lang.String[]); }
            -allowaccessmodification
            -repackageclasses 'p'
            """,
        )

        f7_jar, _ = build_java_fixture(
            "synchronized_and_atomic_updater",
            {
                "p7/SyncBox.java": """
                    package p7;
                    import java.lang.reflect.Field;
                    import java.util.concurrent.atomic.AtomicIntegerFieldUpdater;
                    import java.util.concurrent.atomic.AtomicLongFieldUpdater;
                    import java.util.concurrent.atomic.AtomicReferenceFieldUpdater;

                    public class SyncBox {
                        public volatile String label = "init";
                        public volatile int count = 1;
                        public volatile long seq = 10L;
                        private final String secretData = "top-secret";

                        private static final AtomicReferenceFieldUpdater<SyncBox, String> LABEL_UPD =
                            AtomicReferenceFieldUpdater.newUpdater(SyncBox.class, String.class, "label");
                        private static final AtomicIntegerFieldUpdater<SyncBox> COUNT_UPD =
                            AtomicIntegerFieldUpdater.newUpdater(SyncBox.class, "count");
                        private static final AtomicLongFieldUpdater<SyncBox> SEQ_UPD =
                            AtomicLongFieldUpdater.newUpdater(SyncBox.class, "seq");

                        public synchronized String instSyncNormal(int delta) {
                            boolean held = Thread.holdsLock(this);
                            COUNT_UPD.addAndGet(this, delta);
                            this.notifyAll();
                            return "instHeld=" + held + ":" + count;
                        }

                        public synchronized void instSyncThrow() {
                            if (!Thread.holdsLock(this)) {
                                throw new AssertionError("expected instance lock held");
                            }
                            throw new IllegalStateException("inst-boom");
                        }

                        public static synchronized String staticSyncNormal() {
                            return "statHeld=" + Thread.holdsLock(SyncBox.class);
                        }

                        public static synchronized void staticSyncThrow() {
                            if (!Thread.holdsLock(SyncBox.class)) {
                                throw new AssertionError("expected class lock held");
                            }
                            throw new IllegalStateException("stat-boom");
                        }

                        public static void main(String[] args) throws Exception {
                            SyncBox box = new SyncBox();
                            LABEL_UPD.compareAndSet(box, "init", "updated");
                            SEQ_UPD.addAndGet(box, 5L);
                            String r1 = box.instSyncNormal(4);
                            System.out.println(r1 + ",afterInst=" + Thread.holdsLock(box));
                            try {
                                box.instSyncThrow();
                            } catch (IllegalStateException ex) {
                                System.out.println(ex.getMessage() + ",afterInstEx=" + Thread.holdsLock(box));
                            }
                            String r2 = staticSyncNormal();
                            System.out.println(r2 + ",afterStat=" + Thread.holdsLock(SyncBox.class));
                            try {
                                staticSyncThrow();
                            } catch (IllegalStateException ex) {
                                System.out.println(ex.getMessage() + ",afterStatEx=" + Thread.holdsLock(SyncBox.class));
                            }
                            Field f = SyncBox.class.getDeclaredField("secretData");
                            f.setAccessible(true);
                            System.out.println("upd=" + box.label + ":" + box.count + ":" + box.seq + ",refl=" + f.get(box));
                        }
                    }
                """,
            },
        )
        compile_and_verify(
            "synchronized_and_atomic_updater",
            "p7.SyncBox",
            [f7_jar],
            [f7_jar],
            """
            -keep class p7.SyncBox { public static void main(java.lang.String[]); }
            -allowaccessmodification
            -repackageclasses 'p'
            """,
        )

        f8_jar, _ = build_java_fixture(
            "class_and_stateful_lambda_merging",
            {
                "p8/Work.java": """
                    package p8;
                    public interface Work {
                        String apply(int k);
                    }
                """,
                "p8/VertBase.java": """
                    package p8;
                    public abstract class VertBase {
                        protected final int x;
                        protected VertBase(int x) { this.x = x * 3 + 1; }
                        public int compute(int y) { return x + y * 2; }
                    }
                """,
                "p8/VertSub.java": """
                    package p8;
                    public class VertSub extends VertBase {
                        private final int x;
                        public VertSub(int a, int b) {
                            super(a);
                            this.x = b * 5;
                        }
                        @Override
                        public int compute(int y) {
                            int s = super.compute(y);
                            return s + this.x + y;
                        }
                    }
                """,
                "p8/GuardedBase.java": """
                    package p8;
                    public abstract class GuardedBase {
                        public abstract int tag();
                    }
                """,
                "p8/GuardedSub.java": """
                    package p8;
                    public class GuardedSub extends GuardedBase {
                        @Override
                        public int tag() { return GuardedBase.class.getName().length(); }
                    }
                """,
                "p8/UtilA.java": """
                    package p8;
                    public final class UtilA {
                        public static String fmt(int a, int b) {
                            int acc = a * 7 + b;
                            for (int i = 0; i < 4; i++) acc = acc * 3 + i;
                            return "UA:" + acc + ":" + (a ^ b);
                        }
                    }
                """,
                "p8/UtilB.java": """
                    package p8;
                    public final class UtilB {
                        public static String fmt(int a, int b) {
                            int acc = a * 11 - b;
                            for (int i = 0; i < 4; i++) acc = acc * 5 + i;
                            return "UB:" + acc + ":" + (a | b);
                        }
                    }
                """,
                "p8/LeafA.java": """
                    package p8;
                    public class LeafA implements Work {
                        private final String s;
                        private final int n;
                        public LeafA(String s, int n) { this.s = s; this.n = n; }
                        private String helper(int k) { return s + "/" + (n + k) + "/" + (n * 3); }
                        @Override
                        public String apply(int k) {
                            String h = helper(k);
                            return "LA:" + h + ":" + h.length();
                        }
                    }
                """,
                "p8/LeafB.java": """
                    package p8;
                    public class LeafB implements Work {
                        private final StringBuilder sb;
                        private final int n;
                        public LeafB(StringBuilder sb, int n) { this.sb = sb; this.n = n; }
                        private int mix(int k) {
                            int t = sb.length() * 13 + n + k;
                            return (t ^ 0x55) + 7;
                        }
                        @Override
                        public String apply(int k) {
                            int m = mix(k);
                            return "LB:" + sb + ":" + m;
                        }
                    }
                """,
                "p8/LeafGuarded.java": """
                    package p8;
                    public class LeafGuarded implements Work {
                        private final CharSequence cs;
                        private final int n;
                        public LeafGuarded(CharSequence cs, int n) { this.cs = cs; this.n = n; }
                        @Override
                        public String apply(int k) { return "LG:" + cs + ":" + (n + k + cs.length() * 2); }
                    }
                """,
                "p8/MergeMain.java": """
                    package p8;
                    public class MergeMain {
                        private static Work makeLambdaA(String s, int bias) {
                            return k -> "L1:" + s.toUpperCase() + ":" + (bias + k * 2) + ":" + s.length();
                        }
                        private static Work makeLambdaB(int[] arr, int bias) {
                            return k -> "L2:" + arr.length + ":" + arr[k % arr.length] + ":" + (bias * 3 + k);
                        }
                        private static Work makeLambdaC(StringBuilder sb, int bias) {
                            return k -> "L3:" + sb.toString() + ":" + (bias + k + sb.length());
                        }
                        public static void main(String[] args) {
                            VertSub vs = new VertSub(args.length + 4, 7);
                            GuardedSub gs = new GuardedSub();
                            System.out.println("vert=" + vs.compute(3) + ",g=" + (gs.tag() > 0));
                            System.out.println("stat=" + UtilA.fmt(5, args.length + 1) + "|" + UtilB.fmt(5, args.length + 1));
                            Work[] works = {
                                new LeafA("alpha", 9 + args.length),
                                new LeafB(new StringBuilder("beta"), 4 + args.length),
                                new LeafGuarded("gamma", 2),
                                makeLambdaA("hi", 10 + args.length),
                                makeLambdaB(new int[] {7, 8, 9}, 5),
                                makeLambdaC(new StringBuilder("xy"), 3),
                            };
                            for (int i = 0; i < works.length; i++) {
                                System.out.println("w" + i + "=" + works[i].apply(i + 1)
                                    + "|isG=" + (works[i] instanceof LeafGuarded));
                            }
                            // Extra non-trivial calls so static utils are not inlined away as single-caller.
                            System.out.println("stat2=" + UtilA.fmt(2, 9) + "|" + UtilB.fmt(2, 9));
                        }
                    }
                """,
            },
        )
        dump8, _, _, map8, _ = compile_and_verify(
            "class_and_stateful_lambda_merging",
            "p8.MergeMain",
            [f8_jar],
            [f8_jar],
            """
            -keep class p8.MergeMain { public static void main(java.lang.String[]); }
            -allowaccessmodification
            -repackageclasses 'p'
            """,
        )
        map8_text = map8.read_text(encoding="utf-8")
        assert "$r8x$HorizGroup$" in map8_text, f"expected HorizGroup in {map8}"
        assert "$r8x$StatefulLambdaGroup$" in map8_text, f"expected StatefulLambdaGroup in {map8}"
        assert "$r8x$StaticGroup$" in map8_text, f"expected StaticGroup in {map8}"
        assert "$r8x$vf$0$x" in map8_text and "$r8x$vsuper$0$compute" in map8_text, map8_text
        for gone in ("p8.VertBase ->", "p8.UtilA ->", "p8.UtilB ->", "p8.LeafA ->", "p8.LeafB ->"):
            assert gone not in map8_text, f"{gone} should have been merged away!"
        for kept in ("p8.GuardedBase ->", "p8.LeafGuarded ->"):
            assert kept in map8_text, f"{kept} should have been preserved by guards!"
        _ = dump8
        print("  PASS (class_and_stateful_lambda_merging): vertical + horizontal + stateful lambda merging verified on ART!")

        # ------------------------------------------------------------------
        # Fixture 9: Enum Unboxing (simple, payload, intrinsics, null/NPE/IAE, negative guards)
        # ------------------------------------------------------------------
        f9_jar, _ = build_java_fixture(
            "enum_unboxing_and_shard_clustering",
            {
                "p9/Color.java": """
                    package p9;
                    public enum Color {
                        RED, GREEN, BLUE
                    }
                """,
                "p9/Mode.java": """
                    package p9;
                    public enum Mode {
                        FAST(10, "fast"),
                        SLOW(20, "slow"),
                        IDLE(0, null);
                        private final int code;
                        private final String label;
                        Mode(int code, String label) {
                            this.code = code;
                            this.label = label;
                        }
                        public int getCode() { return code; }
                        public String getLabel() { return label; }
                    }
                """,
                "p9/EscapedEnum.java": """
                    package p9;
                    public enum EscapedEnum {
                        ONE, TWO
                    }
                """,
                "p9/ReflectedEnum.java": """
                    package p9;
                    public enum ReflectedEnum {
                        ALPHA, BETA
                    }
                """,
                "p9/EnumMain.java": """
                    package p9;
                    import java.util.Objects;
                    public class EnumMain {
                        private static String switchColor(Color c) {
                            switch (c) {
                                case RED: return "R";
                                case GREEN: return "G";
                                case BLUE: return "B";
                                default: return "?";
                            }
                        }
                        private static String inspect(Color a, Color b, Mode m) {
                            Objects.requireNonNull(a);
                            StringBuilder sb = new StringBuilder();
                            sb.append(a.ordinal()).append(':').append(a.name()).append(':').append(a.toString());
                            sb.append('|').append(switchColor(a));
                            sb.append("|cmp=").append(a.compareTo(b));
                            sb.append("|eq=").append(a.equals(b)).append(',').append(Objects.equals(a, b));
                            sb.append("|same=").append(a == b).append(',').append(a != b);
                            sb.append("|hc=").append(a.hashCode() == Color.valueOf(a.name()).hashCode());
                            sb.append("|mode=").append(m.getCode()).append('/').append(m.getLabel());
                            return sb.toString();
                        }
                        public static void main(String[] args) {
                            Color[] all = Color.values();
                            Color[] picked = new Color[3];
                            picked[0] = all[args.length % all.length];
                            picked[1] = all[(args.length + 1) % all.length];
                            picked[2] = null;
                            Mode[] modes = Mode.values();
                            for (int i = 0; i < 2; i++) {
                                Mode m = modes[(i + args.length) % modes.length];
                                System.out.println("row" + i + "=" + inspect(picked[i], picked[1], m));
                            }
                            System.out.println("idle=" + Mode.IDLE.getCode() + ":" + Mode.IDLE.getLabel());
                            System.out.println("nullStr=" + String.valueOf(picked[2]) + "|" + new StringBuilder("s:").append(picked[2]));
                            System.out.println("nullEq=" + Objects.equals(picked[2], null) + "," + Objects.equals(picked[0], picked[2]));
                            try {
                                int x = picked[2].ordinal();
                                System.out.println("npe=FAIL:" + x);
                            } catch (NullPointerException expected) {
                                System.out.println("npe=OK");
                            }
                            try {
                                Objects.requireNonNull(picked[2]);
                                System.out.println("reqNull=FAIL");
                            } catch (NullPointerException expected) {
                                System.out.println("reqNull=OK");
                            }
                            try {
                                Color bad = Color.valueOf("NOPE");
                                System.out.println("iae=FAIL:" + bad);
                            } catch (IllegalArgumentException expected) {
                                System.out.println("iae=OK");
                            }
                            // Negative guards: EscapedEnum escapes into Object[] & getClass(); ReflectedEnum uses ConstClass
                            Object[] boxed = { EscapedEnum.ONE, EscapedEnum.TWO };
                            Object escaped = boxed[args.length % boxed.length];
                            System.out.println("esc=" + escaped.getClass().isEnum() + ":" + escaped + "|ref=" + ReflectedEnum.class.isEnum() + ":" + ReflectedEnum.ALPHA.name());
                        }
                    }
                """,
            },
        )
        dump9, _, _, map9, _ = compile_and_verify(
            "enum_unboxing_and_shard_clustering",
            "p9.EnumMain",
            [f9_jar],
            [f9_jar],
            """
            -keep class p9.EnumMain { public static void main(java.lang.String[]); }
            -keepclassmembers enum * {
                public static **[] values();
                public static ** valueOf(java.lang.String);
            }
            -allowaccessmodification
            -repackageclasses 'p'
            """,
        )
        map9_text = map9.read_text(encoding="utf-8")
        assert "$r8x$EnumUnboxingSharedUtility" in map9_text, f"expected SharedUtility in {map9}"
        assert "$r8x$EnumUnboxingLocalUtility" in map9_text, f"expected LocalUtility in {map9}"
        assert "p9.Color ->" not in map9_text, f"p9.Color should be unboxed away in {map9}"
        assert "p9.Mode ->" not in map9_text, f"p9.Mode should be unboxed away in {map9}"
        assert "p9.EscapedEnum ->" in map9_text, f"p9.EscapedEnum must stay boxed in {map9}"
        assert "p9.ReflectedEnum ->" in map9_text, f"p9.ReflectedEnum must stay boxed in {map9}"
        _ = dump9
        print("  PASS (enum_unboxing_and_shard_clustering): simple/payload enum unboxing + ART semantics + guards verified!")

    finally:
        run_cmd(["adb", "-s", ADB_SERIAL, "shell", f"rm -rf {DEVICE_DIR}"])

    print("\nALL 9 M3 E2E FIXTURES & GOOGLE RETRACE CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
