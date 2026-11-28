"""Source compilation (Java / Kotlin) and shrinker invocations (R8, ProGuard, r8x)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from .config import Toolchain


@dataclass
class ToolRun:
    tool: str  # "r8", "r8-compat", "proguard", "r8x"
    returncode: int
    stdout: str
    stderr: str
    elapsed_ms: float
    out_dir: Path
    dex_dir: Path
    dex_files: list[Path] = field(default_factory=list)
    mapping_file: Path | None = None
    res_jar: Path | None = None
    art_profile_out: Path | None = None
    shrunk_resources_out: Path | None = None
    command: list[str] = field(default_factory=list)


def run_cmd(
    cmd: list[str],
    cwd: Path | None = None,
    timeout: int = 120,
    env: dict[str, str] | None = None,
) -> tuple[int, str, str, float]:
    t0 = time.perf_counter()
    try:
        res = subprocess.run(
            cmd,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return res.returncode, res.stdout, res.stderr, elapsed_ms
    except subprocess.TimeoutExpired as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return 124, out, f"{err}\n[TIMEOUT after {timeout}s]", elapsed_ms


def package_jar(
    classes_dir: Path | None,
    out_jar: Path,
    extra_entries: dict[str, bytes] | None = None,
    extra_dirs: list[Path] | None = None,
) -> Path:
    out_jar.parent.mkdir(parents=True, exist_ok=True)
    written: set[str] = set()
    with zipfile.ZipFile(out_jar, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        if classes_dir and classes_dir.is_dir():
            for path in sorted(classes_dir.rglob("*")):
                if path.is_file():
                    rel = path.relative_to(classes_dir).as_posix()
                    zf.write(path, rel)
                    written.add(rel)
        for d in extra_dirs or []:
            if d.is_dir():
                for path in sorted(d.rglob("*")):
                    if path.is_file():
                        rel = path.relative_to(d).as_posix()
                        if rel not in written:
                            zf.write(path, rel)
                            written.add(rel)
        for name, data in sorted((extra_entries or {}).items()):
            if name not in written:
                zf.writestr(name, data)
                written.add(name)
    return out_jar


def compile_sources(
    work_dir: Path,
    toolchain: Toolchain,
    java_sources: dict[str, str] | None = None,
    kotlin_sources: dict[str, str] | None = None,
    extra_cp: list[Path] | None = None,
    data_resources: dict[str, bytes] | None = None,
    java_release: str = "21",
    kotlin_jvm_target: str = "21",
    include_android_jar: bool = False,
    javac_flags: list[str] | None = None,
    kotlinc_flags: list[str] | None = None,
) -> tuple[Path, Path | None]:
    """Compile Java and/or Kotlin sources into program.jar (and optional resources.jar)."""
    src_dir = work_dir / "src"
    cls_dir = work_dir / "classes"
    src_dir.mkdir(parents=True, exist_ok=True)
    cls_dir.mkdir(parents=True, exist_ok=True)

    java_files: list[str] = []
    kt_files: list[str] = []

    for rel, code in sorted((java_sources or {}).items()):
        p = src_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(code.lstrip("\n"), encoding="utf-8")
        java_files.append(str(p))

    for rel, code in sorted((kotlin_sources or {}).items()):
        p = src_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(code.lstrip("\n"), encoding="utf-8")
        kt_files.append(str(p))

    cp: list[Path] = list(extra_cp or [])
    if include_android_jar:
        cp.append(toolchain.android_jar)
    if kt_files and toolchain.kotlin_stdlib_jar and toolchain.kotlin_stdlib_jar not in cp:
        cp.append(toolchain.kotlin_stdlib_jar)

    if kt_files:
        if not toolchain.kotlinc_cp:
            raise RuntimeError("Kotlin compiler jars not found in toolchain")
        kt_cmd = [
            "java",
            "-cp",
            os.pathsep.join(str(p) for p in toolchain.kotlinc_cp),
            "org.jetbrains.kotlin.cli.jvm.K2JVMCompiler",
            "-jvm-target",
            kotlin_jvm_target,
            "-no-stdlib",
            "-d",
            str(cls_dir),
        ]
        if cp:
            kt_cmd.extend(["-classpath", os.pathsep.join(str(p) for p in cp)])
        if kotlinc_flags:
            kt_cmd.extend(kotlinc_flags)
        kt_cmd.extend(kt_files)
        # Pass java files to kotlinc too so Kotlin can resolve Java declarations in mixed projects
        kt_cmd.extend(java_files)
        rc, out, err, _ = run_cmd(kt_cmd, timeout=120)
        if rc != 0:
            raise RuntimeError(f"kotlinc failed (rc={rc}):\nSTDOUT:\n{out}\nSTDERR:\n{err}")

    if java_files:
        j_cp = [cls_dir] + cp if kt_files else cp
        j_cmd = ["javac", "-g", "-d", str(cls_dir)]
        if include_android_jar:
            # --release cannot be combined with android.jar on classpath for java.* classes cleanly in some cases
            j_cmd.extend(["-source", java_release, "-target", java_release])
        else:
            j_cmd.extend(["--release", java_release])
        if j_cp:
            j_cmd.extend(["-cp", os.pathsep.join(str(p) for p in j_cp)])
        if javac_flags:
            j_cmd.extend(javac_flags)
        j_cmd.extend(java_files)
        rc, out, err, _ = run_cmd(j_cmd, timeout=120)
        if rc != 0:
            raise RuntimeError(f"javac failed (rc={rc}):\nSTDOUT:\n{out}\nSTDERR:\n{err}")

    program_jar = package_jar(cls_dir, work_dir / "program.jar", extra_entries=data_resources)
    resources_jar: Path | None = None
    if data_resources:
        resources_jar = package_jar(None, work_dir / "resources.jar", extra_entries=data_resources)
    return program_jar, resources_jar


def _collect_dex_files(dex_dir: Path) -> list[Path]:
    return sorted(
        dex_dir.glob("*.dex"),
        key=lambda p: (0, "") if p.name == "classes.dex" else (1, p.name),
    )


def _extract_zip_to_dex_and_res(out_zip: Path, dex_dir: Path, res_jar: Path) -> list[Path]:
    dex_dir.mkdir(parents=True, exist_ok=True)
    has_res = False
    with zipfile.ZipFile(out_zip, "r") as zf, zipfile.ZipFile(res_jar, "w", zipfile.ZIP_DEFLATED) as rzf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            data = zf.read(info.filename)
            if info.filename.endswith(".dex") and "/" not in info.filename:
                (dex_dir / info.filename).write_bytes(data)
            else:
                rzf.writestr(info.filename, data)
                has_res = True
    if not has_res and res_jar.exists():
        # Keep empty zip valid for consistent downstream handling
        pass
    return _collect_dex_files(dex_dir)


def run_r8(
    out_dir: Path,
    toolchain: Toolchain,
    program_jars: list[Path],
    rules_files: list[Path],
    referenced_jars: list[Path] | None = None,
    boot_jars: list[Path] | None = None,
    min_api: int = 29,
    debuggable: bool = False,
    full_mode: bool = True,
    disable_tree_shaking: bool = False,
    disable_minification: bool = False,
    disable_desugaring: bool = False,
    input_mapping: Path | None = None,
    input_art_profile: Path | None = None,
    android_resources_in: Path | None = None,
    extra_r8_args: list[str] | None = None,
    timeout: int = 180,
) -> ToolRun:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    out_zip = out_dir / "r8_out.zip"
    dex_dir = out_dir / "dex"
    res_jar = out_dir / "base.jar"
    mapping_file = out_dir / "mapping.txt"
    art_profile_out = out_dir / "baseline-prof.txt" if input_art_profile else None
    shrunk_res_out = out_dir / "shrunk-resources.ap_" if android_resources_in else None

    cmd = [
        "java",
        "-Xmx2g",
        "-cp",
        str(toolchain.r8_jar),
        "com.android.tools.r8.R8",
        "--dex",
        "--debug" if debuggable else "--release",
        "--min-api",
        str(min_api),
        "--output",
        str(out_zip),
        "--pg-map-output",
        str(mapping_file),
    ]
    if not full_mode:
        cmd.append("--pg-compat")
    if disable_tree_shaking:
        cmd.append("--no-tree-shaking")
    if disable_minification:
        cmd.append("--no-minification")
    if disable_desugaring:
        cmd.append("--no-desugaring")
    if input_mapping:
        cmd.extend(["--pg-map", str(input_mapping)])
    if input_art_profile and art_profile_out:
        cmd.extend(["--art-profile", str(input_art_profile), str(art_profile_out)])
    if android_resources_in and shrunk_res_out:
        cmd.extend(["--android-resources", str(android_resources_in), str(shrunk_res_out)])
        cmd.extend(["--android-resources-usage-log", str(out_dir / "res-usage.log")])

    libs = boot_jars if boot_jars else [toolchain.android_jar]
    for lib in libs:
        cmd.extend(["--lib", str(lib)])
    for cp in referenced_jars or []:
        cmd.extend(["--classpath", str(cp)])
    for rf in rules_files:
        cmd.extend(["--pg-conf", str(rf)])
    if extra_r8_args:
        cmd.extend(extra_r8_args)
    for pj in program_jars:
        cmd.append(str(pj))

    rc, stdout, stderr, elapsed_ms = run_cmd(cmd, timeout=timeout)
    dex_files: list[Path] = []
    if rc == 0 and out_zip.is_file():
        dex_files = _extract_zip_to_dex_and_res(out_zip, dex_dir, res_jar)

    return ToolRun(
        tool="r8" if full_mode else "r8-compat",
        returncode=rc,
        stdout=stdout,
        stderr=stderr,
        elapsed_ms=elapsed_ms,
        out_dir=out_dir,
        dex_dir=dex_dir,
        dex_files=dex_files,
        mapping_file=mapping_file if mapping_file.is_file() else None,
        res_jar=res_jar if res_jar.is_file() else None,
        art_profile_out=art_profile_out if (art_profile_out and art_profile_out.is_file()) else None,
        shrunk_resources_out=shrunk_res_out if (shrunk_res_out and shrunk_res_out.is_file()) else None,
        command=cmd,
    )


def run_proguard(
    out_dir: Path,
    toolchain: Toolchain,
    program_jars: list[Path],
    rules_files: list[Path],
    referenced_jars: list[Path] | None = None,
    boot_jars: list[Path] | None = None,
    min_api: int = 29,
    disable_tree_shaking: bool = False,
    disable_minification: bool = False,
    timeout: int = 180,
) -> ToolRun:
    if not toolchain.proguard_jar or not toolchain.proguard_jar.is_file():
        raise RuntimeError("ProGuard jar not configured (--proguard-jar / PROGUARD_JAR)")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pg_jar_out = out_dir / "proguard_out.jar"
    dex_dir = out_dir / "dex"
    dex_dir.mkdir(parents=True, exist_ok=True)
    res_jar = out_dir / "base.jar"
    mapping_file = out_dir / "mapping.txt"

    cmd = ["java", "-Xmx2g", "-jar", str(toolchain.proguard_jar)]
    for pj in program_jars:
        cmd.extend(["-injars", str(pj)])
    cmd.extend(["-outjars", str(pg_jar_out)])
    libs = list(boot_jars if boot_jars else [toolchain.android_jar]) + list(referenced_jars or [])
    for lib in libs:
        cmd.extend(["-libraryjars", str(lib)])
    for rf in rules_files:
        cmd.append(f"@{rf}")
    cmd.extend(["-printmapping", str(mapping_file)])
    if disable_tree_shaking:
        cmd.append("-dontshrink")
    if disable_minification:
        cmd.append("-dontobfuscate")

    rc, stdout, stderr, elapsed_ms = run_cmd(cmd, timeout=timeout)
    dex_files: list[Path] = []
    if rc == 0 and pg_jar_out.is_file():
        # Extract non-class data resources into base.jar
        with zipfile.ZipFile(pg_jar_out, "r") as zf, zipfile.ZipFile(res_jar, "w", zipfile.ZIP_DEFLATED) as rzf:
            for info in zf.infolist():
                if not info.is_dir() and not info.filename.endswith(".class"):
                    rzf.writestr(info.filename, zf.read(info.filename))
        # Convert ProGuard JVM jar to DEX with d8 for ART comparison
        d8_cmd = [str(toolchain.d8), "--min-api", str(min_api), "--output", str(dex_dir)]
        for lib in libs:
            d8_cmd.extend(["--lib", str(lib)])
        d8_cmd.append(str(pg_jar_out))
        d8_rc, d8_out, d8_err, d8_ms = run_cmd(d8_cmd, timeout=timeout)
        elapsed_ms += d8_ms
        if d8_rc != 0:
            rc = d8_rc
            stderr += f"\n[d8 post-ProGuard failed]\n{d8_out}\n{d8_err}"
        else:
            dex_files = _collect_dex_files(dex_dir)

    return ToolRun(
        tool="proguard",
        returncode=rc,
        stdout=stdout,
        stderr=stderr,
        elapsed_ms=elapsed_ms,
        out_dir=out_dir,
        dex_dir=dex_dir,
        dex_files=dex_files,
        mapping_file=mapping_file if mapping_file.is_file() else None,
        res_jar=res_jar if res_jar.is_file() else None,
        command=cmd,
    )


def run_r8x(
    out_dir: Path,
    toolchain: Toolchain,
    program_jars: list[Path],
    rules_files: list[Path],
    referenced_jars: list[Path] | None = None,
    boot_jars: list[Path] | None = None,
    resources_jar: Path | None = None,
    min_api: int = 29,
    debuggable: bool = False,
    full_mode: bool = True,
    strict_full_mode: bool = True,
    disable_tree_shaking: bool = False,
    disable_minification: bool = False,
    disable_desugaring: bool = False,
    input_mapping: Path | None = None,
    input_art_profile: Path | None = None,
    android_resources_in: Path | None = None,
    inline_rules: list[str] | None = None,
    aapt_rules_file: Path | None = None,
    threads: int | None = None,
    timeout: int = 180,
) -> ToolRun:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dex_dir = out_dir / "dex"
    dex_dir.mkdir(parents=True, exist_ok=True)
    res_jar = out_dir / "base.jar"
    mapping_file = out_dir / "mapping.txt"
    art_profile_out = out_dir / "baseline-prof.txt" if input_art_profile else None
    shrunk_res_out = out_dir / "shrunk-resources.ap_" if android_resources_in else None

    res_shrink_cfg = None
    if android_resources_in and shrunk_res_out:
        res_shrink_cfg = {
            "enabled": True,
            "optimized_shrinking": True,
            "non_final_res_ids": True,
            "linked_resources_files": [str(android_resources_in)],
            "merged_not_compiled_res_dirs": [],
            "shrunk_resources_output_files": [str(shrunk_res_out)],
            "log_file": str(out_dir / "res-usage.log"),
        }

    req = {
        "schema_version": 1,
        "task_path": ":diff:run",
        "project_path": ":diff",
        "variant_name": "release",
        "tool_config": {
            "min_sdk_version": min_api,
            "debuggable": debuggable,
            "full_mode": full_mode,
            "strict_full_mode_for_keep_rules": strict_full_mode,
            "disable_tree_shaking": disable_tree_shaking,
            "disable_minification": disable_minification,
            "disable_desugaring": disable_desugaring,
            "output_type": "dex",
            "legacy_multi_dex": False,
            "main_dex_list_disallowed": True,
        },
        "inputs": {
            "program_classes": [str(p) for p in program_jars],
            "referenced_classes": [str(p) for p in (referenced_jars or [])],
            "boot_classpath": [str(p) for p in (boot_jars if boot_jars else [toolchain.android_jar])],
            "resources_jar": str(resources_jar) if resources_jar else None,
            "keep_rule_files": [
                {
                    "path": str(rf),
                    "origin_kind": "local_project",
                    "origin_label": f"diff:{rf.name}",
                }
                for rf in rules_files
            ],
            "inline_proguard_configurations": list(inline_rules or []),
            "aapt_rules_file": str(aapt_rules_file) if aapt_rules_file else None,
            "input_proguard_mapping": str(input_mapping) if input_mapping else None,
            "input_art_profile": str(input_art_profile) if input_art_profile else None,
            "input_startup_profile": None,
            "resource_shrinking": res_shrink_cfg,
        },
        "outputs": {
            "output_dex_dir": str(dex_dir),
            "output_classes_jar": None,
            "output_resources_jar": str(res_jar),
            "mapping_file": str(mapping_file),
            "mapping_partition_file": None,
            "seeds_file": str(out_dir / "seeds.txt"),
            "usage_file": str(out_dir / "usage.txt"),
            "configuration_file": None,
            "missing_keep_rules_file": None,
            "r8_metadata_file": None,
            "output_art_profile": str(art_profile_out) if art_profile_out else None,
        },
    }

    req_path = out_dir / "request.json"
    req_path.write_text(json.dumps(req, indent=2), encoding="utf-8")

    cmd = [str(toolchain.r8x_bin), "--request", str(req_path)]
    if threads is not None:
        cmd.extend(["--threads", str(threads)])

    rc, stdout, stderr, elapsed_ms = run_cmd(cmd, timeout=timeout)
    dex_files = _collect_dex_files(dex_dir) if rc == 0 else []

    return ToolRun(
        tool="r8x",
        returncode=rc,
        stdout=stdout,
        stderr=stderr,
        elapsed_ms=elapsed_ms,
        out_dir=out_dir,
        dex_dir=dex_dir,
        dex_files=dex_files,
        mapping_file=mapping_file if mapping_file.is_file() else None,
        res_jar=res_jar if res_jar.is_file() else None,
        art_profile_out=art_profile_out if (art_profile_out and art_profile_out.is_file()) else None,
        shrunk_resources_out=shrunk_res_out if (shrunk_res_out and shrunk_res_out.is_file()) else None,
        command=cmd,
    )
