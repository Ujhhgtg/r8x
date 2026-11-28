"""Differential test case orchestration, finding classification, and reporting."""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .compile import ToolRun, compile_sources, run_proguard, run_r8, run_r8x
from .config import Toolchain, discover_toolchain
from .inspect import diff_structural
from .runtime import (
    ExecResult,
    extract_stack_frames,
    retrace_text,
    run_art,
    run_d8_check,
    run_dex2oat,
    run_jvm,
)


@dataclass
class CaseSpec:
    name: str
    java_sources: dict[str, str] = field(default_factory=dict)
    kotlin_sources: dict[str, str] = field(default_factory=dict)
    program_jars: list[Path] = field(default_factory=list)
    referenced_jars: list[Path] = field(default_factory=list)
    boot_jars: list[Path] = field(default_factory=list)
    data_resources: dict[str, bytes] = field(default_factory=dict)
    rules_text: str = ""
    rules_files: list[Path] = field(default_factory=list)
    oracle: str = "r8"  # "r8", "r8-compat", "proguard"
    min_api: int = 29
    debuggable: bool = False
    full_mode: bool | None = None  # defaults to (oracle == "r8")
    strict_full_mode: bool | None = None  # defaults to full_mode
    disable_tree_shaking: bool = False
    disable_minification: bool = False
    disable_desugaring: bool = False
    main_class: str | None = None
    main_args: list[str] = field(default_factory=list)
    run_jvm: bool = True
    run_art: bool = True
    art_modes: tuple[str, ...] = ("Xint", "JIT")
    run_dex2oat: bool = False
    check_d8: bool = True
    check_retrace: bool = False
    check_kotlin_metadata: bool = True
    compare_stderr: bool = False
    java_release: str = "21"
    kotlin_jvm_target: str = "21"
    include_android_jar_in_javac: bool = False
    include_kotlin_stdlib_in_program: bool = False
    include_kotlin_stdlib_in_referenced: bool = False
    art_profile_text: str | None = None
    art_profile_file: Path | None = None
    android_resources_ap: Path | None = None
    input_mapping_text: str | None = None
    input_mapping_file: Path | None = None
    extra_r8_args: list[str] = field(default_factory=list)
    javac_flags: list[str] = field(default_factory=list)
    kotlinc_flags: list[str] = field(default_factory=list)
    timeout: int = 120


@dataclass
class Finding:
    severity: str  # "BUG", "WARN", "INFO"
    category: str
    summary: str
    details: Any = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "category": self.category,
            "summary": self.summary,
            "details": self.details,
        }


@dataclass
class DiffReport:
    case_name: str
    oracle_tool: str
    status: str  # "PASS", "WARN", "BUG"
    elapsed_ms: float
    work_dir: str
    findings: list[Finding] = field(default_factory=list)
    compile_info: dict[str, Any] = field(default_factory=dict)
    runtime_info: dict[str, Any] = field(default_factory=dict)
    structural: dict[str, Any] = field(default_factory=dict)

    def bug_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "BUG")

    def warn_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "WARN")

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_name": self.case_name,
            "oracle_tool": self.oracle_tool,
            "status": self.status,
            "elapsed_ms": round(self.elapsed_ms, 1),
            "work_dir": self.work_dir,
            "bug_count": self.bug_count(),
            "warn_count": self.warn_count(),
            "findings": [f.to_dict() for f in self.findings],
            "compile": self.compile_info,
            "runtime": self.runtime_info,
            "structural": self.structural,
        }


def load_case_dir(case_dir: Path) -> CaseSpec:
    """Load a test case from a directory containing src/, rules.pro, optional case.json, resources/, etc."""
    cfg: dict[str, Any] = {}
    cfg_file = case_dir / "case.json"
    if cfg_file.is_file():
        cfg = json.loads(cfg_file.read_text(encoding="utf-8"))

    java_sources: dict[str, str] = {}
    kotlin_sources: dict[str, str] = {}
    src_dir = case_dir / "src"
    if src_dir.is_dir():
        for p in sorted(src_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(src_dir).as_posix()
            if p.suffix == ".java":
                java_sources[rel] = p.read_text(encoding="utf-8")
            elif p.suffix == ".kt":
                kotlin_sources[rel] = p.read_text(encoding="utf-8")

    data_resources: dict[str, bytes] = {}
    res_dir = case_dir / "resources"
    if res_dir.is_dir():
        for p in sorted(res_dir.rglob("*")):
            if p.is_file():
                data_resources[p.relative_to(res_dir).as_posix()] = p.read_bytes()

    rules_files: list[Path] = []
    if (case_dir / "rules.pro").is_file():
        rules_files.append(case_dir / "rules.pro")
    for rf in cfg.get("rules_files", []):
        rules_files.append((case_dir / rf).resolve())

    program_jars = [(case_dir / p).resolve() for p in cfg.get("program_jars", [])]
    referenced_jars = [(case_dir / p).resolve() for p in cfg.get("referenced_jars", [])]
    art_prof = case_dir / "art-profile.txt"
    ap_file = case_dir / "linked.ap_"
    in_map = case_dir / "input-mapping.txt"

    return CaseSpec(
        name=cfg.get("name", case_dir.name),
        java_sources=java_sources,
        kotlin_sources=kotlin_sources,
        program_jars=program_jars,
        referenced_jars=referenced_jars,
        data_resources=data_resources,
        rules_text=cfg.get("rules_text", ""),
        rules_files=rules_files,
        oracle=cfg.get("oracle", "r8"),
        min_api=int(cfg.get("min_api", 29)),
        debuggable=bool(cfg.get("debuggable", False)),
        full_mode=cfg.get("full_mode", None),
        strict_full_mode=cfg.get("strict_full_mode", None),
        disable_tree_shaking=bool(cfg.get("disable_tree_shaking", False)),
        disable_minification=bool(cfg.get("disable_minification", False)),
        disable_desugaring=bool(cfg.get("disable_desugaring", False)),
        main_class=cfg.get("main_class"),
        main_args=list(cfg.get("main_args", [])),
        run_jvm=bool(cfg.get("run_jvm", True)),
        run_art=bool(cfg.get("run_art", True)),
        art_modes=tuple(cfg.get("art_modes", ["Xint", "JIT"])),
        run_dex2oat=bool(cfg.get("run_dex2oat", False)),
        check_d8=bool(cfg.get("check_d8", True)),
        check_retrace=bool(cfg.get("check_retrace", False)),
        check_kotlin_metadata=bool(cfg.get("check_kotlin_metadata", True)),
        compare_stderr=bool(cfg.get("compare_stderr", False)),
        java_release=str(cfg.get("java_release", "21")),
        kotlin_jvm_target=str(cfg.get("kotlin_jvm_target", "21")),
        include_android_jar_in_javac=bool(cfg.get("include_android_jar_in_javac", False)),
        include_kotlin_stdlib_in_program=bool(cfg.get("include_kotlin_stdlib_in_program", False)),
        include_kotlin_stdlib_in_referenced=bool(cfg.get("include_kotlin_stdlib_in_referenced", False)),
        art_profile_file=art_prof if art_prof.is_file() else (Path(cfg["art_profile_file"]) if cfg.get("art_profile_file") else None),
        android_resources_ap=ap_file if ap_file.is_file() else (Path(cfg["android_resources_ap"]) if cfg.get("android_resources_ap") else None),
        input_mapping_file=in_map if in_map.is_file() else (Path(cfg["input_mapping_file"]) if cfg.get("input_mapping_file") else None),
        extra_r8_args=list(cfg.get("extra_r8_args", [])),
        javac_flags=list(cfg.get("javac_flags", [])),
        kotlinc_flags=list(cfg.get("kotlinc_flags", [])),
    )


def _compare_exec(a: ExecResult, b: ExecResult, compare_stderr: bool) -> tuple[bool, dict[str, Any]]:
    diff: dict[str, Any] = {}
    if a.returncode != b.returncode:
        diff["returncode"] = {"oracle": a.returncode, "r8x": b.returncode}
    if a.normalized_stdout() != b.normalized_stdout():
        diff["stdout"] = {
            "oracle": a.normalized_stdout()[:2000],
            "r8x": b.normalized_stdout()[:2000],
        }
    if compare_stderr and a.normalized_stderr() != b.normalized_stderr():
        diff["stderr"] = {
            "oracle": a.normalized_stderr()[:2000],
            "r8x": b.normalized_stderr()[:2000],
        }
    return len(diff) == 0, diff


def run_diff_case(
    spec: CaseSpec,
    out_root: Path,
    toolchain: Toolchain | None = None,
) -> DiffReport:
    t0 = time.perf_counter()
    tc = toolchain or discover_toolchain()
    work_dir = out_root / spec.name
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    findings: list[Finding] = []
    full_mode = spec.full_mode if spec.full_mode is not None else (spec.oracle == "r8")
    strict_full = spec.strict_full_mode if spec.strict_full_mode is not None else full_mode

    # 1. Prepare inputs
    program_jars = list(spec.program_jars)
    referenced_jars = list(spec.referenced_jars)
    resources_jar: Path | None = None

    if spec.java_sources or spec.kotlin_sources:
        compiled_jar, res_jar = compile_sources(
            work_dir / "build",
            tc,
            java_sources=spec.java_sources,
            kotlin_sources=spec.kotlin_sources,
            extra_cp=referenced_jars + program_jars,
            data_resources=spec.data_resources or None,
            java_release=spec.java_release,
            kotlin_jvm_target=spec.kotlin_jvm_target,
            include_android_jar=spec.include_android_jar_in_javac,
            javac_flags=spec.javac_flags,
            kotlinc_flags=spec.kotlinc_flags,
        )
        program_jars.insert(0, compiled_jar)
        resources_jar = res_jar

    if spec.kotlin_sources and tc.kotlin_stdlib_jar:
        if spec.include_kotlin_stdlib_in_program:
            if tc.kotlin_stdlib_jar not in program_jars:
                program_jars.append(tc.kotlin_stdlib_jar)
        elif spec.include_kotlin_stdlib_in_referenced or not spec.include_kotlin_stdlib_in_program:
            # Default: bundle kotlin-stdlib in program_jars when ART execution is enabled so Kotlin runtime classes exist on device
            if spec.run_art and spec.main_class:
                if tc.kotlin_stdlib_jar not in program_jars:
                    program_jars.append(tc.kotlin_stdlib_jar)
            elif tc.kotlin_stdlib_jar not in referenced_jars:
                referenced_jars.append(tc.kotlin_stdlib_jar)

    rules_files = list(spec.rules_files)
    if spec.rules_text.strip() or not rules_files:
        rf = work_dir / "rules.pro"
        rf.write_text(spec.rules_text.lstrip("\n"), encoding="utf-8")
        rules_files.append(rf)

    art_prof_path = spec.art_profile_file
    if spec.art_profile_text is not None:
        art_prof_path = work_dir / "input-art-profile.txt"
        art_prof_path.write_text(spec.art_profile_text.lstrip("\n"), encoding="utf-8")

    in_map_path = spec.input_mapping_file
    if spec.input_mapping_text is not None:
        in_map_path = work_dir / "input-mapping.txt"
        in_map_path.write_text(spec.input_mapping_text.lstrip("\n"), encoding="utf-8")

    boot_jars = list(spec.boot_jars) if spec.boot_jars else [tc.android_jar]

    # 2. Run Oracle (R8 / R8-compat / ProGuard) and r8x
    if spec.oracle in ("r8", "r8-compat"):
        oracle_run = run_r8(
            work_dir / "oracle",
            tc,
            program_jars=program_jars,
            rules_files=rules_files,
            referenced_jars=referenced_jars,
            boot_jars=boot_jars,
            min_api=spec.min_api,
            debuggable=spec.debuggable,
            full_mode=(spec.oracle == "r8"),
            disable_tree_shaking=spec.disable_tree_shaking,
            disable_minification=spec.disable_minification,
            disable_desugaring=spec.disable_desugaring,
            input_mapping=in_map_path,
            input_art_profile=art_prof_path,
            android_resources_in=spec.android_resources_ap,
            extra_r8_args=spec.extra_r8_args,
            timeout=spec.timeout,
        )
    elif spec.oracle == "proguard":
        oracle_run = run_proguard(
            work_dir / "oracle",
            tc,
            program_jars=program_jars,
            rules_files=rules_files,
            referenced_jars=referenced_jars,
            boot_jars=boot_jars,
            min_api=spec.min_api,
            disable_tree_shaking=spec.disable_tree_shaking,
            disable_minification=spec.disable_minification,
            timeout=spec.timeout,
        )
    else:
        raise ValueError(f"Unsupported oracle: {spec.oracle}")

    r8x_run = run_r8x(
        work_dir / "r8x",
        tc,
        program_jars=program_jars,
        rules_files=rules_files,
        referenced_jars=referenced_jars,
        boot_jars=boot_jars,
        resources_jar=resources_jar,
        min_api=spec.min_api,
        debuggable=spec.debuggable,
        full_mode=full_mode,
        strict_full_mode=strict_full,
        disable_tree_shaking=spec.disable_tree_shaking,
        disable_minification=spec.disable_minification,
        disable_desugaring=spec.disable_desugaring,
        input_mapping=in_map_path,
        input_art_profile=art_prof_path,
        android_resources_in=spec.android_resources_ap,
        timeout=spec.timeout,
    )

    compile_info = {
        "oracle": {
            "tool": oracle_run.tool,
            "rc": oracle_run.returncode,
            "elapsed_ms": round(oracle_run.elapsed_ms, 1),
            "dex_files": [p.name for p in oracle_run.dex_files],
            "stderr_tail": oracle_run.stderr[-1000:],
        },
        "r8x": {
            "tool": r8x_run.tool,
            "rc": r8x_run.returncode,
            "elapsed_ms": round(r8x_run.elapsed_ms, 1),
            "dex_files": [p.name for p in r8x_run.dex_files],
            "stderr_tail": r8x_run.stderr[-1000:],
        },
    }

    if oracle_run.returncode != r8x_run.returncode:
        if oracle_run.returncode == 0 and r8x_run.returncode != 0:
            findings.append(
                Finding(
                    "BUG",
                    "COMPILE_CRASH",
                    f"r8x failed (rc={r8x_run.returncode}) while {oracle_run.tool} succeeded",
                    {"r8x_stderr": r8x_run.stderr[-2000:], "r8x_stdout": r8x_run.stdout[-1000:]},
                )
            )
        else:
            findings.append(
                Finding(
                    "WARN",
                    "COMPILE_STATUS_DIFF",
                    f"{oracle_run.tool} failed (rc={oracle_run.returncode}) while r8x succeeded",
                    {"oracle_stderr": oracle_run.stderr[-2000:]},
                )
            )

    if oracle_run.returncode != 0 or r8x_run.returncode != 0:
        status = "BUG" if any(f.severity == "BUG" for f in findings) else ("WARN" if findings else "PASS")
        return DiffReport(
            case_name=spec.name,
            oracle_tool=oracle_run.tool,
            status=status,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            work_dir=str(work_dir),
            findings=findings,
            compile_info=compile_info,
        )

    # 3. Structural & artifact diff
    structural = diff_structural(
        oracle_run,
        r8x_run,
        tc,
        check_kotlin_metadata=spec.check_kotlin_metadata,
    )

    if not structural["dexdump_ok"]["r8x"]:
        findings.append(
            Finding(
                "BUG",
                "DEXDUMP_FAIL",
                "r8x DEX failed dexdump verification",
                structural["dexdump_errors"]["r8x"],
            )
        )

    if not structural["mapping"]["r8x"]["hash_ok"]:
        findings.append(
            Finding(
                "BUG",
                "MAPPING_HASH_FAIL",
                f"r8x mapping failed Retrace --verify-mapping-file-hash: {structural['mapping']['r8x']['hash_msg']}",
            )
        )

    km = structural.get("kotlin_metadata")
    if km and km["r8x"]["fail"] > 0:
        findings.append(
            Finding(
                "BUG",
                "KOTLIN_METADATA_FAIL",
                f"r8x produced {km['r8x']['fail']}/{km['r8x']['total']} invalid @kotlin.Metadata annotations",
                km["r8x"]["failures"][:10],
            )
        )

    prof = structural.get("art_profile")
    if prof and not prof["r8x"].get("missing"):
        d_cls = prof["r8x"]["dangling_classes"]
        d_mth = prof["r8x"]["dangling_methods"]
        if d_cls or d_mth:
            findings.append(
                Finding(
                    "BUG",
                    "ART_PROFILE_DANGLING",
                    f"r8x emitted dangling ART profile entries (classes={len(d_cls)}, methods={len(d_mth)})",
                    {"dangling_classes": d_cls[:10], "dangling_methods": d_mth[:10]},
                )
            )

    ap = structural.get("android_resources")
    if ap and not ap["r8x"].get("missing"):
        if not ap["r8x"].get("aapt2_ok", False):
            findings.append(
                Finding(
                    "BUG",
                    "RESOURCE_AAPT2_FAIL",
                    f"r8x shrunk .ap_ failed aapt2 check: {ap['r8x'].get('aapt2_error')}",
                )
            )
        elif ap["resources_only_in_oracle"] or ap["resources_only_in_r8x"]:
            findings.append(
                Finding(
                    "WARN",
                    "RESOURCE_SHRINK_DIFF",
                    f"Android resource shrink diff: only_in_oracle={len(ap['resources_only_in_oracle'])}, only_in_r8x={len(ap['resources_only_in_r8x'])}",
                    {
                        "only_in_oracle": ap["resources_only_in_oracle"][:20],
                        "only_in_r8x": ap["resources_only_in_r8x"][:20],
                    },
                )
            )

    # Structural diffs (WARN / INFO)
    only_o = structural["classes"]["only_in_oracle"]
    only_x = structural["classes"]["only_in_r8x"]
    if only_o:
        findings.append(
            Finding(
                "WARN",
                "KEEP_CLASS_MISSING",
                f"{len(only_o)} class(es) kept by {oracle_run.tool} but absent in r8x",
                only_o[:30],
            )
        )
    if only_x:
        findings.append(
            Finding(
                "WARN",
                "KEEP_CLASS_EXTRA",
                f"{len(only_x)} class(es) kept by r8x but absent in {oracle_run.tool}",
                only_x[:30],
            )
        )
    if structural["obfuscation_diffs"]:
        findings.append(
            Finding(
                "WARN",
                "OBFUSCATION_MISMATCH",
                f"{len(structural['obfuscation_diffs'])} class(es) have different obfuscation status",
                structural["obfuscation_diffs"][:20],
            )
        )
    if structural["annotation_diffs"]:
        findings.append(
            Finding(
                "WARN",
                "ANNOTATION_DIFF",
                f"{len(structural['annotation_diffs'])} class(es) have annotation differences",
                dict(list(structural["annotation_diffs"].items())[:15]),
            )
        )
    dr = structural["data_resources"]
    if dr["only_in_oracle"] or dr["only_in_r8x"] or dr["content_diffs"]:
        findings.append(
            Finding(
                "WARN",
                "DATA_RESOURCE_DIFF",
                "Data resources / META-INF/services differ between oracle and r8x",
                dr,
            )
        )

    # 4. d8 re-ingestion check
    runtime_info: dict[str, Any] = {}
    if spec.check_d8:
        d8_ok, d8_msg = run_d8_check(r8x_run.dex_files, spec.min_api, tc, work_dir / "r8x")
        runtime_info["r8x_d8_check"] = {"ok": d8_ok, "msg": d8_msg[:500]}
        if not d8_ok:
            findings.append(
                Finding("BUG", "D8_REINGEST_FAIL", "r8x DEX rejected by d8", d8_msg[:1000])
            )

    # 5. dex2oat64 check
    if spec.run_dex2oat and tc.adb_serial:
        oat_o = run_dex2oat(oracle_run.dex_files, oracle_run.res_jar, tc, work_dir / "oracle")
        oat_x = run_dex2oat(r8x_run.dex_files, r8x_run.res_jar, tc, work_dir / "r8x")
        runtime_info["dex2oat"] = {"oracle": oat_o, "r8x": oat_x}
        if not oat_x.get("ok", True) and oat_o.get("ok", True):
            findings.append(
                Finding("BUG", "DEX2OAT_FAIL", "r8x DEX failed dex2oat64 verification while oracle passed", oat_x)
            )

    # 6. Runtime execution (JVM + ART)
    if spec.main_class:
        jvm_res: ExecResult | None = None
        if spec.run_jvm and not spec.include_android_jar_in_javac:
            jvm_cp = list(program_jars) + list(referenced_jars)
            if tc.kotlin_stdlib_jar and spec.kotlin_sources and tc.kotlin_stdlib_jar not in jvm_cp:
                jvm_cp.append(tc.kotlin_stdlib_jar)
            jvm_res = run_jvm(jvm_cp, spec.main_class, spec.main_args)
            runtime_info["jvm"] = jvm_res.to_dict()

        if spec.run_art and tc.adb_serial:
            art_o = run_art(
                oracle_run.dex_files,
                oracle_run.res_jar,
                spec.main_class,
                tc,
                work_dir / "oracle",
                main_args=spec.main_args,
                modes=spec.art_modes,
            )
            art_x = run_art(
                r8x_run.dex_files,
                r8x_run.res_jar,
                spec.main_class,
                tc,
                work_dir / "r8x",
                main_args=spec.main_args,
                modes=spec.art_modes,
            )
            runtime_info["art"] = {
                "oracle": {k: v.to_dict() for k, v in art_o.items()},
                "r8x": {k: v.to_dict() for k, v in art_x.items()},
            }

            for mode in spec.art_modes:
                eq, diff = _compare_exec(art_o[mode], art_x[mode], spec.compare_stderr)
                if not eq:
                    findings.append(
                        Finding(
                            "BUG",
                            f"SEMANTIC_MISMATCH_{mode}",
                            f"ART ({mode}) output/rc mismatch between {oracle_run.tool} and r8x",
                            diff,
                        )
                    )
                # Also check Xint vs JIT self-consistency on r8x
            if "Xint" in art_x and "JIT" in art_x:
                eq_self, diff_self = _compare_exec(art_x["Xint"], art_x["JIT"], False)
                if not eq_self:
                    findings.append(
                        Finding(
                            "BUG",
                            "ART_XINT_VS_JIT_MISMATCH",
                            "r8x ART Xint vs JIT produced different outputs",
                            diff_self,
                        )
                    )
            if jvm_res is not None and "Xint" in art_x and "Xint" in art_o:
                # If oracle matches JVM, any r8x vs JVM mismatch is extra evidence
                eq_oj, _ = _compare_exec(jvm_res, art_o["Xint"], False)
                eq_xj, diff_xj = _compare_exec(jvm_res, art_x["Xint"], False)
                if eq_oj and not eq_xj and not any(f.category.startswith("SEMANTIC_MISMATCH") for f in findings):
                    findings.append(
                        Finding(
                            "BUG",
                            "SEMANTIC_MISMATCH_JVM",
                            "r8x ART output differs from JVM golden (while oracle matched JVM)",
                            diff_xj,
                        )
                    )

            # 7. Optional Retrace round-trip comparison
            if spec.check_retrace and "Xint" in art_o and "Xint" in art_x:
                o_trace = art_o["Xint"].normalized_stdout() + "\n" + art_o["Xint"].normalized_stderr()
                x_trace = art_x["Xint"].normalized_stdout() + "\n" + art_x["Xint"].normalized_stderr()
                if oracle_run.mapping_file and r8x_run.mapping_file:
                    o_ret = retrace_text(oracle_run.mapping_file, o_trace, tc)
                    x_ret = retrace_text(r8x_run.mapping_file, x_trace, tc)
                    o_frames = extract_stack_frames(o_ret)
                    x_frames = extract_stack_frames(x_ret)
                    runtime_info["retrace"] = {
                        "oracle_frames": o_frames,
                        "r8x_frames": x_frames,
                    }
                    if o_frames != x_frames:
                        findings.append(
                            Finding(
                                "BUG",
                                "RETRACE_MISMATCH",
                                f"Retraced stack frames differ (oracle={len(o_frames)}, r8x={len(x_frames)})",
                                {"oracle": o_frames[:20], "r8x": x_frames[:20]},
                            )
                        )

    status = "BUG" if any(f.severity == "BUG" for f in findings) else ("WARN" if any(f.severity == "WARN" for f in findings) else "PASS")
    return DiffReport(
        case_name=spec.name,
        oracle_tool=oracle_run.tool,
        status=status,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        work_dir=str(work_dir),
        findings=findings,
        compile_info=compile_info,
        runtime_info=runtime_info,
        structural=structural,
    )


def diff_existing_outputs(
    name: str,
    oracle_dex_dir: Path,
    oracle_map: Path | None,
    r8x_dex_dir: Path,
    r8x_map: Path | None,
    oracle_res_jar: Path | None = None,
    r8x_res_jar: Path | None = None,
    oracle_art_profile: Path | None = None,
    r8x_art_profile: Path | None = None,
    oracle_ap: Path | None = None,
    r8x_ap: Path | None = None,
    toolchain: Toolchain | None = None,
    check_kotlin_metadata: bool = True,
) -> dict[str, Any]:
    tc = toolchain or discover_toolchain()

    def collect(d: Path) -> list[Path]:
        if d.is_file() and d.suffix == ".dex":
            return [d]
        return sorted(d.glob("*.dex"), key=lambda p: (0, "") if p.name == "classes.dex" else (1, p.name))

    o_run = ToolRun(
        tool="r8",
        returncode=0,
        stdout="",
        stderr="",
        elapsed_ms=0.0,
        out_dir=oracle_dex_dir.parent,
        dex_dir=oracle_dex_dir,
        dex_files=collect(oracle_dex_dir),
        mapping_file=oracle_map,
        res_jar=oracle_res_jar,
        art_profile_out=oracle_art_profile,
        shrunk_resources_out=oracle_ap,
    )
    x_run = ToolRun(
        tool="r8x",
        returncode=0,
        stdout="",
        stderr="",
        elapsed_ms=0.0,
        out_dir=r8x_dex_dir.parent,
        dex_dir=r8x_dex_dir,
        dex_files=collect(r8x_dex_dir),
        mapping_file=r8x_map,
        res_jar=r8x_res_jar,
        art_profile_out=r8x_art_profile,
        shrunk_resources_out=r8x_ap,
    )
    res = diff_structural(o_run, x_run, tc, check_kotlin_metadata=check_kotlin_metadata, max_member_diffs=100)
    res["name"] = name
    return res


def run_suite(
    cases: list[CaseSpec],
    out_root: Path,
    toolchain: Toolchain | None = None,
    verbose: bool = True,
) -> list[DiffReport]:
    tc = toolchain or discover_toolchain()
    out_root.mkdir(parents=True, exist_ok=True)
    reports: list[DiffReport] = []
    for spec in cases:
        rep = run_diff_case(spec, out_root, tc)
        reports.append(rep)
        if verbose:
            tag = rep.status
            summary = f"[{tag:4s}] {spec.name} ({rep.oracle_tool}, {rep.elapsed_ms:.0f}ms) bugs={rep.bug_count()} warns={rep.warn_count()}"
            print(summary, flush=True)
            for f in rep.findings:
                if f.severity in ("BUG", "WARN"):
                    print(f"       - [{f.severity}] {f.category}: {f.summary}", flush=True)
    return reports


def format_report_md(reports: list[DiffReport]) -> str:
    lines: list[str] = ["# r8x Differential Test Report", ""]
    total = len(reports)
    bugs = sum(1 for r in reports if r.status == "BUG")
    warns = sum(1 for r in reports if r.status == "WARN")
    passes = sum(1 for r in reports if r.status == "PASS")
    lines.append(f"- Total cases: **{total}** (PASS={passes}, WARN={warns}, BUG={bugs})")
    lines.append("")
    lines.append("| Case | Oracle | Status | Bugs | Warns | Oracle DEX (B) | r8x DEX (B) | Delta (B) | Time (ms) |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|")
    for r in reports:
        m = r.structural.get("metrics", {})
        ob = m.get("oracle", {}).get("total_bytes", "-")
        xb = m.get("r8x", {}).get("total_bytes", "-")
        db = m.get("delta_bytes", "-")
        lines.append(
            f"| `{r.case_name}` | `{r.oracle_tool}` | **{r.status}** | {r.bug_count()} | {r.warn_count()} | {ob} | {xb} | {db} | {r.elapsed_ms:.0f} |"
        )
    lines.append("")
    for r in reports:
        if not r.findings:
            continue
        lines.append(f"## `{r.case_name}` ({r.status})")
        lines.append("")
        for f in r.findings:
            lines.append(f"- **[{f.severity}] `{f.category}`**: {f.summary}")
            if f.details is not None:
                snippet = json.dumps(f.details, ensure_ascii=False, indent=2)
                if len(snippet) > 1500:
                    snippet = snippet[:1500] + "\n... (truncated)"
                lines.append("```json")
                lines.append(snippet)
                lines.append("```")
        lines.append("")
    return "\n".join(lines)
