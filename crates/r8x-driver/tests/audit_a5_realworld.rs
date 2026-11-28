//! a5-realworld 审计回归测试（真实规模差分 / 边界输入 / 产物完整性）。
//!
//! 这些测试在**当前代码上是红的**（预期）。每条都对应 `docs/audit/a5-realworld.md`
//! 中的一个 finding；修复后应转绿。
//!
//! 覆盖：
//! * BUG-A5-03 `min_sdk_version` 未被消费 → DEX 版本恒 `039`
//! * BUG-A5-05 request 声明的输出未全部写出
//! * BUG-A5-07 R8 会拒绝的非法 keep 规则被静默接受
//!
//! 需要真实 jar 的 finding 无法在单元测试里自包含构造，改用脚本复现：
//! * BUG-A5-01 / BUG-A5-02 `work/audit/a5/gen/repro_keep.py`（ART 已复现崩溃）
//! * BUG-A5-04 / BUG-A5-06 `work/audit/a5/gen/boundaries.py`
//!
//! 运行：`cargo test -p r8x-driver --test audit_a5_realworld -- --nocapture`

use std::fs;
use std::path::{Path, PathBuf};

use r8x_driver::{DriverOptions, compile};

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

/// 一个自包含的临时目录（proc 唯一，避免并发测试互相踩）。
fn scratch(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("r8x-a5-{}-{tag}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

/// 写一个最小 request.json。`min_sdk` 与三个可选输出路径可调，其余固定。
///
/// program / boot 用**空目录**（r8x 支持目录输入），因此产出是 0 类的空 DEX —— 足以
/// 观察 DEX 版本头与输出完整性，而不依赖 android.jar 等外部输入。
fn write_request(
    dir: &Path,
    min_sdk: u32,
    program: &Path,
    boot: &Path,
    with_optional_outputs: bool,
) -> PathBuf {
    fs::create_dir_all(dir.join("dex")).unwrap();
    let dex_dir = dir.join("dex");
    let mapping = dir.join("mapping.txt");
    let res_jar = dir.join("base.jar");
    let (mapping_prt, seeds, usage, cfg, missing, metadata, art_profile) =
        if with_optional_outputs {
            (
                format!("\"{}\"", dir.join("mapping.prt").display()),
                format!("\"{}\"", dir.join("seeds.txt").display()),
                format!("\"{}\"", dir.join("usage.txt").display()),
                format!("\"{}\"", dir.join("configuration.txt").display()),
                format!("\"{}\"", dir.join("missing_rules.txt").display()),
                format!("\"{}\"", dir.join("r8-metadata.dat").display()),
                format!("\"{}\"", dir.join("baseline-prof.txt").display()),
            )
        } else {
            ("null".into(), "null".into(), "null".into(),
             "null".into(), "null".into(), "null".into(), "null".into())
        };

    let json = format!(
        r#"{{
  "schema_version": 1,
  "task_path": ":a5:minifyRelease",
  "project_path": ":a5",
  "variant_name": "release",
  "tool_config": {{
    "min_sdk_version": {min_sdk},
    "debuggable": false,
    "full_mode": true,
    "strict_full_mode_for_keep_rules": true,
    "disable_tree_shaking": false,
    "disable_minification": false,
    "disable_desugaring": false,
    "output_type": "dex",
    "legacy_multi_dex": false,
    "main_dex_list_disallowed": true
  }},
  "inputs": {{
    "program_classes": ["{program}"],
    "referenced_classes": [],
    "boot_classpath": ["{boot}"],
    "resources_jar": null,
    "keep_rule_files": [],
    "inline_proguard_configurations": [],
    "aapt_rules_file": null,
    "input_proguard_mapping": null,
    "input_art_profile": null,
    "input_startup_profile": null,
    "resource_shrinking": null
  }},
  "outputs": {{
    "output_dex_dir": "{dex_dir}",
    "output_classes_jar": null,
    "output_resources_jar": "{res_jar}",
    "mapping_file": "{mapping}",
    "mapping_partition_file": {mapping_prt},
    "seeds_file": {seeds},
    "usage_file": {usage},
    "configuration_file": {cfg},
    "missing_keep_rules_file": {missing},
    "r8_metadata_file": {metadata},
    "output_art_profile": {art_profile}
  }}
}}
"#,
        min_sdk = min_sdk,
        program = program.display(),
        boot = boot.display(),
        dex_dir = dex_dir.display(),
        res_jar = res_jar.display(),
        mapping = mapping.display(),
        mapping_prt = mapping_prt,
        seeds = seeds,
        usage = usage,
        cfg = cfg,
        missing = missing,
        metadata = metadata,
        art_profile = art_profile,
    );
    let path = dir.join("request.json");
    fs::write(&path, json).expect("write request.json");
    path
}

fn dex_magic(dex_dir: &Path) -> Vec<u8> {
    let dex = dex_dir.join("classes.dex");
    let bytes = fs::read(&dex).expect("classes.dex must exist");
    bytes[0..8].to_vec()
}

// ---------------------------------------------------------------------------
// BUG-A5-03: min_sdk_version 完全未被消费
// ---------------------------------------------------------------------------

/// R8 9.5.29 在 `--min-api 21` 时选 DEX `035`（`DexVersion.getDexVersion`：api < N(24)
/// → V35，见 r8 src/src/main/java/com/android/tools/r8/utils/DexVersion.java:96-106）。
/// r8x 的 `compile_inner` 完全不读 `min_sdk_version`，writer 硬编码 `dex\n039\0`
/// （crates/r8x-dex/src/writer.rs:1132），所以这里会拿到 `039`。
#[test]
fn dex_version_follows_min_sdk_version() {
    for (min_sdk, expected) in [(21u32, b"dex\n035\0".as_slice()), (29, b"dex\n039\0")] {
        let dir = scratch(&format!("dexver{min_sdk}"));
        let program = dir.join("program");
        let boot = dir.join("boot");
        fs::create_dir_all(&program).unwrap();
        fs::create_dir_all(&boot).unwrap();
        let req = write_request(&dir, min_sdk, &program, &boot, false);
        compile(&req, DriverOptions::default()).expect("compile must succeed");
        let magic = dex_magic(&dir.join("dex"));
        assert_eq!(
            magic,
            expected,
            "min_sdk_version={min_sdk}: DEX version must follow the min API \
             (R8 DexVersion.getDexVersion); got {:?}",
            String::from_utf8_lossy(&magic)
        );
        let _ = fs::remove_dir_all(&dir);
    }
}

#[test]
fn default_interface_methods_are_desugared_below_api_24() {
    let dir = scratch("minapi21_iface");
    let src_dir = dir.join("src");
    let program = dir.join("program");
    let boot = dir.join("boot");
    fs::create_dir_all(src_dir.join("p")).unwrap();
    fs::create_dir_all(&program).unwrap();
    fs::create_dir_all(&boot).unwrap();

    fs::write(
        src_dir.join("p/I.java"),
        "package p;\npublic interface I { default String hi() { return \"I\"; } }\n",
    )
    .unwrap();
    fs::write(
        src_dir.join("p/Main.java"),
        "package p;\npublic class Main { public static void main(String[] a) { I i = new I(){}; System.out.println(i.hi()); } }\n",
    )
    .unwrap();
    let javac_ok = std::process::Command::new("javac")
        .args([
            "--release",
            "17",
            "-d",
            program.to_str().unwrap(),
            src_dir.join("p/I.java").to_str().unwrap(),
            src_dir.join("p/Main.java").to_str().unwrap(),
        ])
        .status()
        .expect("run javac")
        .success();
    assert!(javac_ok, "javac failed");

    let keep_file = dir.join("keep.pro");
    fs::write(
        &keep_file,
        "-keep class p.Main { public static void main(java.lang.String[]); }\n\
         -keep class p.I { *; }\n\
         -dontwarn **\n",
    )
    .unwrap();

    let req = write_request(&dir, 21, &program, &boot, false);
    let mut txt = fs::read_to_string(&req).unwrap();
    let keep_entry = format!(
        "\"keep_rule_files\": [{{\"path\": \"{}\", \"origin_kind\": \"local_project\", \"origin_label\": \"test\"}}]",
        keep_file.display()
    );
    txt = txt.replace("\"keep_rule_files\": []", &keep_entry);
    fs::write(&req, txt).unwrap();

    compile(&req, DriverOptions::default()).expect("compile min_sdk=21 must succeed");
    assert_eq!(dex_magic(&dir.join("dex")), b"dex\n035\0");

    let mapping = fs::read_to_string(dir.join("mapping.txt")).unwrap();
    assert!(
        mapping.contains("p.I$-CC"),
        "expected companion class p.I$-CC for min_sdk=21 default interface method:\n{mapping}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn tool_config_disable_flags_and_legacy_multidex_are_honored() {
    let dir = scratch("toolcfg_flags");
    let src_dir = dir.join("src");
    let program = dir.join("program");
    let boot = dir.join("boot");
    fs::create_dir_all(src_dir.join("p")).unwrap();
    fs::create_dir_all(&program).unwrap();
    fs::create_dir_all(&boot).unwrap();

    fs::write(
        src_dir.join("p/Main.java"),
        "package p;\npublic class Main { public static void main(String[] a) {} }\n",
    )
    .unwrap();
    fs::write(
        src_dir.join("p/NeverUsed.java"),
        "package p;\npublic class NeverUsed { public static int w() { return 99; } }\n",
    )
    .unwrap();
    assert!(
        std::process::Command::new("javac")
            .args([
                "--release",
                "17",
                "-d",
                program.to_str().unwrap(),
                src_dir.join("p/Main.java").to_str().unwrap(),
                src_dir.join("p/NeverUsed.java").to_str().unwrap(),
            ])
            .status()
            .unwrap()
            .success()
    );

    let keep_file = dir.join("keep.pro");
    fs::write(
        &keep_file,
        "-keep class p.Main { public static void main(java.lang.String[]); }\n-dontwarn **\n",
    )
    .unwrap();

    // 1. disable_tree_shaking=true keeps NeverUsed; disable_minification=true preserves names.
    let req = write_request(&dir, 29, &program, &boot, false);
    let txt = fs::read_to_string(&req)
        .unwrap()
        .replace("\"disable_tree_shaking\": false", "\"disable_tree_shaking\": true")
        .replace("\"disable_minification\": false", "\"disable_minification\": true")
        .replace(
            "\"keep_rule_files\": []",
            &format!(
                "\"keep_rule_files\": [{{\"path\": \"{}\", \"origin_kind\": \"local_project\", \"origin_label\": \"test\"}}]",
                keep_file.display()
            ),
        );
    fs::write(&req, txt).unwrap();
    compile(&req, DriverOptions::default()).expect("compile with disable flags must succeed");
    let mapping = fs::read_to_string(dir.join("mapping.txt")).unwrap();
    assert!(
        mapping.contains("p.NeverUsed -> p.NeverUsed:"),
        "disable_tree_shaking + disable_minification must preserve p.NeverUsed unminified:\n{mapping}"
    );

    // 2. legacy_multi_dex=true with min_sdk_version < 21 fails explicitly instead of silently ignoring.
    let req_bad = dir.join("req_legacy.json");
    let txt_bad = fs::read_to_string(&req)
        .unwrap()
        .replace("\"min_sdk_version\": 29", "\"min_sdk_version\": 19")
        .replace("\"legacy_multi_dex\": false", "\"legacy_multi_dex\": true");
    fs::write(&req_bad, txt_bad).unwrap();
    assert!(
        compile(&req_bad, DriverOptions::default()).is_err(),
        "legacy_multi_dex with min_sdk < 21 must fail explicitly"
    );

    let _ = fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// BUG-A5-05: 声明的输出未写出
// ---------------------------------------------------------------------------

/// request 里声明了 7 个可选输出；r8x 的 `compile_inner` 只写 dex / base.jar /
/// mapping.txt / configuration.txt（crates/r8x-driver/src/lib.rs:445-488）。
/// R8 9.5.29 在同一组开关下会产出 `mapping.prt`、`r8-metadata.dat` 与 rewrite 后的
/// `baseline-prof.txt`（实测 `work/audit/a5/logs/r8-artifacts.json`）。
#[test]
fn all_requested_outputs_are_written() {
    let dir = scratch("outputs");
    let program = dir.join("program");
    let boot = dir.join("boot");
    fs::create_dir_all(&program).unwrap();
    fs::create_dir_all(&boot).unwrap();
    let req = write_request(&dir, 29, &program, &boot, true);
    compile(&req, DriverOptions::default()).expect("compile must succeed");

    let expected = [
        "mapping.prt",
        "seeds.txt",
        "usage.txt",
        "configuration.txt",
        "missing_rules.txt",
        "r8-metadata.dat",
        "baseline-prof.txt",
    ];
    let missing: Vec<&str> = expected
        .iter()
        .copied()
        .filter(|name| !dir.join(name).exists())
        .collect();
    assert!(
        missing.is_empty(),
        "requested output artifacts were not written: {missing:?} \
         (R8 9.5.29 writes mapping.prt / r8-metadata.dat / rewritten baseline-prof.txt \
          for the same flags; the Gradle plugin papers over 6 of them with empty placeholders \
          but output_art_profile has no fallback)"
    );
    let _ = fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// BUG-A5-07: 非法 keep 规则被静默接受
// ---------------------------------------------------------------------------

/// `-if class p.Alpha` 的类名里没有通配符，因此 `<1>` 无对应捕获。
/// R8：`Wildcard <1> is invalid (only seen 0 at this point). Compilation failed`
/// （红：r8x 的 parser 不做该计数校验）。
#[test]
fn invalid_if_backreference_is_rejected() {
    let rules =
        "-if class p.Alpha -keep class <1> { *; }\n";
    let parsed = r8x_proguard::parse_rules_str_with_origin(rules, "audit_a5.pro");
    assert!(
        parsed.is_err(),
        "a `<1>` backreference without any wildcard in the -if class spec must be rejected \
         (R8 ProguardConfigurationParser: \"Wildcard <1> is invalid\")"
    );
}

/// R8 要求 `InnerClasses` 必须与 `EnclosingMethod` 一起 keep：
/// `Error: Attribute InnerClasses requires EnclosingMethod attribute. Check -keepattributes directive.`
/// （红：r8x 接受该组合）。
#[test]
fn innerclasses_requires_enclosing_method() {
    let rules = "-keepattributes Signature,InnerClasses\n";
    let parsed = r8x_proguard::parse_rules_str_with_origin(rules, "audit_a5.pro");
    assert!(
        parsed.is_err(),
        "`-keepattributes InnerClasses` without `EnclosingMethod` must be rejected \
         (R8 AttributesChecker dependency)"
    );
}

#[test]
fn obfuscated_build_without_linenumbertable_retains_pc2pc_and_map_id_while_dontobfuscate_clears_ranges() {
    let dir = scratch("u07_noattrs");
    let src_dir = dir.join("src");
    let program = dir.join("program");
    let boot = dir.join("boot");
    fs::create_dir_all(src_dir.join("p")).unwrap();
    fs::create_dir_all(&program).unwrap();
    fs::create_dir_all(&boot).unwrap();

    fs::write(
        src_dir.join("p/Main.java"),
        "package p;\npublic class Main {\n  static void deep() { throw new IllegalStateException(\"boom\"); }\n  public static void main(String[] a) { deep(); }\n}\n",
    )
    .unwrap();
    assert!(
        std::process::Command::new("javac")
            .args([
                "-g",
                "--release",
                "17",
                "-d",
                program.to_str().unwrap(),
                src_dir.join("p/Main.java").to_str().unwrap(),
            ])
            .status()
            .unwrap()
            .success()
    );

    // Obfuscated build without LineNumberTable / SourceFile -> pc2pc line numbers + r8-map-id SourceFile
    let keep_obf = dir.join("keep_obf.pro");
    fs::write(
        &keep_obf,
        "-keep class p.Main { public static void main(java.lang.String[]); }\n-dontwarn **\n",
    )
    .unwrap();
    let req_obf = write_request(&dir, 29, &program, &boot, false);
    let txt_obf = fs::read_to_string(&req_obf).unwrap().replace(
        "\"keep_rule_files\": []",
        &format!(
            "\"keep_rule_files\": [{{\"path\": \"{}\", \"origin_kind\": \"local_project\", \"origin_label\": \"test\"}}]",
            keep_obf.display()
        ),
    );
    fs::write(&req_obf, txt_obf).unwrap();
    compile(&req_obf, DriverOptions::default()).expect("obf compile succeeds");
    let map_obf = fs::read_to_string(dir.join("mapping.txt")).unwrap();
    let map_id = map_obf
        .lines()
        .find_map(|l| l.strip_prefix("# pg_map_id: "))
        .expect("pg_map_id present")
        .trim();
    assert!(map_obf.contains("deep"), "inlined deep frame must survive: {map_obf}");
    let dex_bytes = fs::read(dir.join("dex/classes.dex")).unwrap();
    let expected_sf = format!("r8-map-id-{map_id}");
    assert!(
        dex_bytes.windows(expected_sf.len()).any(|w| w == expected_sf.as_bytes()),
        "DEX must contain SourceFile `{expected_sf}` when SourceFile attr not kept in pc2pc mode"
    );

    // -dontobfuscate without LineNumberTable -> no line numbers in mapping either
    let keep_noobf = dir.join("keep_noobf.pro");
    fs::write(
        &keep_noobf,
        "-dontobfuscate\n-keep class p.Main { public static void main(java.lang.String[]); }\n-dontwarn **\n",
    )
    .unwrap();
    let req_noobf = dir.join("req_noobf.json");
    let txt_noobf = fs::read_to_string(&req_obf)
        .unwrap()
        .replace(keep_obf.to_str().unwrap(), keep_noobf.to_str().unwrap());
    fs::write(&req_noobf, txt_noobf).unwrap();
    compile(&req_noobf, DriverOptions::default()).expect("dontobf compile succeeds");
    let map_noobf = fs::read_to_string(dir.join("mapping.txt")).unwrap();
    let has_line_ranges = map_noobf
        .lines()
        .any(|l| l.starts_with("    ") && l.trim_start().as_bytes().first().is_some_and(u8::is_ascii_digit));
    assert!(
        !has_line_ranges,
        "-dontobfuscate without LineNumberTable must not emit phantom line ranges:\n{map_noobf}"
    );

    let _ = fs::remove_dir_all(&dir);
}
