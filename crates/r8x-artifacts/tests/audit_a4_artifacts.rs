//! Regression tests for audit findings `BUG-A4-01 .. BUG-A4-06`
//! (see `docs/audit/a4-artifacts.md`).
//!
//! The tests that assert R8-9.5.29-parity for `mapping.txt` metadata and for
//! `.kotlin_module` rewriting **fail on the current tree on purpose** (the audit found the
//! defects); the services tests pass today and are here to pin the behaviour that was verified
//! end-to-end on ART (`work/audit/a4/repro/services1.py`).

use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use r8x_artifacts::{extract_service_providers, write_proguard_mapping, write_shrunk_resources_jar};
use r8x_ir::{
    ClassMapping, FieldMapping, InlineFrame, MappedLineRange, MappingReport, MethodMapping,
};
use rustc_hash::{FxHashMap, FxHashSet};
use zip::write::SimpleFileOptions;
use zip::{ZipArchive, ZipWriter};

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("r8x-audit-a4-{}-{}", name, std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn emit(report: &MappingReport, dir: &Path) -> String {
    let out = dir.join("mapping.txt");
    write_proguard_mapping(report, &out).unwrap();
    fs::read_to_string(&out).unwrap()
}

/// Lines that carry a minified range inside one class block, in file order.
fn ranged_lines(mapping: &str) -> Vec<&str> {
    mapping
        .lines()
        .filter(|l| l.starts_with("    ") && !l.trim_start().starts_with('#'))
        .collect()
}

fn range_start(line: &str) -> Option<u32> {
    let rest = line.strip_prefix("    ")?;
    if rest.starts_with('#') {
        return None;
    }
    let first = rest.split(':').next()?;
    first.parse::<u32>().ok()
}

/// Synthetic (compiler-generated) classes that `r8x` materialises during optimisation and that
/// therefore become "original" names in `mapping.txt`.
const SYNTHETIC_CLASS: &str = "$r8x$EnumUnboxingLocalUtility$0";

fn report_with_synthetic_inline_frame() -> MappingReport {
    MappingReport {
        classes: vec![ClassMapping {
            synthesized: false,
            orig_name: "p/Main".to_owned(),
            obf_name: "p/Main".to_owned(),
            orig_source_file: Some("Main.java".to_owned()),
            fields: vec![FieldMapping {
                synthesized: false,
                orig_name: "count".to_owned(),
                obf_name: "a".to_owned(),
                orig_descriptor: "I".to_owned(),
            }],
            methods: vec![MethodMapping {
                synthesized: false,
                outline: false,
                orig_name: "main".to_owned(),
                obf_name: "main".to_owned(),
                orig_descriptor: "([Ljava/lang/String;)V".to_owned(),
                non_inlined_line_ranges: Vec::new(),
                pc_line_ranges: vec![(1, 3, 22), (4, 5, 23), (31, 47, 24)],
                mapped_lines: vec![
                    MappedLineRange {
                        outline_callsite: None,
                        mapped_start: 6,
                        mapped_end: 12,
                        frames: vec![
                            InlineFrame {
                                synthesized: true,
                                orig_class: SYNTHETIC_CLASS.to_owned(),
                                orig_method: "valueOf$0".to_owned(),
                                orig_descriptor: "(Ljava/lang/String;)I".to_owned(),
                                // compiler-synthesised code has no original line
                                orig_line: 0,
                            },
                            InlineFrame {
                                synthesized: false,
                                orig_class: "p/Main".to_owned(),
                                orig_method: "main".to_owned(),
                                orig_descriptor: "([Ljava/lang/String;)V".to_owned(),
                                orig_line: 27,
                            },
                        ],
                    },
                    MappedLineRange {
                        outline_callsite: None,
                        mapped_start: 15,
                        mapped_end: 16,
                        frames: vec![
                            InlineFrame {
                                synthesized: false,
                                orig_class: "p/Mode".to_owned(),
                                orig_method: "valueOf".to_owned(),
                                orig_descriptor: "(Ljava/lang/String;)Lp/Mode;".to_owned(),
                                orig_line: 8,
                            },
                            InlineFrame {
                                synthesized: false,
                                orig_class: "p/Main".to_owned(),
                                orig_method: "main".to_owned(),
                                orig_descriptor: "([Ljava/lang/String;)V".to_owned(),
                                orig_line: 27,
                            },
                        ],
                    },
                ],
            }],
        }],
    }
}

#[test]
fn mapping_omits_synthesized_inner_frames_without_marking_their_caller() {
    let dir = scratch("synth-frame");
    let txt = emit(&report_with_synthetic_inline_frame(), &dir);
    assert!(!txt.contains(SYNTHETIC_CLASS), "{txt}");
    assert!(!txt.contains("com.android.tools.r8.synthesized"), "{txt}");
    assert!(txt.contains("6:12:void main(java.lang.String[]):27 -> main"), "{txt}");
    let _ = fs::remove_dir_all(&dir);
}

/// BUG-A4-01 (class level): R8 tags synthesised classes with a `synthesized` marker and gives
/// them `# {"id":"sourceFile","fileName":"R8$$SyntheticClass"}`. Without a source file, Retrace
/// derives an empty file name, which is what makes retraced r8x frames read `(.java:<pc>)`.
#[test]
fn mapping_marks_synthesized_classes() {
    let dir = scratch("synth-class");
    let report = MappingReport {
        classes: vec![ClassMapping {
            synthesized: true,
            orig_name: "$r8x$Outline$0".to_owned(),
            obf_name: "e".to_owned(),
            orig_source_file: None,
            fields: Vec::new(),
            methods: vec![MethodMapping {
                synthesized: true,
                outline: true,
                orig_name: "a0".to_owned(),
                obf_name: "a".to_owned(),
                orig_descriptor: "(Ljava/lang/StringBuilder;Ljava/lang/String;)V".to_owned(),
                non_inlined_line_ranges: Vec::new(),
                pc_line_ranges: vec![(1, 4, 0)],
                mapped_lines: Vec::new(),
            }],
        }],
    };
    let txt = emit(&report, &dir);
    assert!(
        txt.contains("\"com.android.tools.r8.synthesized\""),
        "synthesised class `$r8x$Outline$0` is not tagged in mapping.txt:\n{txt}"
    );
    let _ = fs::remove_dir_all(&dir);
}

/// BUG-A4-05: the emitted ranges of a single method must be monotonic. R8 emits one sorted
/// sequence; `r8x` emits all pc2pc ranges first and then all inline-frame ranges, so the file
/// jumps backwards (here `31:47` is followed by `6:12`).
#[test]
fn mapping_ranges_are_monotonic_per_method() {
    let dir = scratch("range-order");
    let txt = emit(&report_with_synthetic_inline_frame(), &dir);
    let starts: Vec<u32> = ranged_lines(&txt)
        .iter()
        .filter_map(|l| range_start(l))
        .collect();
    assert!(
        starts.windows(2).all(|w| w[0] <= w[1]),
        "minified line ranges are not emitted in ascending order: {starts:?}\n{txt}"
    );
    let _ = fs::remove_dir_all(&dir);
}

/// BUG-A4-06: R8 writes `# pg_map_id: …` / `# pg_map_hash: SHA-256 …` and mapping version 2.2,
/// which is what lets Retrace/AGP detect that a stack trace and a mapping file belong together
/// (the `SourceFile` attribute is set to `r8-map-id-<id>`). r8x writes neither.
#[test]
fn mapping_records_current_map_id() {
    let dir = scratch("map-id");
    let txt = emit(&report_with_synthetic_inline_frame(), &dir);
    assert!(
        txt.lines().any(|l| l.starts_with("# pg_map_id: ")),
        "mapping.txt has no `# pg_map_id:` header:\n{}",
        txt.lines().take(6).collect::<Vec<_>>().join("\n")
    );
    let _ = fs::remove_dir_all(&dir);
}

fn write_zip(path: &Path, entries: &[(&str, &[u8])]) {
    let mut zw = ZipWriter::new(File::create(path).unwrap());
    let opts = SimpleFileOptions::default();
    for (name, bytes) in entries {
        zw.start_file(*name, opts).unwrap();
        use std::io::Write as _;
        zw.write_all(bytes).unwrap();
    }
    zw.finish().unwrap();
}

fn zip_entries(path: &Path) -> Vec<String> {
    let mut zf = ZipArchive::new(File::open(path).unwrap()).unwrap();
    (0..zf.len())
        .map(|i| zf.by_index(i).unwrap().name().to_owned())
        .collect()
}

/// Parity check (passes today): service interface *and* implementation names are renamed, comments
/// and blank lines are dropped, non-class resources are preserved. Verified on ART with
/// `ServiceLoader.load` (`work/audit/a4/repro/services1.py`).
#[test]
fn services_rename_interface_and_impls_and_keep_other_resources() {
    let dir = scratch("services");
    let res_in = dir.join("res.jar");
    write_zip(
        &res_in,
        &[
            ("META-INF/services/com.example.LiveSvc", b"# c\ncom.example.LiveImpl\ncom.example.DeadImpl\n"),
            ("assets/data.txt", b"payload\n"),
        ],
    );
    let mut surviving = FxHashSet::default();
    surviving.insert("com/example/LiveSvc".to_owned());
    surviving.insert("com/example/LiveImpl".to_owned());
    let mut renames = FxHashMap::default();
    renames.insert("com/example/LiveSvc".to_owned(), "a/b".to_owned());
    renames.insert("com/example/LiveImpl".to_owned(), "a/c".to_owned());
    let out = dir.join("base.jar");
    write_shrunk_resources_jar(Some(&res_in), &[], &surviving, &renames, &out).unwrap();

    let names = zip_entries(&out);
    assert!(names.contains(&"META-INF/services/a.b".to_owned()), "{names:?}");
    assert!(names.contains(&"assets/data.txt".to_owned()), "{names:?}");
    let mut zf = ZipArchive::new(File::open(&out).unwrap()).unwrap();
    let mut body = String::new();
    zf.by_name("META-INF/services/a.b").unwrap().read_to_string(&mut body).unwrap();
    assert_eq!(body.trim(), "a.c");
    let _ = fs::remove_dir_all(&dir);
}

/// Parity check (passes today): a service file whose implementations are all gone is dropped, and
/// `extract_service_providers` reports the pre-shrink providers used for keep-rule pinning.
#[test]
fn services_drop_files_without_surviving_impls() {
    let dir = scratch("services-dead");
    let res_in = dir.join("res.jar");
    write_zip(&res_in, &[("META-INF/services/com.example.DeadSvc", b"com.example.DeadOnly\n")]);
    let extracted = extract_service_providers(Some(&res_in), &[]).unwrap();
    assert_eq!(extracted.len(), 1);
    assert_eq!(extracted[0].0, "com/example/DeadSvc");
    let out = dir.join("base.jar");
    write_shrunk_resources_jar(Some(&res_in), &[], &FxHashSet::default(), &FxHashMap::default(), &out)
        .unwrap();
    assert!(zip_entries(&out).is_empty(), "{:?}", zip_entries(&out));
    let _ = fs::remove_dir_all(&dir);
}

/// BUG-A4-04: R8 *synthesises* `META-INF/*.kotlin_module` from the surviving `@Metadata` file
/// facades (`r8/…/naming/KotlinModuleSynthesizer.java`), i.e. modules (and package parts) that
/// have no surviving facade disappear. `r8x` copies every input `.kotlin_module` verbatim, so a
/// build that keeps 6 modules emits 88, with stale package/facade names.
///
/// On the WeKit request: R8 6 modules / `app.kotlin_module` 294 B, r8x 88 modules / 8142 B.
#[test]
fn kotlin_module_is_synthesized_from_survivors() {
    let dir = scratch("kotlin-module");
    let res_in = dir.join("res.jar");
    // A module whose only facade (`RemovedKt`) does not survive shrinking.
    write_zip(
        &res_in,
        &[
            ("META-INF/app.kotlin_module", b"\x0a\x03app\x12\x05\x0a\x01p\x12\x00"),
            ("assets/data.txt", b"payload\n"),
        ],
    );
    let out = dir.join("base.jar");
    write_shrunk_resources_jar(Some(&res_in), &[], &FxHashSet::default(), &FxHashMap::default(), &out)
        .unwrap();
    let names = zip_entries(&out);
    assert!(
        !names.contains(&"META-INF/app.kotlin_module".to_owned()),
        "stale .kotlin_module copied verbatim although no facade survives: {names:?}"
    );
    let _ = fs::remove_dir_all(&dir);
}
