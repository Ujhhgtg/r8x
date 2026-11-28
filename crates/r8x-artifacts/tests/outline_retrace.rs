use r8x_artifacts::format_proguard_mapping;
use r8x_dex::{PartitionLimits, emit_dex_files_with_pc2pc};
use r8x_ir::opt::outline::outline_repeated_sequences;
use r8x_ir::{
    BasicBlock, BlockId, DexInvokeKind, ExternalClassInfo, ExternalHierarchy, InlineFrame, IrClass,
    IrInsn, IrMethod, IrProgram, MappedLineRange, Stmt, Terminator, apply_pc2pc_mappings,
    obfuscate_program,
};
use r8x_proguard::RuleSet;
use r8x_symbols::KeepFlags;
use std::process::Command;

const HOST: &str = "demo/Host$r8x$Outline$0";
const OPS: [&str; 4] = ["first", "second", "third", "fourth"];

fn caller(index: u32) -> IrMethod {
    let name = match index {
        0 => "$r8x$looksGenerated".to_owned(),
        1 | 2 => "overload".to_owned(),
        _ => format!("call{index}"),
    };
    let descriptor = if index == 2 { "(I)V" } else { "()V" };
    let mut flags = KeepFlags::REACHABLE;
    if index == 0 {
        flags |= KeepFlags::ART_PROFILE | KeepFlags::ART_HOT;
    }
    if index == 1 || index == 2 {
        flags |= KeepFlags::PIN_NAME;
    }
    let blocks = (0..2).map(|block| {
        let lines = if block == 0 { [10, 11, 800, 13] } else { [10, 21, 22, 23] };
        BasicBlock {
            id: BlockId(block),
            insns: OPS.iter().zip(lines).map(|(operation, line)| Stmt {
                line: Some(line),
                insn: IrInsn::Invoke {
                    dst: None,
                    kind: DexInvokeKind::Static,
                    owner: "lib/Api".to_owned(),
                    name: operation.to_string(),
                    descriptor: "()V".to_owned(),
                    args: vec![],
                },
            }).collect(),
            terminator: if block == 0 {
                Terminator::Goto(BlockId(1))
            } else {
                Terminator::Return(None, Some(24))
            },
            catch_handlers: vec![],
        }
    }).collect();
    IrMethod {
        access_flags: 9,
        name: name.clone(),
        descriptor: descriptor.to_owned(),
        exceptions: vec![],
        signature: None,
        annotations: vec![],
        annotation_default: None,
        parameter_annotations: vec![],
        keep_flags: flags,
        mapped_lines: vec![MappedLineRange {
            mapped_start: 800,
            mapped_end: 800,
            frames: vec![InlineFrame {
                orig_class: "demo/Leaf".to_owned(),
                orig_method: "leaf".to_owned(),
                orig_descriptor: "()V".to_owned(),
                orig_line: 90,
                synthesized: false,
            }, InlineFrame {
                orig_class: HOST.to_owned(),
                orig_method: name,
                orig_descriptor: descriptor.to_owned(),
                orig_line: 12,
                synthesized: false,
            }],
            outline_callsite: None,
        }],
        blocks,
        value_types: vec![],
        ins_size: u16::from(index == 2),
    }
}

fn fixture(pc2pc: bool) -> (String, String) {
    let mut hierarchy = ExternalHierarchy::default();
    hierarchy.classes.insert("lib/Api".to_owned(), ExternalClassInfo {
        access_flags: 1,
        methods: OPS.iter().map(|name| ((name.to_string(), "()V".to_owned()), 9)).collect(),
        ..Default::default()
    });
    let mut program = IrProgram { classes: vec![IrClass {
        access_flags: 1,
        name: HOST.to_owned(),
        super_name: Some("java/lang/Object".to_owned()),
        interfaces: vec![],
        source_file: Some("Host.kt".to_owned()),
        signature: None,
        nest_host: None,
        nest_members: vec![],
        enclosing_method: None,
        inner_classes: vec![],
        annotations: vec![],
        keep_flags: KeepFlags::empty(),
        fields: vec![],
        methods: (0..12).map(caller).collect(),
    }] };
    outline_repeated_sequences(&mut program, &hierarchy);
    assert_eq!(program.classes.len(), 2);
    let helper = &program.classes[1];
    assert!(helper.keep_flags.contains(KeepFlags::ART_PROFILE));
    assert_eq!(helper.methods.len(), 1);
    assert!(helper.methods[0].keep_flags.contains(KeepFlags::ART_HOT));
    let ops: Vec<_> = helper.methods[0].blocks[0].insns.iter().map(|stmt| stmt.line).collect();
    assert_eq!(ops, [Some(1), Some(2), Some(3), Some(4)]);

    let (mut report, _) = obfuscate_program(&mut program, &RuleSet::default(), &hierarchy);
    let (dex, pc_maps) = emit_dex_files_with_pc2pc(&program, PartitionLimits::default(), pc2pc).unwrap();
    assert_eq!(dex.len(), 1);
    assert!(!pc_maps.iter().any(|(class, _, _)| *class == 1));
    if pc2pc {
        assert!(pc_maps.iter().any(|(_, method, _)| *method == 0));
    }
    apply_pc2pc_mappings(&mut report, &pc_maps);
    let helper = &report.classes[1];
    let caller = &report.classes[0];
    assert!(helper.synthesized && helper.methods[0].outline && helper.methods[0].synthesized);
    assert!(!caller.synthesized && !caller.methods[0].synthesized);
    if pc2pc {
        let m1_starts: std::collections::HashSet<_> = caller.methods[1].mapped_lines.iter().filter(|r| r.outline_callsite.is_some()).map(|r| r.mapped_start).collect();
        let m2_starts: std::collections::HashSet<_> = caller.methods[2].mapped_lines.iter().filter(|r| r.outline_callsite.is_some()).map(|r| r.mapped_start).collect();
        assert!(m1_starts.is_disjoint(&m2_starts), "overloaded outline callers must use disjoint lines: {m1_starts:?} vs {m2_starts:?}");
    }
    let target = format!("L{};{}()V", helper.obf_name, helper.methods[0].obf_name);
    let mut trace = String::new();
    for method in &caller.methods[..3] {
        let calls: Vec<_> = method.mapped_lines.iter().filter(|range| range.outline_callsite.is_some()).collect();
        assert_eq!(calls.len(), 2);
        for (index, call) in calls.iter().enumerate() {
            let site = call.outline_callsite.as_ref().unwrap();
            assert_eq!(site.outline, target);
            assert_eq!(site.positions.len(), OPS.len());
            assert_eq!(call.frames[0].orig_line, 10);
            let third = method.mapped_lines.iter().find(|range| range.mapped_start == site.positions[2]).unwrap();
            assert_eq!(third.frames[0].orig_line, if index == 0 { 90 } else { 22 });
            trace.push_str(&format!(
                "java.lang.IllegalStateException: site {index}\n\tat {}.{}(SourceFile:3)\n\tat {}.{}(SourceFile:{})\n",
                helper.obf_name.replace('/', "."), helper.methods[0].obf_name,
                caller.obf_name.replace('/', "."), method.obf_name, call.mapped_start
            ));
        }
    }
    let (mapping, _) = format_proguard_mapping(&report, Some(29));
    assert!(mapping.contains(&format!("\"outline\":\"{target}\"")));
    assert_eq!(mapping.matches("\"com.android.tools.r8.synthesized\"").count(), 2);
    (mapping, trace)
}

#[test]
fn maps_each_helper_operation_to_each_callers_frames() {
    fixture(false);
    fixture(true);
}

#[test]
#[ignore = "set R8X_RETRACE_JAR to an official R8 8.x or 9.x JAR"]
fn google_retrace_recovers_actual_outline_callsites() {
    let jar = std::env::var_os("R8X_RETRACE_JAR").expect("R8X_RETRACE_JAR");
    let dir = std::env::temp_dir().join(format!("r8x-outline-retrace-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for pc2pc in [false, true] {
        let (mapping, trace) = fixture(pc2pc);
        std::fs::write(dir.join("mapping.txt"), mapping).unwrap();
        std::fs::write(dir.join("trace.txt"), trace).unwrap();
        let output = Command::new("java").args(["-ea", "-cp"]).arg(&jar)
            .args(["com.android.tools.r8.retrace.Retrace", "mapping.txt", "trace.txt"])
            .current_dir(&dir).output().unwrap();
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let retraced = String::from_utf8(output.stdout).unwrap();
        assert_eq!(retraced.matches("at demo.Leaf.leaf(Leaf.java:90)").count(), 3, "{retraced}");
        for (method, count) in [("$r8x$looksGenerated", 1), ("overload", 2)] {
            for line in [12, 22] {
                let expected = format!("at demo.Host$r8x$Outline$0.{method}(Host.kt:{line})");
                assert_eq!(retraced.matches(&expected).count(), count, "{retraced}");
            }
        }
        assert_eq!(retraced.matches("\tat ").count(), 9, "{retraced}");
    }
    std::fs::remove_dir_all(dir).unwrap();
}
