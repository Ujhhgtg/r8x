//! Java 8-21 desugaring: `LambdaMetafactory`, `StringConcatFactory`,
//! `SwitchBootstraps`, `ObjectMethods` / `java.lang.Record`, and nestmate access widening/bridges.

use crate::ir::{
    BasicBlock, BlockId, CmpCond, DexInvokeKind, ExternalHierarchy, IrClass, IrField, IrInsn,
    IrMethod, IrProgram, IrType, RegKind, Stmt, Terminator, ValueId,
    class_internal_to_descriptor, parse_method_descriptor,
};
use anyhow::{Result, bail};
use r8x_classfile::{BootstrapMethod, ConstValue, MethodHandleKind, MethodHandleRef};
use r8x_symbols::KeepFlags;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

const ACC_PUBLIC: u16 = 0x0001;
const ACC_PRIVATE: u16 = 0x0002;
const ACC_STATIC: u16 = 0x0008;
const ACC_FINAL: u16 = 0x0010;
const ACC_BRIDGE: u16 = 0x0040;
const ACC_INTERFACE: u16 = 0x0200;
const ACC_ABSTRACT: u16 = 0x0400;
const ACC_SYNTHETIC: u16 = 0x1000;

/// Lower `InvokeDynamic` sites, rewrite `java/lang/Record` for minSdk < 34, and normalize nestmates.
pub fn desugar_program(program: &mut IrProgram) -> Result<()> {
    desugar_program_with_min_sdk(program, &ExternalHierarchy::default(), 29)
}

/// Lower `InvokeDynamic` sites, rewrite `java/lang/Record`, normalize nestmates, and desugar
/// default/static/private interface methods when `min_sdk < 24`.
pub fn desugar_program_with_min_sdk(
    program: &mut IrProgram,
    ext: &ExternalHierarchy,
    min_sdk: u32,
) -> Result<()> {
    let desugar_record = min_sdk < 34;
    let record_tag_internal = "r8x/RecordTag";
    let record_tag_desc = "Lr8x/RecordTag;";
    let mut needs_record_tag = false;
    if desugar_record {
        for cls in &program.classes {
            if cls.fields.iter().any(|f| f.descriptor.contains("Ljava/lang/Record;"))
                || cls.methods.iter().any(|m| {
                    m.descriptor.contains("Ljava/lang/Record;")
                        || m.blocks.iter().any(|b| {
                            b.insns.iter().any(|s| match &s.insn {
                                IrInsn::ConstClass { descriptor, .. }
                                | IrInsn::NewArray { array_desc: descriptor, .. }
                                | IrInsn::CheckCast { type_desc: descriptor, .. }
                                | IrInsn::InstanceOf { type_desc: descriptor, .. } => {
                                    descriptor.contains("Ljava/lang/Record;")
                                }
                                IrInsn::Invoke { owner, name, descriptor, .. } => {
                                    (owner == "java/lang/Record" && name != "<init>")
                                        || descriptor.contains("Ljava/lang/Record;")
                                }
                                _ => false,
                            })
                        })
                })
            {
                needs_record_tag = true;
                break;
            }
        }
    }
    let record_super_target = if needs_record_tag {
        record_tag_internal
    } else {
        "java/lang/Object"
    };

    let per_class: Vec<Result<(Vec<IrClass>, FxHashSet<(String, String, String)>)>> = program
        .classes
        .par_iter_mut()
        .map(|cls| {
            if desugar_record {
                if cls.super_name.as_deref() == Some("java/lang/Record") {
                    cls.super_name = Some(record_super_target.to_owned());
                }
                if needs_record_tag {
                    for f in &mut cls.fields {
                        if f.descriptor.contains("Ljava/lang/Record;") {
                            f.descriptor =
                                f.descriptor.replace("Ljava/lang/Record;", record_tag_desc);
                        }
                    }
                }
            }
            let mut lambda_seq = 0usize;
            let mut helper_seq = 0usize;
            let mut switch_helpers: FxHashMap<(bool, String, Vec<BootstrapArgKey>), String> =
                FxHashMap::default();
            let mut record_helpers: FxHashMap<(String, Vec<RecordGetterKey>), String> =
                FxHashMap::default();
            let mut extra_methods: Vec<IrMethod> = Vec::new();
            let mut local_synths: Vec<IrClass> = Vec::new();
            let mut local_widen: FxHashSet<(String, String, String)> = FxHashSet::default();
            let owner_name = cls.name.clone();

            for method in &mut cls.methods {
                if desugar_record && needs_record_tag {
                    if method.descriptor.contains("Ljava/lang/Record;") {
                        method.descriptor =
                            method.descriptor.replace("Ljava/lang/Record;", record_tag_desc);
                    }
                    for ty in &mut method.value_types {
                        if let IrType::Ref(d) = ty
                            && d.contains("Ljava/lang/Record;")
                        {
                            *d = d.replace("Ljava/lang/Record;", record_tag_desc);
                        }
                    }
                }
                let mut has_indy = false;
                for block in &mut method.blocks {
                    for stmt in &mut block.insns {
                        if desugar_record {
                            match &mut stmt.insn {
                                IrInsn::Invoke {
                                    kind,
                                    owner,
                                    name,
                                    descriptor,
                                    ..
                                } => {
                                    if owner == "java/lang/Record"
                                        && name == "<init>"
                                        && descriptor == "()V"
                                    {
                                        *owner = record_super_target.to_owned();
                                        *kind = DexInvokeKind::Direct;
                                    } else if needs_record_tag {
                                        if owner == "java/lang/Record" {
                                            *owner = record_tag_internal.to_owned();
                                        }
                                        if descriptor.contains("Ljava/lang/Record;") {
                                            *descriptor = descriptor
                                                .replace("Ljava/lang/Record;", record_tag_desc);
                                        }
                                    }
                                }
                                IrInsn::ConstClass { descriptor, .. }
                                | IrInsn::NewArray {
                                    array_desc: descriptor,
                                    ..
                                }
                                | IrInsn::CheckCast {
                                    type_desc: descriptor,
                                    ..
                                }
                                | IrInsn::InstanceOf {
                                    type_desc: descriptor,
                                    ..
                                } if needs_record_tag
                                    && descriptor.contains("Ljava/lang/Record;") =>
                                {
                                    *descriptor =
                                        descriptor.replace("Ljava/lang/Record;", record_tag_desc);
                                }
                                IrInsn::GetStatic { descriptor, .. }
                                | IrInsn::PutStatic { descriptor, .. }
                                | IrInsn::GetField { descriptor, .. }
                                | IrInsn::PutField { descriptor, .. }
                                    if needs_record_tag
                                        && descriptor.contains("Ljava/lang/Record;") =>
                                {
                                    *descriptor =
                                        descriptor.replace("Ljava/lang/Record;", record_tag_desc);
                                }
                                IrInsn::InvokeDynamic { .. } => {
                                    has_indy = true;
                                }
                                _ => {}
                            }
                        } else if matches!(stmt.insn, IrInsn::InvokeDynamic { .. }) {
                            has_indy = true;
                        }
                    }
                }
                if !has_indy {
                    continue;
                }

                let mut value_types = std::mem::take(&mut method.value_types);
                for block in &mut method.blocks {
                    if !block
                        .insns
                        .iter()
                        .any(|s| matches!(s.insn, IrInsn::InvokeDynamic { .. }))
                    {
                        continue;
                    }
                    let old_insns = std::mem::take(&mut block.insns);
                    let mut new_insns = Vec::with_capacity(old_insns.len());
                    for stmt in old_insns {
                        match stmt.insn {
                            IrInsn::InvokeDynamic {
                                dst,
                                bsm,
                                name,
                                descriptor,
                                args,
                            } => {
                                let bsm_owner = bsm.handle.owner.as_str();
                                let bsm_name = bsm.handle.name.as_str();
                                if bsm_owner == "java/lang/invoke/StringConcatFactory" {
                                    lower_string_concat(
                                        bsm_name,
                                        &bsm,
                                        &descriptor,
                                        &args,
                                        dst,
                                        stmt.line,
                                        &mut value_types,
                                        &mut new_insns,
                                    )?;
                                } else if bsm_owner == "java/lang/invoke/LambdaMetafactory" {
                                    let mut syn = lower_lambda_metafactory(
                                        &owner_name,
                                        lambda_seq,
                                        &bsm,
                                        &name,
                                        &descriptor,
                                        &args,
                                        dst,
                                        stmt.line,
                                        &mut value_types,
                                        &mut new_insns,
                                        &mut local_widen,
                                    )?;
                                    let flags = method.keep_flags & KeepFlags::ART_METHOD_FLAGS;
                                    if !flags.is_empty() {
                                        syn.keep_flags |= KeepFlags::ART_PROFILE;
                                        for initializer in &mut syn.methods {
                                            if matches!(initializer.name.as_str(), "<init>" | "<clinit>") {
                                                initializer.keep_flags |= flags;
                                            }
                                        }
                                    }
                                    lambda_seq += 1;
                                    local_synths.push(syn);
                                } else if bsm_owner == "java/lang/runtime/SwitchBootstraps" {
                                    lower_switch_bootstrap(
                                        &owner_name,
                                        bsm_name,
                                        &bsm,
                                        &descriptor,
                                        &args,
                                        dst,
                                        stmt.line,
                                        &mut helper_seq,
                                        &mut switch_helpers,
                                        &mut extra_methods,
                                        &mut new_insns,
                                    )?;
                                } else if bsm_owner == "java/lang/runtime/ObjectMethods"
                                    && bsm_name == "bootstrap"
                                {
                                    lower_object_methods_bootstrap(
                                        &owner_name,
                                        &name,
                                        &bsm,
                                        &descriptor,
                                        &args,
                                        dst,
                                        stmt.line,
                                        &mut helper_seq,
                                        &mut record_helpers,
                                        &mut extra_methods,
                                        &mut new_insns,
                                    )?;
                                } else {
                                    bail!(
                                        "unsupported invokedynamic bootstrap {}.{} in {}.{}{}",
                                        bsm_owner,
                                        bsm_name,
                                        owner_name,
                                        method.name,
                                        method.descriptor
                                    );
                                }
                                if method.keep_flags.contains(KeepFlags::ART_PROFILE)
                                    && matches!(bsm_owner, "java/lang/runtime/SwitchBootstraps" | "java/lang/runtime/ObjectMethods")
                                    && let Some(Stmt { insn: IrInsn::Invoke { name, descriptor, .. }, .. }) = new_insns.last()
                                    && let Some(helper) = extra_methods.iter_mut().find(|helper|
                                        helper.name == *name && helper.descriptor == *descriptor)
                                {
                                    helper.keep_flags |= method.keep_flags & KeepFlags::ART_METHOD_FLAGS;
                                }
                            }
                            other => new_insns.push(Stmt {
                                line: stmt.line,
                                insn: other,
                            }),
                        }
                    }
                    block.insns = new_insns;
                }
                method.value_types = value_types;
            }
            cls.methods.extend(extra_methods);
            Ok((local_synths, local_widen))
        })
        .collect();

    let mut synthetic_classes: Vec<IrClass> = Vec::new();
    let mut methods_to_widen: FxHashSet<(String, String, String)> = FxHashSet::default();
    for res in per_class {
        let (synths, widen) = res?;
        synthetic_classes.extend(synths);
        methods_to_widen.extend(widen);
    }

    program.classes.extend(synthetic_classes);
    if desugar_record
        && needs_record_tag
        && !program.classes.iter().any(|c| c.name == record_tag_internal)
    {
        let mut vt = vec![IrType::Ref(record_tag_desc.to_owned())];
        let this_v = ValueId(0);
        let init_m = IrMethod {
            access_flags: ACC_PUBLIC | ACC_SYNTHETIC,
            name: "<init>".to_owned(),
            descriptor: "()V".to_owned(),
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            mapped_lines: Vec::new(),
            blocks: vec![BasicBlock {
                id: BlockId(0),
                insns: vec![
                    Stmt {
                        line: None,
                        insn: IrInsn::Param {
                            dst: this_v,
                            slot_offset: 0,
                            ty: IrType::Ref(record_tag_desc.to_owned()),
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: None,
                            kind: DexInvokeKind::Direct,
                            owner: "java/lang/Object".to_owned(),
                            name: "<init>".to_owned(),
                            descriptor: "()V".to_owned(),
                            args: vec![this_v],
                        },
                    },
                ],
                terminator: Terminator::Return(None, None),
                catch_handlers: Vec::new(),
            }],
            value_types: std::mem::take(&mut vt),
            ins_size: 1,
        };
        program.classes.push(IrClass {
            access_flags: ACC_PUBLIC | ACC_ABSTRACT | ACC_SYNTHETIC,
            name: record_tag_internal.to_owned(),
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: Vec::new(),
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE | KeepFlags::SYNTHESIZED,
            fields: Vec::new(),
            methods: vec![init_m],
        });
    }
    widen_cross_class_private_accesses(program, &methods_to_widen);
    if min_sdk < 24 {
        desugar_interface_methods(program, ext)?;
    }
    for cls in &mut program.classes {
        cls.nest_host = None;
        cls.nest_members.clear();
    }
    Ok(())
}

#[derive(Clone, Hash, PartialEq, Eq)]
enum BootstrapArgKey {
    Class(String),
    String(String),
    Int(i32),
    EnumDesc(String, String),
}

#[derive(Clone, Hash, PartialEq, Eq)]
struct RecordGetterKey {
    kind: u8,
    owner: String,
    name: String,
    descriptor: String,
}

#[allow(clippy::too_many_arguments)]
fn lower_switch_bootstrap(
    owner_name: &str,
    bsm_name: &str,
    bsm: &BootstrapMethod,
    indy_desc: &str,
    args: &[ValueId],
    dst: Option<ValueId>,
    line: Option<u32>,
    helper_seq: &mut usize,
    cache: &mut FxHashMap<(bool, String, Vec<BootstrapArgKey>), String>,
    extra_methods: &mut Vec<IrMethod>,
    call_insns: &mut Vec<Stmt>,
) -> Result<()> {
    let is_enum_switch = match bsm_name {
        "typeSwitch" => false,
        "enumSwitch" => true,
        other => bail!("unsupported SwitchBootstraps method {other}"),
    };
    if args.len() != 2 {
        bail!("SwitchBootstraps.{bsm_name} expected 2 arguments, got {}", args.len());
    }

    let (_, _) = parse_method_descriptor(indy_desc)
        .ok_or_else(|| anyhow::anyhow!("invalid SwitchBootstraps descriptor {indy_desc}"))?;

    let mut key_args = Vec::with_capacity(bsm.args.len());
    for a in &bsm.args {
        match a {
            ConstValue::Class(c) => key_args.push(BootstrapArgKey::Class(c.clone())),
            ConstValue::String(s) => key_args.push(BootstrapArgKey::String(s.clone())),
            ConstValue::Int(i) => key_args.push(BootstrapArgKey::Int(*i)),
            ConstValue::EnumDesc {
                enum_class,
                const_name,
            } => key_args.push(BootstrapArgKey::EnumDesc(
                enum_class.clone(),
                const_name.clone(),
            )),
            other => bail!("unsupported SwitchBootstraps BSM argument {other:?}"),
        }
    }

    let helper_desc = "(Ljava/lang/Object;I)I".to_owned();
    let cache_key = (is_enum_switch, helper_desc.clone(), key_args);
    let helper_name = if let Some(existing) = cache.get(&cache_key) {
        existing.clone()
    } else {
        let name = format!("$r8x$typeSwitch${}", *helper_seq);
        *helper_seq += 1;
        let helper = build_switch_helper(&name, is_enum_switch, &bsm.args)?;
        extra_methods.push(helper);
        cache.insert(cache_key, name.clone());
        name
    };

    call_insns.push(Stmt {
        line,
        insn: IrInsn::Invoke {
            dst,
            kind: DexInvokeKind::Static,
            owner: owner_name.to_owned(),
            name: helper_name,
            descriptor: helper_desc,
            args: args.to_vec(),
        },
    });
    Ok(())
}

fn build_switch_helper(
    helper_name: &str,
    is_enum_switch: bool,
    labels: &[ConstValue],
) -> Result<IrMethod> {
    let mut value_types = Vec::new();
    let target = alloc_val(IrType::Ref("Ljava/lang/Object;".to_owned()), &mut value_types);
    let restart = alloc_val(IrType::Int, &mut value_types);

    // Block layout plan:
    // bb 0: param setup + null check -> if-eqz target => bb 1 (ret -1), else bb 2 (restart dispatch)
    // bb 1: return -1
    // bb 2: Terminator::Switch(restart) -> case i => case_start_bb[i], default => ret_len_bb
    // Followed by case check blocks and `ret_len_bb` at the end.
    let mut blocks: Vec<Option<BasicBlock>> = vec![None; 3];

    let ret_neg1 = alloc_val(IrType::Int, &mut value_types);
    blocks[1] = Some(BasicBlock {
        id: BlockId(1),
        insns: vec![Stmt {
            line: None,
            insn: IrInsn::ConstInt {
                dst: ret_neg1,
                value: -1,
            },
        }],
        terminator: Terminator::Return(Some(ret_neg1), None),
        catch_handlers: Vec::new(),
    });

    blocks[0] = Some(BasicBlock {
        id: BlockId(0),
        insns: vec![
            Stmt {
                line: None,
                insn: IrInsn::Param {
                    dst: target,
                    slot_offset: 0,
                    ty: IrType::Ref("Ljava/lang/Object;".to_owned()),
                },
            },
            Stmt {
                line: None,
                insn: IrInsn::Param {
                    dst: restart,
                    slot_offset: 1,
                    ty: IrType::Int,
                },
            },
        ],
        terminator: Terminator::IfZero {
            cond: CmpCond::Eq,
            value: target,
            is_ref: true,
            true_bb: BlockId(1),
            false_bb: BlockId(2),
            line: None,
        },
        catch_handlers: Vec::new(),
    });

    let ret_len_bb_id = BlockId(3);
    let len_val = alloc_val(IrType::Int, &mut value_types);
    blocks.push(Some(BasicBlock {
        id: ret_len_bb_id,
        insns: vec![Stmt {
            line: None,
            insn: IrInsn::ConstInt {
                dst: len_val,
                value: labels.len() as i32,
            },
        }],
        terminator: Terminator::Return(Some(len_val), None),
        catch_handlers: Vec::new(),
    }));

    // Build case chains from last to first so each case knows its `next_case_bb`.
    let mut next_bb = ret_len_bb_id;
    let mut case_entry_bbs = vec![ret_len_bb_id; labels.len()];

    for (idx, label) in labels.iter().enumerate().rev() {
        let entry_bb = emit_switch_label_check(
            idx as i32,
            label,
            is_enum_switch,
            target,
            next_bb,
            &mut value_types,
            &mut blocks,
        )?;
        case_entry_bbs[idx] = entry_bb;
        next_bb = entry_bb;
    }

    let switch_cases: Vec<(i32, BlockId)> = case_entry_bbs
        .into_iter()
        .enumerate()
        .map(|(i, bb)| (i as i32, bb))
        .collect();
    blocks[2] = Some(BasicBlock {
        id: BlockId(2),
        insns: Vec::new(),
        terminator: Terminator::Switch {
            value: restart,
            cases: switch_cases,
            default_bb: ret_len_bb_id,
            line: None,
        },
        catch_handlers: Vec::new(),
    });

    Ok(IrMethod {
        access_flags: ACC_PRIVATE | ACC_STATIC | ACC_SYNTHETIC,
        name: helper_name.to_owned(),
        descriptor: "(Ljava/lang/Object;I)I".to_owned(),
        exceptions: Vec::new(),
        signature: None,
        annotations: Vec::new(),
        annotation_default: None,
        parameter_annotations: Vec::new(),
        keep_flags: KeepFlags::REACHABLE | KeepFlags::SYNTHESIZED,
        mapped_lines: Vec::new(),
        blocks: blocks.into_iter().map(Option::unwrap).collect(),
        value_types,
        ins_size: 2,
    })
}

fn push_block(blocks: &mut Vec<Option<BasicBlock>>, insns: Vec<Stmt>, term: Terminator) -> BlockId {
    let id = BlockId(blocks.len() as u32);
    blocks.push(Some(BasicBlock {
        id,
        insns,
        terminator: term,
        catch_handlers: Vec::new(),
    }));
    id
}

fn emit_switch_label_check(
    case_idx: i32,
    label: &ConstValue,
    is_enum_switch: bool,
    target: ValueId,
    next_bb: BlockId,
    value_types: &mut Vec<IrType>,
    blocks: &mut Vec<Option<BasicBlock>>,
) -> Result<BlockId> {
    let ret_val = alloc_val(IrType::Int, value_types);
    let hit_bb = push_block(
        blocks,
        vec![Stmt {
            line: None,
            insn: IrInsn::ConstInt {
                dst: ret_val,
                value: case_idx,
            },
        }],
        Terminator::Return(Some(ret_val), None),
    );

    match label {
        ConstValue::EnumDesc {
            enum_class,
            const_name,
        } => {
            // Verify `target instanceof <enum_class>` and `((Enum) target).name().equals(const_name)`.
            let is_enum = alloc_val(IrType::Int, value_types);
            let enum_desc = class_internal_to_descriptor(enum_class);
            let enum_target = alloc_val(IrType::Ref("Ljava/lang/Enum;".to_owned()), value_types);
            let enum_name = alloc_val(IrType::Ref("Ljava/lang/String;".to_owned()), value_types);
            let expected = alloc_val(IrType::Ref("Ljava/lang/String;".to_owned()), value_types);
            let eq = alloc_val(IrType::Int, value_types);
            let cmp_bb = push_block(
                blocks,
                vec![
                    Stmt {
                        line: None,
                        insn: IrInsn::CheckCast {
                            dst: enum_target,
                            value: target,
                            type_desc: "Ljava/lang/Enum;".to_owned(),
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: Some(enum_name),
                            kind: DexInvokeKind::Virtual,
                            owner: "java/lang/Enum".to_owned(),
                            name: "name".to_owned(),
                            descriptor: "()Ljava/lang/String;".to_owned(),
                            args: vec![enum_target],
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::ConstString {
                            dst: expected,
                            value: const_name.clone(),
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: Some(eq),
                            kind: DexInvokeKind::Virtual,
                            owner: "java/lang/String".to_owned(),
                            name: "equals".to_owned(),
                            descriptor: "(Ljava/lang/Object;)Z".to_owned(),
                            args: vec![enum_name, expected],
                        },
                    },
                ],
                Terminator::IfZero {
                    cond: CmpCond::Ne,
                    value: eq,
                    is_ref: false,
                    true_bb: hit_bb,
                    false_bb: next_bb,
                    line: None,
                },
            );
            Ok(push_block(
                blocks,
                vec![Stmt {
                    line: None,
                    insn: IrInsn::InstanceOf {
                        dst: is_enum,
                        value: target,
                        type_desc: enum_desc,
                    },
                }],
                Terminator::IfZero {
                    cond: CmpCond::Ne,
                    value: is_enum,
                    is_ref: false,
                    true_bb: cmp_bb,
                    false_bb: next_bb,
                    line: None,
                },
            ))
        }
        ConstValue::Class(cls_internal) => {
            let cond = alloc_val(IrType::Int, value_types);
            let desc = class_internal_to_descriptor(cls_internal);
            Ok(push_block(
                blocks,
                vec![Stmt {
                    line: None,
                    insn: IrInsn::InstanceOf {
                        dst: cond,
                        value: target,
                        type_desc: desc,
                    },
                }],
                Terminator::IfZero {
                    cond: CmpCond::Ne,
                    value: cond,
                    is_ref: false,
                    true_bb: hit_bb,
                    false_bb: next_bb,
                    line: None,
                },
            ))
        }
        ConstValue::String(s) => {
            if is_enum_switch {
                // Verify target is an Enum, get `((Enum) target).name()`, and compare with `s`.
                let is_enum = alloc_val(IrType::Int, value_types);
                let enum_target =
                    alloc_val(IrType::Ref("Ljava/lang/Enum;".to_owned()), value_types);
                let enum_name =
                    alloc_val(IrType::Ref("Ljava/lang/String;".to_owned()), value_types);
                let expected =
                    alloc_val(IrType::Ref("Ljava/lang/String;".to_owned()), value_types);
                let eq = alloc_val(IrType::Int, value_types);
                let cmp_bb = push_block(
                    blocks,
                    vec![
                        Stmt {
                            line: None,
                            insn: IrInsn::CheckCast {
                                dst: enum_target,
                                value: target,
                                type_desc: "Ljava/lang/Enum;".to_owned(),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: Some(enum_name),
                                kind: DexInvokeKind::Virtual,
                                owner: "java/lang/Enum".to_owned(),
                                name: "name".to_owned(),
                                descriptor: "()Ljava/lang/String;".to_owned(),
                                args: vec![enum_target],
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::ConstString {
                                dst: expected,
                                value: s.clone(),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: Some(eq),
                                kind: DexInvokeKind::Virtual,
                                owner: "java/lang/String".to_owned(),
                                name: "equals".to_owned(),
                                descriptor: "(Ljava/lang/Object;)Z".to_owned(),
                                args: vec![expected, enum_name],
                            },
                        },
                    ],
                    Terminator::IfZero {
                        cond: CmpCond::Ne,
                        value: eq,
                        is_ref: false,
                        true_bb: hit_bb,
                        false_bb: next_bb,
                        line: None,
                    },
                );
                Ok(push_block(
                    blocks,
                    vec![Stmt {
                        line: None,
                        insn: IrInsn::InstanceOf {
                            dst: is_enum,
                            value: target,
                            type_desc: "Ljava/lang/Enum;".to_owned(),
                        },
                    }],
                    Terminator::IfZero {
                        cond: CmpCond::Ne,
                        value: is_enum,
                        is_ref: false,
                        true_bb: cmp_bb,
                        false_bb: next_bb,
                        line: None,
                    },
                ))
            } else {
                let expected =
                    alloc_val(IrType::Ref("Ljava/lang/String;".to_owned()), value_types);
                let eq = alloc_val(IrType::Int, value_types);
                Ok(push_block(
                    blocks,
                    vec![
                        Stmt {
                            line: None,
                            insn: IrInsn::ConstString {
                                dst: expected,
                                value: s.clone(),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: Some(eq),
                                kind: DexInvokeKind::Virtual,
                                owner: "java/lang/String".to_owned(),
                                name: "equals".to_owned(),
                                descriptor: "(Ljava/lang/Object;)Z".to_owned(),
                                args: vec![expected, target],
                            },
                        },
                    ],
                    Terminator::IfZero {
                        cond: CmpCond::Ne,
                        value: eq,
                        is_ref: false,
                        true_bb: hit_bb,
                        false_bb: next_bb,
                        line: None,
                    },
                ))
            }
        }
        ConstValue::Int(v) => {
            // JDK 21 typeSwitch integer pattern matches Byte, Short, Integer via intValue, or Character via charValue.
            let num_target = alloc_val(IrType::Ref("Ljava/lang/Number;".to_owned()), value_types);
            let num_int = alloc_val(IrType::Int, value_types);
            let exp_num = alloc_val(IrType::Int, value_types);
            let check_num_bb = push_block(
                blocks,
                vec![
                    Stmt {
                        line: None,
                        insn: IrInsn::CheckCast {
                            dst: num_target,
                            value: target,
                            type_desc: "Ljava/lang/Number;".to_owned(),
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: Some(num_int),
                            kind: DexInvokeKind::Virtual,
                            owner: "java/lang/Number".to_owned(),
                            name: "intValue".to_owned(),
                            descriptor: "()I".to_owned(),
                            args: vec![num_target],
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::ConstInt {
                            dst: exp_num,
                            value: *v,
                        },
                    },
                ],
                Terminator::IfCmp {
                    cond: CmpCond::Eq,
                    lhs: num_int,
                    rhs: exp_num,
                    is_ref: false,
                    true_bb: hit_bb,
                    false_bb: next_bb,
                    line: None,
                },
            );

            let ch_target = alloc_val(IrType::Ref("Ljava/lang/Character;".to_owned()), value_types);
            let ch_int = alloc_val(IrType::Int, value_types);
            let exp_ch = alloc_val(IrType::Int, value_types);
            let check_char_val_bb = if *v >= 0 && *v <= u16::MAX as i32 {
                push_block(
                    blocks,
                    vec![
                        Stmt {
                            line: None,
                            insn: IrInsn::CheckCast {
                                dst: ch_target,
                                value: target,
                                type_desc: "Ljava/lang/Character;".to_owned(),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: Some(ch_int),
                                kind: DexInvokeKind::Virtual,
                                owner: "java/lang/Character".to_owned(),
                                name: "charValue".to_owned(),
                                descriptor: "()C".to_owned(),
                                args: vec![ch_target],
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::ConstInt {
                                dst: exp_ch,
                                value: *v,
                            },
                        },
                    ],
                    Terminator::IfCmp {
                        cond: CmpCond::Eq,
                        lhs: ch_int,
                        rhs: exp_ch,
                        is_ref: false,
                        true_bb: hit_bb,
                        false_bb: next_bb,
                        line: None,
                    },
                )
            } else {
                next_bb
            };

            let is_char_check = if check_char_val_bb != next_bb {
                let is_c = alloc_val(IrType::Int, value_types);
                push_block(
                    blocks,
                    vec![Stmt {
                        line: None,
                        insn: IrInsn::InstanceOf {
                            dst: is_c,
                            value: target,
                            type_desc: "Ljava/lang/Character;".to_owned(),
                        },
                    }],
                    Terminator::IfZero {
                        cond: CmpCond::Ne,
                        value: is_c,
                        is_ref: false,
                        true_bb: check_char_val_bb,
                        false_bb: next_bb,
                        line: None,
                    },
                )
            } else {
                next_bb
            };

            let is_short = alloc_val(IrType::Int, value_types);
            let short_bb = push_block(
                blocks,
                vec![Stmt {
                    line: None,
                    insn: IrInsn::InstanceOf {
                        dst: is_short,
                        value: target,
                        type_desc: "Ljava/lang/Short;".to_owned(),
                    },
                }],
                Terminator::IfZero {
                    cond: CmpCond::Ne,
                    value: is_short,
                    is_ref: false,
                    true_bb: check_num_bb,
                    false_bb: is_char_check,
                    line: None,
                },
            );

            let is_byte = alloc_val(IrType::Int, value_types);
            let byte_bb = push_block(
                blocks,
                vec![Stmt {
                    line: None,
                    insn: IrInsn::InstanceOf {
                        dst: is_byte,
                        value: target,
                        type_desc: "Ljava/lang/Byte;".to_owned(),
                    },
                }],
                Terminator::IfZero {
                    cond: CmpCond::Ne,
                    value: is_byte,
                    is_ref: false,
                    true_bb: check_num_bb,
                    false_bb: short_bb,
                    line: None,
                },
            );

            let is_int = alloc_val(IrType::Int, value_types);
            Ok(push_block(
                blocks,
                vec![Stmt {
                    line: None,
                    insn: IrInsn::InstanceOf {
                        dst: is_int,
                        value: target,
                        type_desc: "Ljava/lang/Integer;".to_owned(),
                    },
                }],
                Terminator::IfZero {
                    cond: CmpCond::Ne,
                    value: is_int,
                    is_ref: false,
                    true_bb: check_num_bb,
                    false_bb: byte_bb,
                    line: None,
                },
            ))
        }
        other => bail!("unsupported SwitchBootstraps label {other:?}"),
    }
}

#[allow(clippy::too_many_arguments)]
fn lower_object_methods_bootstrap(
    owner_name: &str,
    method_name: &str,
    bsm: &BootstrapMethod,
    indy_desc: &str,
    args: &[ValueId],
    dst: Option<ValueId>,
    line: Option<u32>,
    helper_seq: &mut usize,
    cache: &mut FxHashMap<(String, Vec<RecordGetterKey>), String>,
    extra_methods: &mut Vec<IrMethod>,
    call_insns: &mut Vec<Stmt>,
) -> Result<()> {
    let record_internal = match bsm.args.first() {
        Some(ConstValue::Class(c)) => c.clone(),
        other => bail!("ObjectMethods.bootstrap missing recordClass: {other:?}"),
    };
    let names_raw = match bsm.args.get(1) {
        Some(ConstValue::String(s)) => s.as_str(),
        other => bail!("ObjectMethods.bootstrap missing fieldNames: {other:?}"),
    };
    let mut getters = Vec::with_capacity(bsm.args.len().saturating_sub(2));
    for arg in bsm.args.iter().skip(2) {
        match arg {
            ConstValue::MethodHandle(mh) => getters.push(mh.clone()),
            other => bail!("ObjectMethods.bootstrap non-MethodHandle getter: {other:?}"),
        }
    }
    let names: Vec<String> = if names_raw.is_empty() {
        Vec::new()
    } else {
        names_raw.split(';').map(str::to_owned).collect()
    };

    let getter_keys: Vec<RecordGetterKey> = getters
        .iter()
        .map(|g| RecordGetterKey {
            kind: g.kind as u8,
            owner: g.owner.clone(),
            name: g.name.clone(),
            descriptor: g.descriptor.clone(),
        })
        .collect();
    let cache_key = (method_name.to_owned(), getter_keys);

    let helper_name = if let Some(existing) = cache.get(&cache_key) {
        existing.clone()
    } else {
        let hname = format!("$r8x$record${method_name}${}", *helper_seq);
        *helper_seq += 1;
        let rec_desc = class_internal_to_descriptor(&record_internal);
        let helper = match method_name {
            "equals" => build_record_equals(&hname, &rec_desc, indy_desc, &getters)?,
            "hashCode" => build_record_hash_code(&hname, &rec_desc, &getters)?,
            "toString" => build_record_to_string(&hname, &rec_desc, &names, &getters)?,
            other => bail!("unsupported ObjectMethods operation {other}"),
        };
        extra_methods.push(helper);
        cache.insert(cache_key, hname.clone());
        hname
    };

    call_insns.push(Stmt {
        line,
        insn: IrInsn::Invoke {
            dst,
            kind: DexInvokeKind::Static,
            owner: owner_name.to_owned(),
            name: helper_name,
            descriptor: indy_desc.to_owned(),
            args: args.to_vec(),
        },
    });
    Ok(())
}

fn emit_record_component_read(
    receiver: ValueId,
    mh: &MethodHandleRef,
    value_types: &mut Vec<IrType>,
    insns: &mut Vec<Stmt>,
) -> Result<(ValueId, String)> {
    match mh.kind {
        MethodHandleKind::GetField => {
            let ty = IrType::from_descriptor(&mh.descriptor)
                .ok_or_else(|| anyhow::anyhow!("invalid record field type {}", mh.descriptor))?;
            let dst = alloc_val(ty.clone(), value_types);
            insns.push(Stmt {
                line: None,
                insn: IrInsn::GetField {
                    dst,
                    object: receiver,
                    owner: mh.owner.clone(),
                    name: mh.name.clone(),
                    descriptor: mh.descriptor.clone(),
                    kind: ty.reg_kind(),
                },
            });
            Ok((dst, mh.descriptor.clone()))
        }
        MethodHandleKind::InvokeVirtual
        | MethodHandleKind::InvokeInterface
        | MethodHandleKind::InvokeSpecial => {
            let (_, ret) = parse_method_descriptor(&mh.descriptor)
                .ok_or_else(|| anyhow::anyhow!("invalid record getter desc {}", mh.descriptor))?;
            let ty = IrType::from_descriptor(ret)
                .ok_or_else(|| anyhow::anyhow!("invalid record getter return {ret}"))?;
            let dst = alloc_val(ty, value_types);
            let kind = match mh.kind {
                MethodHandleKind::InvokeInterface => DexInvokeKind::Interface,
                MethodHandleKind::InvokeSpecial => DexInvokeKind::Direct,
                _ => DexInvokeKind::Virtual,
            };
            insns.push(Stmt {
                line: None,
                insn: IrInsn::Invoke {
                    dst: Some(dst),
                    kind,
                    owner: mh.owner.clone(),
                    name: mh.name.clone(),
                    descriptor: mh.descriptor.clone(),
                    args: vec![receiver],
                },
            });
            Ok((dst, ret.to_owned()))
        }
        other => bail!("unsupported MethodHandleKind in ObjectMethods: {other:?}"),
    }
}

fn build_record_equals(
    helper_name: &str,
    rec_desc: &str,
    helper_desc: &str,
    getters: &[MethodHandleRef],
) -> Result<IrMethod> {
    let mut value_types = Vec::new();
    let rec_ty = IrType::Ref(rec_desc.to_owned());
    let obj_ty = IrType::Ref("Ljava/lang/Object;".to_owned());
    let a = alloc_val(rec_ty.clone(), &mut value_types);
    let b = alloc_val(obj_ty, &mut value_types);
    let b_typed = alloc_val(rec_ty, &mut value_types);

    let mut blocks: Vec<Option<BasicBlock>> = vec![None, None, None];
    let t_val = alloc_val(IrType::Int, &mut value_types);
    let ret_true_bb = BlockId(1);
    blocks[1] = Some(BasicBlock {
        id: ret_true_bb,
        insns: vec![Stmt {
            line: None,
            insn: IrInsn::ConstInt {
                dst: t_val,
                value: 1,
            },
        }],
        terminator: Terminator::Return(Some(t_val), None),
        catch_handlers: Vec::new(),
    });
    let f_val = alloc_val(IrType::Int, &mut value_types);
    let ret_false_bb = BlockId(2);
    blocks[2] = Some(BasicBlock {
        id: ret_false_bb,
        insns: vec![Stmt {
            line: None,
            insn: IrInsn::ConstInt {
                dst: f_val,
                value: 0,
            },
        }],
        terminator: Terminator::Return(Some(f_val), None),
        catch_handlers: Vec::new(),
    });

    let is_inst = alloc_val(IrType::Int, &mut value_types);
    let inst_check_bb = push_block(
        &mut blocks,
        vec![Stmt {
            line: None,
            insn: IrInsn::InstanceOf {
                dst: is_inst,
                value: b,
                type_desc: rec_desc.to_owned(),
            },
        }],
        Terminator::IfZero {
            cond: CmpCond::Ne,
            value: is_inst,
            is_ref: false,
            true_bb: ret_true_bb, // patched below to first field check
            false_bb: ret_false_bb,
            line: None,
        },
    );

    blocks[0] = Some(BasicBlock {
        id: BlockId(0),
        insns: vec![
            Stmt {
                line: None,
                insn: IrInsn::Param {
                    dst: a,
                    slot_offset: 0,
                    ty: IrType::Ref(rec_desc.to_owned()),
                },
            },
            Stmt {
                line: None,
                insn: IrInsn::Param {
                    dst: b,
                    slot_offset: 1,
                    ty: IrType::Ref("Ljava/lang/Object;".to_owned()),
                },
            },
        ],
        terminator: Terminator::IfCmp {
            cond: CmpCond::Eq,
            lhs: a,
            rhs: b,
            is_ref: true,
            true_bb: ret_true_bb,
            false_bb: inst_check_bb,
            line: None,
        },
        catch_handlers: Vec::new(),
    });

    // Chain component comparisons backwards.
    let mut next_bb = ret_true_bb;
    for g in getters.iter().rev() {
        let mut insns = Vec::new();
        let (va, desc) = emit_record_component_read(a, g, &mut value_types, &mut insns)?;
        let (vb, _) = emit_record_component_read(b_typed, g, &mut value_types, &mut insns)?;

        let term = match desc.as_str() {
            "Z" | "B" | "C" | "S" | "I" => Terminator::IfCmp {
                cond: CmpCond::Eq,
                lhs: va,
                rhs: vb,
                is_ref: false,
                true_bb: next_bb,
                false_bb: ret_false_bb,
                line: None,
            },
            "J" => {
                let cmp = alloc_val(IrType::Int, &mut value_types);
                insns.push(Stmt {
                    line: None,
                    insn: IrInsn::CmpLong {
                        dst: cmp,
                        lhs: va,
                        rhs: vb,
                    },
                });
                Terminator::IfZero {
                    cond: CmpCond::Eq,
                    value: cmp,
                    is_ref: false,
                    true_bb: next_bb,
                    false_bb: ret_false_bb,
                    line: None,
                }
            }
            "F" => {
                let cmp = alloc_val(IrType::Int, &mut value_types);
                insns.push(Stmt {
                    line: None,
                    insn: IrInsn::Invoke {
                        dst: Some(cmp),
                        kind: DexInvokeKind::Static,
                        owner: "java/lang/Float".to_owned(),
                        name: "compare".to_owned(),
                        descriptor: "(FF)I".to_owned(),
                        args: vec![va, vb],
                    },
                });
                Terminator::IfZero {
                    cond: CmpCond::Eq,
                    value: cmp,
                    is_ref: false,
                    true_bb: next_bb,
                    false_bb: ret_false_bb,
                    line: None,
                }
            }
            "D" => {
                let cmp = alloc_val(IrType::Int, &mut value_types);
                insns.push(Stmt {
                    line: None,
                    insn: IrInsn::Invoke {
                        dst: Some(cmp),
                        kind: DexInvokeKind::Static,
                        owner: "java/lang/Double".to_owned(),
                        name: "compare".to_owned(),
                        descriptor: "(DD)I".to_owned(),
                        args: vec![va, vb],
                    },
                });
                Terminator::IfZero {
                    cond: CmpCond::Eq,
                    value: cmp,
                    is_ref: false,
                    true_bb: next_bb,
                    false_bb: ret_false_bb,
                    line: None,
                }
            }
            _ => {
                let eq = alloc_val(IrType::Int, &mut value_types);
                insns.push(Stmt {
                    line: None,
                    insn: IrInsn::Invoke {
                        dst: Some(eq),
                        kind: DexInvokeKind::Static,
                        owner: "java/util/Objects".to_owned(),
                        name: "equals".to_owned(),
                        descriptor: "(Ljava/lang/Object;Ljava/lang/Object;)Z".to_owned(),
                        args: vec![va, vb],
                    },
                });
                Terminator::IfZero {
                    cond: CmpCond::Ne,
                    value: eq,
                    is_ref: false,
                    true_bb: next_bb,
                    false_bb: ret_false_bb,
                    line: None,
                }
            }
        };
        next_bb = push_block(&mut blocks, insns, term);
    }

    let cast_bb = push_block(
        &mut blocks,
        vec![Stmt {
            line: None,
            insn: IrInsn::CheckCast {
                dst: b_typed,
                value: b,
                type_desc: rec_desc.to_owned(),
            },
        }],
        Terminator::Goto(next_bb),
    );
    if let Some(blk) = &mut blocks[inst_check_bb.0 as usize]
        && let Terminator::IfZero { true_bb, .. } = &mut blk.terminator
    {
        *true_bb = cast_bb;
    }

    Ok(IrMethod {
        access_flags: ACC_PRIVATE | ACC_STATIC | ACC_SYNTHETIC,
        name: helper_name.to_owned(),
        descriptor: helper_desc.to_owned(),
        exceptions: Vec::new(),
        signature: None,
        annotations: Vec::new(),
        annotation_default: None,
        parameter_annotations: Vec::new(),
        keep_flags: KeepFlags::REACHABLE | KeepFlags::SYNTHESIZED,
        mapped_lines: Vec::new(),
        blocks: blocks.into_iter().map(Option::unwrap).collect(),
        value_types,
        ins_size: 2,
    })
}

fn build_record_hash_code(
    helper_name: &str,
    rec_desc: &str,
    getters: &[MethodHandleRef],
) -> Result<IrMethod> {
    let mut value_types = Vec::new();
    let rec_ty = IrType::Ref(rec_desc.to_owned());
    let a = alloc_val(rec_ty.clone(), &mut value_types);
    let mut insns = vec![Stmt {
        line: None,
        insn: IrInsn::Param {
            dst: a,
            slot_offset: 0,
            ty: rec_ty,
        },
    }];

    let mut acc = alloc_val(IrType::Int, &mut value_types);
    insns.push(Stmt {
        line: None,
        insn: IrInsn::ConstInt { dst: acc, value: 0 },
    });

    let c31 = alloc_val(IrType::Int, &mut value_types);
    if getters.len() > 1 {
        insns.push(Stmt {
            line: None,
            insn: IrInsn::ConstInt {
                dst: c31,
                value: 31,
            },
        });
    }

    for (idx, g) in getters.iter().enumerate() {
        let (val, desc) = emit_record_component_read(a, g, &mut value_types, &mut insns)?;
        let comp_hash = match desc.as_str() {
            "B" | "C" | "S" | "I" => val,
            "Z" => invoke_static_hash("java/lang/Boolean", "(Z)I", val, &mut value_types, &mut insns),
            "J" => invoke_static_hash("java/lang/Long", "(J)I", val, &mut value_types, &mut insns),
            "F" => invoke_static_hash("java/lang/Float", "(F)I", val, &mut value_types, &mut insns),
            "D" => invoke_static_hash("java/lang/Double", "(D)I", val, &mut value_types, &mut insns),
            _ => invoke_static_hash(
                "java/util/Objects",
                "(Ljava/lang/Object;)I",
                val,
                &mut value_types,
                &mut insns,
            ),
        };
        if idx == 0 {
            acc = comp_hash;
        } else {
            let scaled = alloc_val(IrType::Int, &mut value_types);
            insns.push(Stmt {
                line: None,
                insn: IrInsn::Binary {
                    dst: scaled,
                    op: crate::ir::BinOp::Mul,
                    kind: crate::ir::PrimKind::Int,
                    lhs: acc,
                    rhs: c31,
                },
            });
            let next_acc = alloc_val(IrType::Int, &mut value_types);
            insns.push(Stmt {
                line: None,
                insn: IrInsn::Binary {
                    dst: next_acc,
                    op: crate::ir::BinOp::Add,
                    kind: crate::ir::PrimKind::Int,
                    lhs: scaled,
                    rhs: comp_hash,
                },
            });
            acc = next_acc;
        }
    }

    Ok(IrMethod {
        access_flags: ACC_PRIVATE | ACC_STATIC | ACC_SYNTHETIC,
        name: helper_name.to_owned(),
        descriptor: format!("({rec_desc})I"),
        exceptions: Vec::new(),
        signature: None,
        annotations: Vec::new(),
        annotation_default: None,
        parameter_annotations: Vec::new(),
        keep_flags: KeepFlags::REACHABLE | KeepFlags::SYNTHESIZED,
        mapped_lines: Vec::new(),
        blocks: vec![BasicBlock {
            id: BlockId(0),
            insns,
            terminator: Terminator::Return(Some(acc), None),
            catch_handlers: Vec::new(),
        }],
        value_types,
        ins_size: 1,
    })
}

fn invoke_static_hash(
    owner: &str,
    descriptor: &str,
    arg: ValueId,
    value_types: &mut Vec<IrType>,
    insns: &mut Vec<Stmt>,
) -> ValueId {
    let dst = alloc_val(IrType::Int, value_types);
    insns.push(Stmt {
        line: None,
        insn: IrInsn::Invoke {
            dst: Some(dst),
            kind: DexInvokeKind::Static,
            owner: owner.to_owned(),
            name: "hashCode".to_owned(),
            descriptor: descriptor.to_owned(),
            args: vec![arg],
        },
    });
    dst
}

fn build_record_to_string(
    helper_name: &str,
    rec_desc: &str,
    names: &[String],
    getters: &[MethodHandleRef],
) -> Result<IrMethod> {
    let mut value_types = Vec::new();
    let rec_ty = IrType::Ref(rec_desc.to_owned());
    let str_ty = IrType::Ref("Ljava/lang/String;".to_owned());
    let cls_ty = IrType::Ref("Ljava/lang/Class;".to_owned());
    let sb_ty = IrType::Ref("Ljava/lang/StringBuilder;".to_owned());

    let a = alloc_val(rec_ty.clone(), &mut value_types);
    let mut insns = vec![Stmt {
        line: None,
        insn: IrInsn::Param {
            dst: a,
            slot_offset: 0,
            ty: rec_ty,
        },
    }];

    let sb_id = alloc_val(sb_ty, &mut value_types);
    insns.push(Stmt {
        line: None,
        insn: IrInsn::NewInstance {
            dst: sb_id,
            class_desc: "Ljava/lang/StringBuilder;".to_owned(),
        },
    });
    insns.push(Stmt {
        line: None,
        insn: IrInsn::Invoke {
            dst: None,
            kind: DexInvokeKind::Direct,
            owner: "java/lang/StringBuilder".to_owned(),
            name: "<init>".to_owned(),
            descriptor: "()V".to_owned(),
            args: vec![sb_id],
        },
    });

    let cls_id = alloc_val(cls_ty, &mut value_types);
    insns.push(Stmt {
        line: None,
        insn: IrInsn::Invoke {
            dst: Some(cls_id),
            kind: DexInvokeKind::Virtual,
            owner: "java/lang/Object".to_owned(),
            name: "getClass".to_owned(),
            descriptor: "()Ljava/lang/Class;".to_owned(),
            args: vec![a],
        },
    });
    let simple_name = alloc_val(str_ty.clone(), &mut value_types);
    insns.push(Stmt {
        line: None,
        insn: IrInsn::Invoke {
            dst: Some(simple_name),
            kind: DexInvokeKind::Virtual,
            owner: "java/lang/Class".to_owned(),
            name: "getSimpleName".to_owned(),
            descriptor: "()Ljava/lang/String;".to_owned(),
            args: vec![cls_id],
        },
    });
    emit_sb_append(
        sb_id,
        simple_name,
        "Ljava/lang/String;",
        None,
        &mut value_types,
        &mut insns,
    );
    emit_sb_append_literal(sb_id, "[".to_owned(), None, &mut value_types, &mut insns);

    for (idx, g) in getters.iter().enumerate() {
        if idx > 0 {
            emit_sb_append_literal(sb_id, ", ".to_owned(), None, &mut value_types, &mut insns);
        }
        let fname = names
            .get(idx)
            .map(String::as_str)
            .unwrap_or(g.name.as_str());
        emit_sb_append_literal(
            sb_id,
            format!("{fname}="),
            None,
            &mut value_types,
            &mut insns,
        );
        let (val, desc) = emit_record_component_read(a, g, &mut value_types, &mut insns)?;
        emit_sb_append(sb_id, val, &desc, None, &mut value_types, &mut insns);
    }
    emit_sb_append_literal(sb_id, "]".to_owned(), None, &mut value_types, &mut insns);

    let out_str = alloc_val(str_ty, &mut value_types);
    insns.push(Stmt {
        line: None,
        insn: IrInsn::Invoke {
            dst: Some(out_str),
            kind: DexInvokeKind::Virtual,
            owner: "java/lang/StringBuilder".to_owned(),
            name: "toString".to_owned(),
            descriptor: "()Ljava/lang/String;".to_owned(),
            args: vec![sb_id],
        },
    });

    Ok(IrMethod {
        access_flags: ACC_PRIVATE | ACC_STATIC | ACC_SYNTHETIC,
        name: helper_name.to_owned(),
        descriptor: format!("({rec_desc})Ljava/lang/String;"),
        exceptions: Vec::new(),
        signature: None,
        annotations: Vec::new(),
        annotation_default: None,
        parameter_annotations: Vec::new(),
        keep_flags: KeepFlags::REACHABLE | KeepFlags::SYNTHESIZED,
        mapped_lines: Vec::new(),
        blocks: vec![BasicBlock {
            id: BlockId(0),
            insns,
            terminator: Terminator::Return(Some(out_str), None),
            catch_handlers: Vec::new(),
        }],
        value_types,
        ins_size: 1,
    })
}

#[allow(clippy::too_many_arguments)]
fn lower_string_concat(
    bsm_name: &str,
    bsm: &BootstrapMethod,
    indy_desc: &str,
    args: &[ValueId],
    dst: Option<ValueId>,
    line: Option<u32>,
    value_types: &mut Vec<IrType>,
    insns: &mut Vec<Stmt>,
) -> Result<()> {
    let (param_descs, _) = parse_method_descriptor(indy_desc)
        .ok_or_else(|| anyhow::anyhow!("invalid StringConcatFactory descriptor {indy_desc}"))?;
    if param_descs.len() != args.len() {
        bail!(
            "StringConcatFactory arg count mismatch: {} vs {}",
            param_descs.len(),
            args.len()
        );
    }

    let sb_ty = IrType::Ref("Ljava/lang/StringBuilder;".to_owned());
    let sb_id = alloc_val(sb_ty, value_types);
    insns.push(Stmt {
        line,
        insn: IrInsn::NewInstance {
            dst: sb_id,
            class_desc: "Ljava/lang/StringBuilder;".to_owned(),
        },
    });
    insns.push(Stmt {
        line,
        insn: IrInsn::Invoke {
            dst: None,
            kind: DexInvokeKind::Direct,
            owner: "java/lang/StringBuilder".to_owned(),
            name: "<init>".to_owned(),
            descriptor: "()V".to_owned(),
            args: vec![sb_id],
        },
    });

    if bsm_name == "makeConcat" {
        for (&arg_id, &pdesc) in args.iter().zip(param_descs.iter()) {
            emit_sb_append(sb_id, arg_id, pdesc, line, value_types, insns);
        }
    } else if bsm_name == "makeConcatWithConstants" {
        let recipe = match bsm.args.first() {
            Some(ConstValue::String(s)) => s.as_str(),
            other => bail!("invalid StringConcatFactory recipe arg: {other:?}"),
        };
        let mut arg_idx = 0usize;
        let mut const_idx = 1usize;
        let mut lit = String::new();

        for ch in recipe.chars() {
            if ch == '\u{0001}' || ch == '\u{0002}' {
                if !lit.is_empty() {
                    emit_sb_append_literal(
                        sb_id,
                        std::mem::take(&mut lit),
                        line,
                        value_types,
                        insns,
                    );
                }
                if ch == '\u{0001}' {
                    let arg_id = *args
                        .get(arg_idx)
                        .ok_or_else(|| anyhow::anyhow!("recipe dynamic arg {arg_idx} out of bounds"))?;
                    let pdesc = param_descs[arg_idx];
                    arg_idx += 1;
                    emit_sb_append(sb_id, arg_id, pdesc, line, value_types, insns);
                } else {
                    let cv = bsm
                        .args
                        .get(const_idx)
                        .ok_or_else(|| anyhow::anyhow!("recipe static const {const_idx} out of bounds"))?;
                    const_idx += 1;
                    emit_sb_append_const(sb_id, cv, line, value_types, insns)?;
                }
            } else {
                lit.push(ch);
            }
        }
        if !lit.is_empty() {
            emit_sb_append_literal(sb_id, lit, line, value_types, insns);
        }
    } else {
        bail!("unsupported StringConcatFactory bootstrap {bsm_name}");
    }

    insns.push(Stmt {
        line,
        insn: IrInsn::Invoke {
            dst,
            kind: DexInvokeKind::Virtual,
            owner: "java/lang/StringBuilder".to_owned(),
            name: "toString".to_owned(),
            descriptor: "()Ljava/lang/String;".to_owned(),
            args: vec![sb_id],
        },
    });
    Ok(())
}

fn emit_sb_append_literal(
    sb_id: ValueId,
    text: String,
    line: Option<u32>,
    value_types: &mut Vec<IrType>,
    insns: &mut Vec<Stmt>,
) {
    let str_id = alloc_val(IrType::Ref("Ljava/lang/String;".to_owned()), value_types);
    insns.push(Stmt {
        line,
        insn: IrInsn::ConstString {
            dst: str_id,
            value: text,
        },
    });
    emit_sb_append(sb_id, str_id, "Ljava/lang/String;", line, value_types, insns);
}

fn emit_sb_append_const(
    sb_id: ValueId,
    cv: &ConstValue,
    line: Option<u32>,
    value_types: &mut Vec<IrType>,
    insns: &mut Vec<Stmt>,
) -> Result<()> {
    match cv {
        ConstValue::String(s) => emit_sb_append_literal(sb_id, s.clone(), line, value_types, insns),
        ConstValue::Int(v) => {
            let id = alloc_val(IrType::Int, value_types);
            insns.push(Stmt {
                line,
                insn: IrInsn::ConstInt { dst: id, value: *v },
            });
            emit_sb_append(sb_id, id, "I", line, value_types, insns);
        }
        ConstValue::Long(v) => {
            let id = alloc_val(IrType::Long, value_types);
            insns.push(Stmt {
                line,
                insn: IrInsn::ConstLong { dst: id, value: *v },
            });
            emit_sb_append(sb_id, id, "J", line, value_types, insns);
        }
        ConstValue::Float(bits) => {
            let id = alloc_val(IrType::Float, value_types);
            insns.push(Stmt {
                line,
                insn: IrInsn::ConstFloat {
                    dst: id,
                    bits: *bits,
                },
            });
            emit_sb_append(sb_id, id, "F", line, value_types, insns);
        }
        ConstValue::Double(bits) => {
            let id = alloc_val(IrType::Double, value_types);
            insns.push(Stmt {
                line,
                insn: IrInsn::ConstDouble {
                    dst: id,
                    bits: *bits,
                },
            });
            emit_sb_append(sb_id, id, "D", line, value_types, insns);
        }
        ConstValue::Class(cls) => {
            let id = alloc_val(IrType::Ref("Ljava/lang/Class;".to_owned()), value_types);
            insns.push(Stmt {
                line,
                insn: IrInsn::ConstClass {
                    dst: id,
                    descriptor: class_internal_to_descriptor(cls),
                },
            });
            emit_sb_append(sb_id, id, "Ljava/lang/Object;", line, value_types, insns);
        }
        other => bail!("unsupported StringConcatFactory constant {other:?}"),
    }
    Ok(())
}

fn emit_sb_append(
    sb_id: ValueId,
    arg_id: ValueId,
    param_desc: &str,
    line: Option<u32>,
    value_types: &mut Vec<IrType>,
    insns: &mut Vec<Stmt>,
) {
    let append_sig = match param_desc {
        "Z" => "(Z)Ljava/lang/StringBuilder;",
        "C" => "(C)Ljava/lang/StringBuilder;",
        "B" | "S" | "I" => "(I)Ljava/lang/StringBuilder;",
        "J" => "(J)Ljava/lang/StringBuilder;",
        "F" => "(F)Ljava/lang/StringBuilder;",
        "D" => "(D)Ljava/lang/StringBuilder;",
        "Ljava/lang/String;" => "(Ljava/lang/String;)Ljava/lang/StringBuilder;",
        _ => "(Ljava/lang/Object;)Ljava/lang/StringBuilder;",
    };
    let ret_sb = alloc_val(IrType::Ref("Ljava/lang/StringBuilder;".to_owned()), value_types);
    insns.push(Stmt {
        line,
        insn: IrInsn::Invoke {
            dst: Some(ret_sb),
            kind: DexInvokeKind::Virtual,
            owner: "java/lang/StringBuilder".to_owned(),
            name: "append".to_owned(),
            descriptor: append_sig.to_owned(),
            args: vec![sb_id, arg_id],
        },
    });
}

#[allow(clippy::too_many_arguments)]
fn lower_lambda_metafactory(
    owner_name: &str,
    seq: usize,
    bsm: &BootstrapMethod,
    sam_name: &str,
    indy_desc: &str,
    args: &[ValueId],
    dst: Option<ValueId>,
    line: Option<u32>,
    value_types: &mut Vec<IrType>,
    call_insns: &mut Vec<Stmt>,
    methods_to_widen: &mut FxHashSet<(String, String, String)>,
) -> Result<IrClass> {
    let syn_name = format!("{owner_name}$$ExternalSyntheticLambda{seq}");
    let syn_desc = class_internal_to_descriptor(&syn_name);

    let sam_method_type = match bsm.args.first() {
        Some(ConstValue::MethodType(s)) => s.clone(),
        other => bail!("LambdaMetafactory missing samMethodType: {other:?}"),
    };
    let impl_mh = match bsm.args.get(1) {
        Some(ConstValue::MethodHandle(mh)) => mh.clone(),
        other => bail!("LambdaMetafactory missing implMethod: {other:?}"),
    };
    let inst_method_type = match bsm.args.get(2) {
        Some(ConstValue::MethodType(s)) => s.clone(),
        other => bail!("LambdaMetafactory missing instantiatedMethodType: {other:?}"),
    };

    let (capture_descs, ret_desc) = parse_method_descriptor(indy_desc)
        .ok_or_else(|| anyhow::anyhow!("invalid lambda indy desc {indy_desc}"))?;
    let sam_iface = ret_desc
        .strip_prefix('L')
        .and_then(|s| s.strip_suffix(';'))
        .ok_or_else(|| anyhow::anyhow!("lambda return type is not interface: {ret_desc}"))?
        .to_owned();

    let mut interfaces = vec![sam_iface];
    let mut bridge_types: Vec<String> = Vec::new();
    if bsm.handle.name == "altMetafactory" {
        let flags = match bsm.args.get(3) {
            Some(ConstValue::Int(f)) => *f,
            other => bail!("altMetafactory missing flags: {other:?}"),
        };
        let mut cursor = 4usize;
        if (flags & 1) != 0 && !interfaces.iter().any(|i| i == "java/io/Serializable") {
            interfaces.push("java/io/Serializable".to_owned());
        }
        if (flags & 2) != 0 {
            let count = match bsm.args.get(cursor) {
                Some(ConstValue::Int(c)) => *c as usize,
                _ => 0,
            };
            cursor += 1;
            for _ in 0..count {
                if let Some(ConstValue::Class(c)) = bsm.args.get(cursor)
                    && !interfaces.contains(c)
                {
                    interfaces.push(c.clone());
                }
                cursor += 1;
            }
        }
        if (flags & 4) != 0 {
            let count = match bsm.args.get(cursor) {
                Some(ConstValue::Int(c)) => *c as usize,
                _ => 0,
            };
            cursor += 1;
            for _ in 0..count {
                if let Some(ConstValue::MethodType(mt)) = bsm.args.get(cursor)
                    && mt != &sam_method_type
                    && !bridge_types.contains(mt)
                {
                    bridge_types.push(mt.clone());
                }
                cursor += 1;
            }
        }
    }

    if impl_mh.name != "<init>" {
        methods_to_widen.insert((
            impl_mh.owner.clone(),
            impl_mh.name.clone(),
            impl_mh.descriptor.clone(),
        ));
    }

    let mut fields = Vec::new();
    let mut methods = Vec::new();
    let capture_descs_owned: Vec<String> = capture_descs.iter().map(|s| (*s).to_owned()).collect();

    if capture_descs_owned.is_empty() {
        fields.push(IrField {
            access_flags: ACC_PUBLIC | ACC_STATIC | ACC_FINAL | ACC_SYNTHETIC,
            name: "INSTANCE".to_owned(),
            descriptor: syn_desc.clone(),
            constant_value: None,
            signature: None,
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
        });
        methods.push(build_lambda_init(&syn_name, &syn_desc, &[])?);
        methods.push(build_stateless_clinit(&syn_name, &syn_desc));

        if let Some(d) = dst {
            call_insns.push(Stmt {
                line,
                insn: IrInsn::GetStatic {
                    dst: d,
                    owner: syn_name.clone(),
                    name: "INSTANCE".to_owned(),
                    descriptor: syn_desc.clone(),
                    kind: RegKind::Ref,
                },
            });
        }
    } else {
        for (idx, desc) in capture_descs_owned.iter().enumerate() {
            fields.push(IrField {
                access_flags: ACC_PRIVATE | ACC_FINAL | ACC_SYNTHETIC,
                name: format!("f${idx}"),
                descriptor: desc.clone(),
                constant_value: None,
                signature: None,
                annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
            });
        }
        methods.push(build_lambda_init(&syn_name, &syn_desc, &capture_descs_owned)?);

        let init_desc = format!("({})V", capture_descs_owned.concat());
        let target_id = dst.unwrap_or_else(|| alloc_val(IrType::Ref(syn_desc.clone()), value_types));
        call_insns.push(Stmt {
            line,
            insn: IrInsn::NewInstance {
                dst: target_id,
                class_desc: syn_desc.clone(),
            },
        });
        let mut init_args = Vec::with_capacity(1 + args.len());
        init_args.push(target_id);
        init_args.extend_from_slice(args);
        call_insns.push(Stmt {
            line,
            insn: IrInsn::Invoke {
                dst: None,
                kind: DexInvokeKind::Direct,
                owner: syn_name.clone(),
                name: "<init>".to_owned(),
                descriptor: init_desc,
                args: init_args,
            },
        });
    }

    methods.push(build_lambda_sam_method(
        &syn_name,
        &syn_desc,
        sam_name,
        &sam_method_type,
        &inst_method_type,
        &capture_descs_owned,
        &impl_mh,
    )?);

    for bridge_desc in bridge_types {
        methods.push(build_lambda_bridge_method(
            &syn_name,
            &syn_desc,
            sam_name,
            &bridge_desc,
            &sam_method_type,
        )?);
    }

    Ok(IrClass {
        access_flags: ACC_PUBLIC | ACC_FINAL | ACC_SYNTHETIC,
        name: syn_name,
        super_name: Some("java/lang/Object".to_owned()),
        interfaces,
        source_file: None,
        signature: None,
        nest_host: None,
        nest_members: Vec::new(),
        enclosing_method: None,
        inner_classes: Vec::new(),
        annotations: Vec::new(),
        keep_flags: KeepFlags::REACHABLE,
        fields,
        methods,
    }.with_synthesized_members())
}

fn build_lambda_init(
    syn_name: &str,
    syn_desc: &str,
    capture_descs: &[String],
) -> Result<IrMethod> {
    let mut value_types = Vec::new();
    let mut insns = Vec::new();

    let this_id = alloc_val(IrType::Ref(syn_desc.to_owned()), &mut value_types);
    insns.push(Stmt {
        line: None,
        insn: IrInsn::Param {
            dst: this_id,
            slot_offset: 0,
            ty: IrType::Ref(syn_desc.to_owned()),
        },
    });

    let mut param_ids = Vec::with_capacity(capture_descs.len());
    let mut slot = 1u16;
    for desc in capture_descs {
        let ty = IrType::from_descriptor(desc).unwrap();
        let wide = ty.is_wide();
        let pid = alloc_val(ty.clone(), &mut value_types);
        insns.push(Stmt {
            line: None,
            insn: IrInsn::Param {
                dst: pid,
                slot_offset: slot,
                ty,
            },
        });
        param_ids.push(pid);
        slot += if wide { 2 } else { 1 };
    }

    insns.push(Stmt {
        line: None,
        insn: IrInsn::Invoke {
            dst: None,
            kind: DexInvokeKind::Direct,
            owner: "java/lang/Object".to_owned(),
            name: "<init>".to_owned(),
            descriptor: "()V".to_owned(),
            args: vec![this_id],
        },
    });

    for (idx, (pid, desc)) in param_ids.iter().zip(capture_descs.iter()).enumerate() {
        let ty = IrType::from_descriptor(desc).unwrap();
        insns.push(Stmt {
            line: None,
            insn: IrInsn::PutField {
                src: *pid,
                object: this_id,
                owner: syn_name.to_owned(),
                name: format!("f${idx}"),
                descriptor: desc.clone(),
                kind: ty.reg_kind(),
            },
        });
    }

    Ok(IrMethod {
        access_flags: ACC_PUBLIC | ACC_SYNTHETIC,
        name: "<init>".to_owned(),
        descriptor: format!("({})V", capture_descs.concat()),
        exceptions: Vec::new(),
        signature: None,
        annotations: Vec::new(),
        annotation_default: None,
        parameter_annotations: Vec::new(),
        keep_flags: KeepFlags::REACHABLE,
        mapped_lines: Vec::new(),
        blocks: vec![BasicBlock {
            id: BlockId(0),
            insns,
            terminator: Terminator::Return(None, None),
            catch_handlers: Vec::new(),
        }],
        value_types,
        ins_size: slot,
    })
}

fn build_stateless_clinit(syn_name: &str, syn_desc: &str) -> IrMethod {
    let mut value_types = Vec::new();
    let inst = alloc_val(IrType::Ref(syn_desc.to_owned()), &mut value_types);
    let insns = vec![
        Stmt {
            line: None,
            insn: IrInsn::NewInstance {
                dst: inst,
                class_desc: syn_desc.to_owned(),
            },
        },
        Stmt {
            line: None,
            insn: IrInsn::Invoke {
                dst: None,
                kind: DexInvokeKind::Direct,
                owner: syn_name.to_owned(),
                name: "<init>".to_owned(),
                descriptor: "()V".to_owned(),
                args: vec![inst],
            },
        },
        Stmt {
            line: None,
            insn: IrInsn::PutStatic {
                src: inst,
                owner: syn_name.to_owned(),
                name: "INSTANCE".to_owned(),
                descriptor: syn_desc.to_owned(),
                kind: RegKind::Ref,
            },
        },
    ];
    IrMethod {
        access_flags: ACC_STATIC | ACC_SYNTHETIC,
        name: "<clinit>".to_owned(),
        descriptor: "()V".to_owned(),
        exceptions: Vec::new(),
        signature: None,
        annotations: Vec::new(),
        annotation_default: None,
        parameter_annotations: Vec::new(),
        keep_flags: KeepFlags::REACHABLE,
        mapped_lines: Vec::new(),
        blocks: vec![BasicBlock {
            id: BlockId(0),
            insns,
            terminator: Terminator::Return(None, None),
            catch_handlers: Vec::new(),
        }],
        value_types,
        ins_size: 0,
    }
}

fn build_lambda_sam_method(
    syn_name: &str,
    syn_desc: &str,
    sam_name: &str,
    sam_desc: &str,
    inst_desc: &str,
    capture_descs: &[String],
    impl_mh: &MethodHandleRef,
) -> Result<IrMethod> {
    let (sam_params, sam_ret) = parse_method_descriptor(sam_desc)
        .ok_or_else(|| anyhow::anyhow!("invalid samMethodType {sam_desc}"))?;
    let (inst_params, _inst_ret) = parse_method_descriptor(inst_desc)
        .ok_or_else(|| anyhow::anyhow!("invalid instantiatedMethodType {inst_desc}"))?;
    let (impl_params, impl_ret) = parse_method_descriptor(&impl_mh.descriptor)
        .ok_or_else(|| anyhow::anyhow!("invalid implMethod desc {}", impl_mh.descriptor))?;

    let mut value_types = Vec::new();
    let mut insns = Vec::new();

    let this_id = alloc_val(IrType::Ref(syn_desc.to_owned()), &mut value_types);
    insns.push(Stmt {
        line: None,
        insn: IrInsn::Param {
            dst: this_id,
            slot_offset: 0,
            ty: IrType::Ref(syn_desc.to_owned()),
        },
    });

    let mut sam_param_vals = Vec::with_capacity(sam_params.len());
    let mut slot = 1u16;
    for pdesc in &sam_params {
        let ty = IrType::from_descriptor(pdesc).unwrap();
        let wide = ty.is_wide();
        let pid = alloc_val(ty.clone(), &mut value_types);
        insns.push(Stmt {
            line: None,
            insn: IrInsn::Param {
                dst: pid,
                slot_offset: slot,
                ty,
            },
        });
        sam_param_vals.push((pid, (*pdesc).to_owned()));
        slot += if wide { 2 } else { 1 };
    }

    let mut call_args = Vec::new();
    for (idx, cdesc) in capture_descs.iter().enumerate() {
        let ty = IrType::from_descriptor(cdesc).unwrap();
        let fid = alloc_val(ty.clone(), &mut value_types);
        insns.push(Stmt {
            line: None,
            insn: IrInsn::GetField {
                dst: fid,
                object: this_id,
                owner: syn_name.to_owned(),
                name: format!("f${idx}"),
                descriptor: cdesc.clone(),
                kind: ty.reg_kind(),
            },
        });
        call_args.push(fid);
    }

    let is_static_or_new = matches!(
        impl_mh.kind,
        MethodHandleKind::InvokeStatic | MethodHandleKind::NewInvokeSpecial
    );
    let recv_from_sam = !is_static_or_new && capture_descs.is_empty();

    for (idx, (sam_val, sam_pdesc)) in sam_param_vals.into_iter().enumerate() {
        let inst_desc = inst_params
            .get(idx)
            .map(|s| (*s).to_owned())
            .unwrap_or_else(|| sam_pdesc.clone());
        let step1 = adapt_value(sam_val, &sam_pdesc, &inst_desc, &mut value_types, &mut insns);

        let impl_target_desc = if recv_from_sam && idx == 0 {
            class_internal_to_descriptor(&impl_mh.owner)
        } else {
            let impl_idx =
                (capture_descs.len() + idx).saturating_sub(if is_static_or_new { 0 } else { 1 });
            impl_params
                .get(impl_idx)
                .map(|s| (*s).to_owned())
                .unwrap_or_else(|| inst_desc.clone())
        };
        let adapted = adapt_value(
            step1,
            &inst_desc,
            &impl_target_desc,
            &mut value_types,
            &mut insns,
        );
        call_args.push(adapted);
    }

    let term = if impl_mh.kind == MethodHandleKind::NewInvokeSpecial {
        let owner_desc = class_internal_to_descriptor(&impl_mh.owner);
        let obj_id = alloc_val(IrType::Ref(owner_desc.clone()), &mut value_types);
        insns.push(Stmt {
            line: None,
            insn: IrInsn::NewInstance {
                dst: obj_id,
                class_desc: owner_desc.clone(),
            },
        });
        let mut init_args = Vec::with_capacity(1 + call_args.len());
        init_args.push(obj_id);
        init_args.extend(call_args);
        insns.push(Stmt {
            line: None,
            insn: IrInsn::Invoke {
                dst: None,
                kind: DexInvokeKind::Direct,
                owner: impl_mh.owner.clone(),
                name: "<init>".to_owned(),
                descriptor: impl_mh.descriptor.clone(),
                args: init_args,
            },
        });
        if sam_ret == "V" {
            Terminator::Return(None, None)
        } else {
            let ret_val = adapt_value(obj_id, &owner_desc, sam_ret, &mut value_types, &mut insns);
            Terminator::Return(Some(ret_val), None)
        }
    } else {
        let kind = match impl_mh.kind {
            MethodHandleKind::InvokeStatic => DexInvokeKind::Static,
            MethodHandleKind::InvokeVirtual => DexInvokeKind::Virtual,
            MethodHandleKind::InvokeInterface => DexInvokeKind::Interface,
            MethodHandleKind::InvokeSpecial => DexInvokeKind::Virtual,
            other => bail!("unsupported MethodHandleKind in LambdaMetafactory: {other:?}"),
        };
        let dst = IrType::from_descriptor(impl_ret).map(|ty| alloc_val(ty, &mut value_types));
        insns.push(Stmt {
            line: None,
            insn: IrInsn::Invoke {
                dst,
                kind,
                owner: impl_mh.owner.clone(),
                name: impl_mh.name.clone(),
                descriptor: impl_mh.descriptor.clone(),
                args: call_args,
            },
        });
        if sam_ret == "V" {
            Terminator::Return(None, None)
        } else {
            let raw_ret = dst.ok_or_else(|| {
                anyhow::anyhow!(
                    "lambda SAM expects {sam_ret}, but implMethod {} returned void",
                    impl_mh.name
                )
            })?;
            let ret_val = adapt_value(raw_ret, impl_ret, sam_ret, &mut value_types, &mut insns);
            Terminator::Return(Some(ret_val), None)
        }
    };

    Ok(IrMethod {
        access_flags: ACC_PUBLIC | ACC_SYNTHETIC,
        name: sam_name.to_owned(),
        descriptor: sam_desc.to_owned(),
        exceptions: Vec::new(),
        signature: None,
        annotations: Vec::new(),
        annotation_default: None,
        parameter_annotations: Vec::new(),
        keep_flags: KeepFlags::REACHABLE,
        mapped_lines: Vec::new(),
        blocks: vec![BasicBlock {
            id: BlockId(0),
            insns,
            terminator: term,
            catch_handlers: Vec::new(),
        }],
        value_types,
        ins_size: slot,
    })
}

fn build_lambda_bridge_method(
    syn_name: &str,
    syn_desc: &str,
    sam_name: &str,
    bridge_desc: &str,
    target_desc: &str,
) -> Result<IrMethod> {
    let (b_params, b_ret) = parse_method_descriptor(bridge_desc)
        .ok_or_else(|| anyhow::anyhow!("invalid bridge desc {bridge_desc}"))?;
    let (t_params, t_ret) = parse_method_descriptor(target_desc)
        .ok_or_else(|| anyhow::anyhow!("invalid target desc {target_desc}"))?;

    let mut value_types = Vec::new();
    let mut insns = Vec::new();
    let this_id = alloc_val(IrType::Ref(syn_desc.to_owned()), &mut value_types);
    insns.push(Stmt {
        line: None,
        insn: IrInsn::Param {
            dst: this_id,
            slot_offset: 0,
            ty: IrType::Ref(syn_desc.to_owned()),
        },
    });

    let mut args = vec![this_id];
    let mut slot = 1u16;
    for (&bp, &tp) in b_params.iter().zip(t_params.iter()) {
        let ty = IrType::from_descriptor(bp).unwrap();
        let wide = ty.is_wide();
        let pid = alloc_val(ty, &mut value_types);
        insns.push(Stmt {
            line: None,
            insn: IrInsn::Param {
                dst: pid,
                slot_offset: slot,
                ty: IrType::from_descriptor(bp).unwrap(),
            },
        });
        slot += if wide { 2 } else { 1 };
        args.push(adapt_value(pid, bp, tp, &mut value_types, &mut insns));
    }

    let dst = IrType::from_descriptor(t_ret).map(|ty| alloc_val(ty, &mut value_types));
    insns.push(Stmt {
        line: None,
        insn: IrInsn::Invoke {
            dst,
            kind: DexInvokeKind::Virtual,
            owner: syn_name.to_owned(),
            name: sam_name.to_owned(),
            descriptor: target_desc.to_owned(),
            args,
        },
    });
    let term = if b_ret == "V" {
        Terminator::Return(None, None)
    } else {
        let r = dst.unwrap();
        let adapted = adapt_value(r, t_ret, b_ret, &mut value_types, &mut insns);
        Terminator::Return(Some(adapted), None)
    };

    Ok(IrMethod {
        access_flags: ACC_PUBLIC | ACC_BRIDGE | ACC_SYNTHETIC,
        name: sam_name.to_owned(),
        descriptor: bridge_desc.to_owned(),
        exceptions: Vec::new(),
        signature: None,
        annotations: Vec::new(),
        annotation_default: None,
        parameter_annotations: Vec::new(),
        keep_flags: KeepFlags::REACHABLE,
        mapped_lines: Vec::new(),
        blocks: vec![BasicBlock {
            id: BlockId(0),
            insns,
            terminator: term,
            catch_handlers: Vec::new(),
        }],
        value_types,
        ins_size: slot,
    })
}

fn adapt_value(
    val: ValueId,
    from_desc: &str,
    to_desc: &str,
    value_types: &mut Vec<IrType>,
    insns: &mut Vec<Stmt>,
) -> ValueId {
    if from_desc == to_desc {
        return val;
    }
    let from_is_prim = is_primitive_desc(from_desc);
    let to_is_prim = is_primitive_desc(to_desc);

    match (from_is_prim, to_is_prim) {
        (true, false) => {
            let (wrapper, _) = box_info(from_desc).unwrap();
            let wrap_desc = class_internal_to_descriptor(wrapper);
            let boxed = alloc_val(IrType::Ref(wrap_desc.clone()), value_types);
            insns.push(Stmt {
                line: None,
                insn: IrInsn::Invoke {
                    dst: Some(boxed),
                    kind: DexInvokeKind::Static,
                    owner: wrapper.to_owned(),
                    name: "valueOf".to_owned(),
                    descriptor: format!("({from_desc}){wrap_desc}"),
                    args: vec![val],
                },
            });
            boxed
        }
        (false, true) => {
            if let Some((src_wrapper, src_unbox, src_prim)) = unbox_info_for_wrapper(from_desc)
                && src_prim != to_desc
            {
                let src_prim_ty = IrType::from_descriptor(src_prim).unwrap();
                let unboxed = alloc_val(src_prim_ty, value_types);
                insns.push(Stmt {
                    line: None,
                    insn: IrInsn::Invoke {
                        dst: Some(unboxed),
                        kind: DexInvokeKind::Virtual,
                        owner: src_wrapper.to_owned(),
                        name: src_unbox.to_owned(),
                        descriptor: format!("(){src_prim}"),
                        args: vec![val],
                    },
                });
                return adapt_value(unboxed, src_prim, to_desc, value_types, insns);
            }
            let (wrapper, unbox_method) = box_info(to_desc).unwrap();
            let wrap_desc = class_internal_to_descriptor(wrapper);
            let recv = if from_desc != wrap_desc {
                let casted = alloc_val(IrType::Ref(wrap_desc.clone()), value_types);
                insns.push(Stmt {
                    line: None,
                    insn: IrInsn::CheckCast {
                        dst: casted,
                        value: val,
                        type_desc: wrap_desc,
                    },
                });
                casted
            } else {
                val
            };
            let prim_ty = IrType::from_descriptor(to_desc).unwrap();
            let unboxed = alloc_val(prim_ty, value_types);
            insns.push(Stmt {
                line: None,
                insn: IrInsn::Invoke {
                    dst: Some(unboxed),
                    kind: DexInvokeKind::Virtual,
                    owner: wrapper.to_owned(),
                    name: unbox_method.to_owned(),
                    descriptor: format!("(){to_desc}"),
                    args: vec![recv],
                },
            });
            unboxed
        }
        (false, false) => {
            if to_desc != "Ljava/lang/Object;" {
                let casted = alloc_val(IrType::Ref(to_desc.to_owned()), value_types);
                insns.push(Stmt {
                    line: None,
                    insn: IrInsn::CheckCast {
                        dst: casted,
                        value: val,
                        type_desc: to_desc.to_owned(),
                    },
                });
                casted
            } else {
                val
            }
        }
        (true, true) => {
            use crate::ir::UnOp;
            let op_and_ty = match (from_desc, to_desc) {
                ("B" | "C" | "S" | "I", "J") => Some((UnOp::IntToLong, IrType::Long)),
                ("B" | "C" | "S" | "I", "F") => Some((UnOp::IntToFloat, IrType::Float)),
                ("B" | "C" | "S" | "I", "D") => Some((UnOp::IntToDouble, IrType::Double)),
                ("J", "F") => Some((UnOp::LongToFloat, IrType::Float)),
                ("J", "D") => Some((UnOp::LongToDouble, IrType::Double)),
                ("F", "D") => Some((UnOp::FloatToDouble, IrType::Double)),
                ("J", "I" | "S" | "C" | "B") => Some((UnOp::LongToInt, IrType::Int)),
                ("F", "I" | "S" | "C" | "B") => Some((UnOp::FloatToInt, IrType::Int)),
                ("F", "J") => Some((UnOp::FloatToLong, IrType::Long)),
                ("D", "I" | "S" | "C" | "B") => Some((UnOp::DoubleToInt, IrType::Int)),
                ("D", "J") => Some((UnOp::DoubleToLong, IrType::Long)),
                ("D", "F") => Some((UnOp::DoubleToFloat, IrType::Float)),
                _ => None,
            };
            if let Some((op, dst_ty)) = op_and_ty {
                let converted = alloc_val(dst_ty, value_types);
                insns.push(Stmt {
                    line: None,
                    insn: IrInsn::Unary {
                        dst: converted,
                        op,
                        src: val,
                    },
                });
                converted
            } else {
                val
            }
        }
    }
}

fn is_primitive_desc(d: &str) -> bool {
    matches!(d, "Z" | "B" | "C" | "S" | "I" | "J" | "F" | "D")
}

fn box_info(prim: &str) -> Option<(&'static str, &'static str)> {
    Some(match prim {
        "Z" => ("java/lang/Boolean", "booleanValue"),
        "B" => ("java/lang/Byte", "byteValue"),
        "C" => ("java/lang/Character", "charValue"),
        "S" => ("java/lang/Short", "shortValue"),
        "I" => ("java/lang/Integer", "intValue"),
        "J" => ("java/lang/Long", "longValue"),
        "F" => ("java/lang/Float", "floatValue"),
        "D" => ("java/lang/Double", "doubleValue"),
        _ => return None,
    })
}

fn unbox_info_for_wrapper(desc: &str) -> Option<(&'static str, &'static str, &'static str)> {
    Some(match desc {
        "Ljava/lang/Boolean;" => ("java/lang/Boolean", "booleanValue", "Z"),
        "Ljava/lang/Byte;" => ("java/lang/Byte", "byteValue", "B"),
        "Ljava/lang/Character;" => ("java/lang/Character", "charValue", "C"),
        "Ljava/lang/Short;" => ("java/lang/Short", "shortValue", "S"),
        "Ljava/lang/Integer;" => ("java/lang/Integer", "intValue", "I"),
        "Ljava/lang/Long;" => ("java/lang/Long", "longValue", "J"),
        "Ljava/lang/Float;" => ("java/lang/Float", "floatValue", "F"),
        "Ljava/lang/Double;" => ("java/lang/Double", "doubleValue", "D"),
        _ => return None,
    })
}

/// Widen or bridge cross-class `private` accesses (nestmates & synthetic lambdas) and normalize `InvokeKind`.
///
/// If a cross-class `private` non-`<init>` instance method shares `(name, descriptor)` with another
/// class in the program (which could be a subclass defining an unrelated method of the same signature),
/// keep it `private`, generate a `$r8x$nest$` static bridge on the owner, and rewrite cross-class calls
/// to call the static bridge so virtual dispatch never hijacks private semantics.
fn widen_cross_class_private_accesses(
    program: &mut IrProgram,
    lambda_targets: &FxHashSet<(String, String, String)>,
) {
    let mut private_fields: FxHashSet<(&str, &str, &str)> = FxHashSet::default();
    let mut private_methods: FxHashSet<(&str, &str, &str)> = FxHashSet::default();
    for cls in &program.classes {
        for f in &cls.fields {
            if (f.access_flags & ACC_PRIVATE) != 0 {
                private_fields.insert((cls.name.as_str(), f.name.as_str(), f.descriptor.as_str()));
            }
        }
        for m in &cls.methods {
            if (m.access_flags & ACC_PRIVATE) != 0 {
                private_methods.insert((cls.name.as_str(), m.name.as_str(), m.descriptor.as_str()));
            }
        }
    }

    let (sig_counts, fields_to_widen, mut methods_to_widen) = program
        .classes
        .par_iter()
        .fold(
            || {
                (
                    FxHashMap::<(String, String), usize>::default(),
                    FxHashSet::<(String, String, String)>::default(),
                    FxHashSet::<(String, String, String)>::default(),
                )
            },
            |(mut sc, mut fw, mut mw), cls| {
                for m in &cls.methods {
                    if m.name != "<init>"
                        && m.name != "<clinit>"
                        && (m.access_flags & ACC_STATIC) == 0
                    {
                        *sc.entry((m.name.clone(), m.descriptor.clone()))
                            .or_insert(0) += 1;
                    }
                    for b in &m.blocks {
                        for stmt in &b.insns {
                            match &stmt.insn {
                                IrInsn::GetField {
                                    owner,
                                    name,
                                    descriptor,
                                    ..
                                }
                                | IrInsn::PutField {
                                    owner,
                                    name,
                                    descriptor,
                                    ..
                                }
                                | IrInsn::GetStatic {
                                    owner,
                                    name,
                                    descriptor,
                                    ..
                                }
                                | IrInsn::PutStatic {
                                    owner,
                                    name,
                                    descriptor,
                                    ..
                                } if owner != &cls.name
                                    && private_fields.contains(&(
                                        owner.as_str(),
                                        name.as_str(),
                                        descriptor.as_str(),
                                    )) =>
                                {
                                    fw.insert((owner.clone(), name.clone(), descriptor.clone()));
                                }
                                IrInsn::Invoke {
                                    owner,
                                    name,
                                    descriptor,
                                    ..
                                } if owner != &cls.name
                                    && private_methods.contains(&(
                                        owner.as_str(),
                                        name.as_str(),
                                        descriptor.as_str(),
                                    )) =>
                                {
                                    mw.insert((owner.clone(), name.clone(), descriptor.clone()));
                                }
                                _ => {}
                            }
                        }
                    }
                }
                (sc, fw, mw)
            },
        )
        .reduce(
            || (FxHashMap::default(), FxHashSet::default(), FxHashSet::default()),
            |(mut sc1, mut fw1, mut mw1), (sc2, fw2, mw2)| {
                for (k, v) in sc2 {
                    *sc1.entry(k).or_insert(0) += v;
                }
                fw1.extend(fw2);
                mw1.extend(mw2);
                (sc1, fw1, mw1)
            },
        );
    methods_to_widen.extend(lambda_targets.iter().cloned());

    let mut widened_instance_methods: FxHashMap<String, FxHashMap<String, FxHashSet<String>>> =
        FxHashMap::default();
    let mut bridges: FxHashMap<String, FxHashMap<String, Vec<(String, String, String)>>> =
        FxHashMap::default();
    let mut interface_classes: FxHashSet<String> = FxHashSet::default();

    for cls in &mut program.classes {
        if (cls.access_flags & 0x0200) != 0 {
            interface_classes.insert(cls.name.clone());
        }
        if !fields_to_widen.is_empty() {
            for f in &mut cls.fields {
                if (f.access_flags & ACC_PRIVATE) != 0 {
                    let key = (cls.name.clone(), f.name.clone(), f.descriptor.clone());
                    if fields_to_widen.contains(&key) {
                        f.access_flags &= !ACC_PRIVATE;
                    }
                }
            }
        }

        let owner_internal = cls.name.clone();
        let owner_desc = class_internal_to_descriptor(&owner_internal);
        let mut nest_seq = 0usize;
        let mut new_bridges = Vec::new();

        for m in &mut cls.methods {
            if (m.access_flags & ACC_PRIVATE) == 0 {
                continue;
            }
            let key = (owner_internal.clone(), m.name.clone(), m.descriptor.clone());
            if methods_to_widen.contains(&key) {
                let is_static = (m.access_flags & ACC_STATIC) != 0;
                let has_collision = !is_static
                    && m.name != "<init>"
                    && sig_counts
                        .get(&(m.name.clone(), m.descriptor.clone()))
                        .copied()
                        .unwrap_or(0)
                        > 1;
                if has_collision {
                    let bridge_name = format!("$r8x$nest${}${nest_seq}", m.name);
                    nest_seq += 1;
                    let (bridge_method, bridge_desc) = build_nest_bridge(
                        &owner_internal,
                        &owner_desc,
                        (cls.access_flags & ACC_INTERFACE) != 0,
                        m,
                        &bridge_name,
                    );
                    bridges
                        .entry(owner_internal.clone())
                        .or_default()
                        .entry(m.name.clone())
                        .or_default()
                        .push((m.descriptor.clone(), bridge_name, bridge_desc));
                    new_bridges.push(bridge_method);
                } else {
                    m.access_flags &= !ACC_PRIVATE;
                    if (cls.access_flags & ACC_INTERFACE) != 0 {
                        m.access_flags |= ACC_PUBLIC;
                    }
                    if !is_static {
                        widened_instance_methods
                            .entry(owner_internal.clone())
                            .or_default()
                            .entry(m.name.clone())
                            .or_default()
                            .insert(m.descriptor.clone());
                    }
                }
            }
        }
        cls.methods.extend(new_bridges);
    }

    // Borrowed lookup table `(owner -> name -> [(desc, access_flags)])` avoids cloning 3 Strings per Invoke.
    let mut method_flags: FxHashMap<String, FxHashMap<String, Vec<(String, u16)>>> =
        FxHashMap::with_capacity_and_hasher(program.classes.len(), Default::default());
    for cls in &program.classes {
        let mut by_name: FxHashMap<String, Vec<(String, u16)>> = FxHashMap::default();
        for m in &cls.methods {
            if m.name != "<init>" && m.name != "<clinit>" {
                by_name
                    .entry(m.name.clone())
                    .or_default()
                    .push((m.descriptor.clone(), m.access_flags));
            }
        }
        if !by_name.is_empty() {
            method_flags.insert(cls.name.clone(), by_name);
        }
    }

    program.classes.par_iter_mut().for_each(|cls| {
        let cur_class = cls.name.as_str();
        for m in &mut cls.methods {
            for b in &mut m.blocks {
                for stmt in &mut b.insns {
                    if let IrInsn::Invoke {
                        kind,
                        owner,
                        name,
                        descriptor,
                        ..
                    } = &mut stmt.insn
                    {
                        if name == "<init>" || name == "<clinit>" {
                            continue;
                        }
                        if owner.as_str() != cur_class
                            && !bridges.is_empty()
                            && let Some((bridge_name, bridge_desc)) = bridges
                                .get(owner.as_str())
                                .and_then(|bn| bn.get(name.as_str()))
                                .and_then(|list| {
                                    list.iter()
                                        .find(|(d, _, _)| d == descriptor)
                                        .map(|(_, bn, bd)| (bn, bd))
                                })
                        {
                            *kind = DexInvokeKind::Static;
                            *name = bridge_name.clone();
                            *descriptor = bridge_desc.clone();
                            continue;
                        }
                        if let Some(&flags) = method_flags
                            .get(owner.as_str())
                            .and_then(|bn| bn.get(name.as_str()))
                            .and_then(|list| {
                                list.iter().find(|(d, _)| d == descriptor).map(|(_, f)| f)
                            })
                        {
                            let is_widened_inst = !widened_instance_methods.is_empty()
                                && widened_instance_methods
                                    .get(owner.as_str())
                                    .and_then(|bn| bn.get(name.as_str()))
                                    .is_some_and(|set| set.contains(descriptor.as_str()));
                            if (flags & ACC_STATIC) != 0 {
                                *kind = DexInvokeKind::Static;
                            } else if (flags & ACC_PRIVATE) != 0 {
                                *kind = DexInvokeKind::Direct;
                            } else if *kind == DexInvokeKind::Direct || is_widened_inst {
                                *kind = if interface_classes.contains(owner.as_str()) {
                                    DexInvokeKind::Interface
                                } else {
                                    DexInvokeKind::Virtual
                                };
                            }
                        }
                    }
                }
            }
        }
    });
}

fn build_nest_bridge(
    owner_internal: &str,
    owner_desc: &str,
    owner_is_interface: bool,
    target: &IrMethod,
    bridge_name: &str,
) -> (IrMethod, String) {
    let (params, ret) = parse_method_descriptor(&target.descriptor).unwrap();
    let bridge_desc = format!("({owner_desc}{}){ret}", params.concat());

    let mut value_types = Vec::new();
    let mut insns = Vec::new();
    let mut args = Vec::with_capacity(1 + params.len());

    let recv = alloc_val(IrType::Ref(owner_desc.to_owned()), &mut value_types);
    insns.push(Stmt {
        line: None,
        insn: IrInsn::Param {
            dst: recv,
            slot_offset: 0,
            ty: IrType::Ref(owner_desc.to_owned()),
        },
    });
    args.push(recv);

    let mut slot = 1u16;
    for pdesc in &params {
        let ty = IrType::from_descriptor(pdesc).unwrap();
        let wide = ty.is_wide();
        let pid = alloc_val(ty.clone(), &mut value_types);
        insns.push(Stmt {
            line: None,
            insn: IrInsn::Param {
                dst: pid,
                slot_offset: slot,
                ty,
            },
        });
        args.push(pid);
        slot += if wide { 2 } else { 1 };
    }

    let dst = IrType::from_descriptor(ret).map(|ty| alloc_val(ty, &mut value_types));
    insns.push(Stmt {
        line: None,
        insn: IrInsn::Invoke {
            dst,
            kind: DexInvokeKind::Direct,
            owner: owner_internal.to_owned(),
            name: target.name.clone(),
            descriptor: target.descriptor.clone(),
            args,
        },
    });

    let method = IrMethod {
        access_flags: (if owner_is_interface { ACC_PUBLIC } else { 0 }) | ACC_STATIC | ACC_SYNTHETIC,
        name: bridge_name.to_owned(),
        descriptor: bridge_desc.clone(),
        exceptions: target.exceptions.clone(),
        signature: None,
        annotations: Vec::new(),
        annotation_default: None,
        parameter_annotations: Vec::new(),
        keep_flags: KeepFlags::REACHABLE | KeepFlags::SYNTHESIZED,
        mapped_lines: Vec::new(),
        blocks: vec![BasicBlock {
            id: BlockId(0),
            insns,
            terminator: Terminator::Return(dst, None),
            catch_handlers: Vec::new(),
        }],
        value_types,
        ins_size: slot,
    };
    (method, bridge_desc)
}

fn alloc_val(ty: IrType, value_types: &mut Vec<IrType>) -> ValueId {
    let id = ValueId(value_types.len() as u32);
    value_types.push(ty);
    id
}

/// Desugar Java 8+ interface default, static (non-`<clinit>`), and private methods into
/// `<I>$-CC` companion classes and concrete forwarding methods when `min_sdk < 24`.
fn desugar_interface_methods(program: &mut IrProgram, ext: &ExternalHierarchy) -> Result<()> {
    use std::collections::VecDeque;

    let mut existing_names: FxHashSet<String> =
        program.classes.iter().map(|c| c.name.clone()).collect();
    let iface_ancestors_map: FxHashMap<String, Vec<String>> = program
        .classes
        .iter()
        .filter(|c| (c.access_flags & ACC_INTERFACE) != 0)
        .map(|c| (c.name.clone(), c.interfaces.clone()))
        .collect();

    // (iface_internal, orig_name, orig_desc) -> (companion_cls, companion_method, companion_desc, orig_flags, abs_keep_flags)
    let mut static_redirects: FxHashMap<(String, String, String), (String, String, String)> =
        FxHashMap::default();
    let mut private_redirects: FxHashMap<(String, String, String), (String, String, String)> =
        FxHashMap::default();
    let mut default_redirects: FxHashMap<
        (String, String, String),
        (String, String, String, KeepFlags),
    > = FxHashMap::default();
    let mut companion_classes: Vec<IrClass> = Vec::new();
    // Interfaces with `<clinit>` whose methods moved to `I$-CC`: `iface_name -> (cc_name, field_name)`.
    let mut clinit_ifaces: FxHashMap<String, (String, String)> = FxHashMap::default();
    let mut default_clinit_ifaces: FxHashSet<String> = FxHashSet::default();

    for cls in &mut program.classes {
        if (cls.access_flags & ACC_INTERFACE) == 0 {
            continue;
        }
        let has_concrete_non_clinit = cls
            .methods
            .iter()
            .any(|m| (m.access_flags & ACC_ABSTRACT) == 0 && m.name != "<clinit>");
        if !has_concrete_non_clinit {
            continue;
        }
        let has_clinit = cls
            .methods
            .iter()
            .any(|m| m.name == "<clinit>" && !m.blocks.is_empty());

        let mut cc_name = format!("{}$-CC", cls.name);
        if existing_names.contains(&cc_name) {
            let mut seq = 0usize;
            cc_name = loop {
                let cand = format!("{}$-CC${seq}", cls.name);
                seq += 1;
                if !existing_names.contains(&cand) {
                    break cand;
                }
            };
        }
        existing_names.insert(cc_name.clone());

        let iface_desc = class_internal_to_descriptor(&cls.name);
        let mut cc_methods: Vec<IrMethod> = Vec::new();
        let mut cc_fields: Vec<IrField> = Vec::new();
        let mut used_cc_sigs: FxHashSet<(String, String)> = FxHashSet::default();
        let mut kept_iface_methods: Vec<IrMethod> = Vec::with_capacity(cls.methods.len());
        let mut moved_any_default = false;

        for mut m in std::mem::take(&mut cls.methods) {
            if m.name == "<clinit>" || (m.access_flags & ACC_ABSTRACT) != 0 {
                kept_iface_methods.push(m);
                continue;
            }
            let is_static = (m.access_flags & ACC_STATIC) != 0;
            let is_private = (m.access_flags & ACC_PRIVATE) != 0;
            let orig_name = m.name.clone();
            let orig_desc = m.descriptor.clone();
            let orig_keep = m.keep_flags;

            if is_static {
                let base_name = if is_private {
                    format!("$private${orig_name}")
                } else {
                    orig_name.clone()
                };
                let mut new_name = base_name.clone();
                let mut seq = 0usize;
                while !used_cc_sigs.insert((new_name.clone(), orig_desc.clone())) {
                    new_name = format!("{base_name}${seq}");
                    seq += 1;
                }
                static_redirects.insert(
                    (cls.name.clone(), orig_name, orig_desc.clone()),
                    (cc_name.clone(), new_name.clone(), orig_desc.clone()),
                );
                m.name = new_name;
                m.access_flags = ACC_PUBLIC | ACC_STATIC | if is_private { ACC_SYNTHETIC } else { 0 };
                m.keep_flags = KeepFlags::REACHABLE
                    | (orig_keep & (KeepFlags::KEPT_ROOT | KeepFlags::ART_METHOD_FLAGS));
                cc_methods.push(m);
            } else {
                let Some((params, ret)) = parse_method_descriptor(&orig_desc) else {
                    kept_iface_methods.push(m);
                    continue;
                };
                let new_desc = format!("({iface_desc}{}){ret}", params.concat());
                let prefix = if is_private { "$private$" } else { "$default$" };
                let base_name = format!("{prefix}{orig_name}");
                let mut new_name = base_name.clone();
                let mut seq = 0usize;
                while !used_cc_sigs.insert((new_name.clone(), new_desc.clone())) {
                    new_name = format!("{base_name}${seq}");
                    seq += 1;
                }

                if is_private {
                    private_redirects.insert(
                        (cls.name.clone(), orig_name, orig_desc),
                        (cc_name.clone(), new_name.clone(), new_desc.clone()),
                    );
                } else {
                    moved_any_default = true;
                    default_redirects.insert(
                        (cls.name.clone(), orig_name.clone(), orig_desc.clone()),
                        (cc_name.clone(), new_name.clone(), new_desc.clone(), orig_keep),
                    );
                    kept_iface_methods.push(IrMethod {
                        access_flags: ACC_PUBLIC | ACC_ABSTRACT,
                        name: orig_name,
                        descriptor: orig_desc,
                        exceptions: m.exceptions.clone(),
                        signature: m.signature.clone(),
                        annotations: m.annotations.clone(),
                        annotation_default: m.annotation_default.clone(),
                        parameter_annotations: m.parameter_annotations.clone(),
                        keep_flags: orig_keep,
                        mapped_lines: Vec::new(),
                        blocks: Vec::new(),
                        value_types: Vec::new(),
                        ins_size: m.ins_size,
                    });
                }

                m.access_flags = ACC_PUBLIC | ACC_STATIC | ACC_SYNTHETIC;
                m.name = new_name;
                m.descriptor = new_desc;
                m.signature = None;
                m.keep_flags = KeepFlags::REACHABLE
                    | (orig_keep & (KeepFlags::KEPT_ROOT | KeepFlags::ART_METHOD_FLAGS));
                cc_methods.push(m);
            }
        }

        cls.methods = kept_iface_methods;
        if !cc_methods.is_empty() {
            if has_clinit {
                // Preserve JVMS §5.5 `I.<clinit>()` trigger when static/default methods move to `I$-CC`.
                let mut trigger_field = "$r8x$clinit".to_owned();
                let mut fseq = 0usize;
                while cls.fields.iter().any(|f| f.name == trigger_field) {
                    trigger_field = format!("$r8x$clinit${fseq}");
                    fseq += 1;
                }
                cls.fields.push(IrField {
                    access_flags: ACC_PUBLIC | ACC_STATIC | ACC_FINAL | ACC_SYNTHETIC,
                    name: trigger_field.clone(),
                    descriptor: "I".to_owned(),
                    signature: None,
                    constant_value: None,
                    annotations: Vec::new(),
                    keep_flags: KeepFlags::REACHABLE,
                });
                cc_fields.push(IrField {
                    access_flags: ACC_PUBLIC | ACC_STATIC | ACC_FINAL | ACC_SYNTHETIC,
                    name: trigger_field.clone(),
                    descriptor: "I".to_owned(),
                    signature: None,
                    constant_value: None,
                    annotations: Vec::new(),
                    keep_flags: KeepFlags::REACHABLE,
                });
                // `I$-CC.<clinit>()` reads `I.$r8x$clinit` (triggering `I.<clinit>()`) and stores into
                // `I$-CC.$r8x$clinit` so `I$-CC.<clinit>` is not empty/trivial.
                let mut vt = Vec::new();
                let tmp = alloc_val(IrType::Int, &mut vt);
                cc_methods.push(IrMethod {
                    access_flags: ACC_STATIC | ACC_SYNTHETIC,
                    name: "<clinit>".to_owned(),
                    descriptor: "()V".to_owned(),
                    exceptions: Vec::new(),
                    signature: None,
                    annotations: Vec::new(),
                    annotation_default: None,
                    parameter_annotations: Vec::new(),
                    keep_flags: KeepFlags::REACHABLE,
                    mapped_lines: Vec::new(),
                    blocks: vec![BasicBlock {
                        id: BlockId(0),
                        insns: vec![
                            Stmt {
                                line: None,
                                insn: IrInsn::GetStatic {
                                    dst: tmp,
                                    owner: cls.name.clone(),
                                    name: trigger_field.clone(),
                                    descriptor: "I".to_owned(),
                                    kind: RegKind::Prim32,
                                },
                            },
                            Stmt {
                                line: None,
                                insn: IrInsn::PutStatic {
                                    src: tmp,
                                    owner: cc_name.clone(),
                                    name: trigger_field.clone(),
                                    descriptor: "I".to_owned(),
                                    kind: RegKind::Prim32,
                                },
                            },
                        ],
                        terminator: Terminator::Return(None, None),
                        catch_handlers: Vec::new(),
                    }],
                    value_types: vt,
                    ins_size: 0,
                });
                clinit_ifaces.insert(cls.name.clone(), (cc_name.clone(), trigger_field));
                if moved_any_default {
                    default_clinit_ifaces.insert(cls.name.clone());
                }
            }
            companion_classes.push(IrClass {
                access_flags: ACC_PUBLIC | ACC_FINAL | ACC_SYNTHETIC,
                name: cc_name,
                super_name: Some("java/lang/Object".to_owned()),
                interfaces: Vec::new(),
                source_file: cls.source_file.clone(),
                signature: None,
                nest_host: None,
                nest_members: Vec::new(),
                enclosing_method: None,
                inner_classes: Vec::new(),
                annotations: Vec::new(),
                keep_flags: cls.keep_flags | KeepFlags::REACHABLE | KeepFlags::SYNTHESIZED,
                fields: cc_fields,
                methods: cc_methods,
            });
        }
    }

    if companion_classes.is_empty() {
        return Ok(());
    }

    // Build class info snapshot for `resolve_super_default` so `super.m()` targeting an abstract
    // superclass `Mid implements I` resolves to `I$-CC.$default$m` when no concrete superclass defines `m`.
    let class_super_snapshot: FxHashMap<
        String,
        (bool, Option<String>, Vec<String>, FxHashSet<(String, String)>),
    > = program
        .classes
        .iter()
        .map(|c| {
            let is_iface = (c.access_flags & ACC_INTERFACE) != 0;
            let concrete_methods: FxHashSet<(String, String)> = c
                .methods
                .iter()
                .filter(|m| (m.access_flags & (ACC_ABSTRACT | ACC_STATIC | ACC_PRIVATE)) == 0)
                .map(|m| (m.name.clone(), m.descriptor.clone()))
                .collect();
            (
                c.name.clone(),
                (is_iface, c.super_name.clone(), c.interfaces.clone(), concrete_methods),
            )
        })
        .collect();

    // Rewrite `Invoke` sites targeting moved static / private / `super.` interface methods
    // across existing classes and moved companion class method bodies.
    let resolve_super_default = |start_owner: &str, name: &str, desc: &str| {
        let mut q: VecDeque<&str> = VecDeque::new();
        if let Some((is_iface, _, _, _)) = class_super_snapshot.get(start_owner) {
            if *is_iface {
                q.push_back(start_owner);
            } else {
                // Walk superclass chain from `start_owner`: if any superclass declares a concrete
                // method `(name, desc)`, keep the normal `invoke-super`; otherwise search their
                // implemented interfaces for a desugared default method.
                let mut cur = Some(start_owner);
                let mut seen_cls: FxHashSet<&str> = FxHashSet::default();
                let sig = (name.to_owned(), desc.to_owned());
                while let Some(cname) = cur {
                    if !seen_cls.insert(cname) {
                        break;
                    }
                    if let Some((_, sup_opt, ifaces, concrete)) = class_super_snapshot.get(cname) {
                        if concrete.contains(&sig) {
                            return None;
                        }
                        for iface in ifaces {
                            q.push_back(iface.as_str());
                        }
                        cur = sup_opt.as_deref();
                    } else if let Some(info) = ext.classes.get(cname) {
                        if let Some(&mf) = info.methods.get(&sig)
                            && (mf & (ACC_ABSTRACT | ACC_STATIC | ACC_PRIVATE)) == 0
                        {
                            return None;
                        }
                        for iface in &info.interfaces {
                            q.push_back(iface.as_str());
                        }
                        cur = info.super_name.as_deref();
                    } else {
                        break;
                    }
                }
            }
        } else {
            q.push_back(start_owner);
        }

        let mut seen: FxHashSet<&str> = FxHashSet::default();
        while let Some(iface) = q.pop_front() {
            if !seen.insert(iface) {
                continue;
            }
            if let Some((cc, cn, cd, _)) =
                default_redirects.get(&(iface.to_owned(), name.to_owned(), desc.to_owned()))
            {
                return Some((cc.clone(), cn.clone(), cd.clone()));
            }
            if let Some(parents) = iface_ancestors_map.get(iface) {
                for p in parents {
                    q.push_back(p.as_str());
                }
            }
        }
        None
    };

    for cls in program.classes.iter_mut().chain(companion_classes.iter_mut()) {
        for m in &mut cls.methods {
            for blk in &mut m.blocks {
                for stmt in &mut blk.insns {
                    let IrInsn::Invoke {
                        kind,
                        owner,
                        name,
                        descriptor,
                        ..
                    } = &mut stmt.insn
                    else {
                        continue;
                    };
                    let key = (owner.clone(), name.clone(), descriptor.clone());
                    if *kind == DexInvokeKind::Static
                        && let Some((cc, cn, cd)) = static_redirects.get(&key)
                    {
                        *owner = cc.clone();
                        *name = cn.clone();
                        *descriptor = cd.clone();
                    } else if let Some((cc, cn, cd)) = private_redirects.get(&key) {
                        *kind = DexInvokeKind::Static;
                        *owner = cc.clone();
                        *name = cn.clone();
                        *descriptor = cd.clone();
                    } else if *kind == DexInvokeKind::Super
                        && let Some((cc, cn, cd)) = resolve_super_default(owner, name, descriptor)
                    {
                        *kind = DexInvokeKind::Static;
                        *owner = cc;
                        *name = cn;
                        *descriptor = cd;
                    }
                }
            }
        }
    }

    // Synthesize forwarding virtual methods on concrete classes inheriting desugared default
    // methods without a concrete superclass/self implementation.
    if !default_redirects.is_empty() {
        let cls_map: FxHashMap<String, usize> = program
            .classes
            .iter()
            .enumerate()
            .map(|(i, c)| (c.name.clone(), i))
            .collect();

        // Group default methods by `(name, descriptor) -> Vec<(declaring_iface, cc_cls, cc_meth, cc_desc, keep)>`.
        let mut default_by_sig: FxHashMap<(String, String), Vec<(String, String, String, String, KeepFlags)>> =
            FxHashMap::default();
        for ((iface, mname, mdesc), (cc, cn, cd, kf)) in &default_redirects {
            default_by_sig
                .entry((mname.clone(), mdesc.clone()))
                .or_default()
                .push((iface.clone(), cc.clone(), cn.clone(), cd.clone(), *kf));
        }

        // Order classes by superclass chain depth so superclasses get forwarding methods before subclasses.
        let mut order: Vec<(usize, usize)> = (0..program.classes.len())
            .map(|ci| {
                let mut depth = 0usize;
                let mut cur = program.classes[ci].super_name.as_deref();
                let mut seen: FxHashSet<&str> = FxHashSet::default();
                while let Some(s) = cur {
                    if !seen.insert(s) {
                        break;
                    }
                    depth += 1;
                    cur = cls_map
                        .get(s)
                        .and_then(|&si| program.classes[si].super_name.as_deref());
                }
                (depth, ci)
            })
            .collect();
        order.sort_unstable();

        for (_, ci) in order {
            if (program.classes[ci].access_flags & (ACC_INTERFACE | ACC_ABSTRACT)) != 0 {
                continue;
            }
            // Collect all transitive superinterfaces of `ci`.
            let mut super_ifaces: FxHashSet<String> = FxHashSet::default();
            let mut q: VecDeque<String> = VecDeque::new();
            let mut cur_sup = Some(program.classes[ci].name.clone());
            let mut seen_cls: FxHashSet<String> = FxHashSet::default();
            while let Some(cname) = cur_sup {
                if !seen_cls.insert(cname.clone()) {
                    break;
                }
                if let Some(&pi) = cls_map.get(&cname) {
                    for iface in &program.classes[pi].interfaces {
                        q.push_back(iface.clone());
                    }
                    cur_sup = program.classes[pi].super_name.clone();
                } else if let Some(info) = ext.classes.get(&cname) {
                    for iface in &info.interfaces {
                        q.push_back(iface.clone());
                    }
                    cur_sup = info.super_name.clone();
                } else {
                    break;
                }
            }
            while let Some(iface) = q.pop_front() {
                if !super_ifaces.insert(iface.clone()) {
                    continue;
                }
                if let Some(&ii) = cls_map.get(&iface) {
                    for p in &program.classes[ii].interfaces {
                        q.push_back(p.clone());
                    }
                } else if let Some(info) = ext.classes.get(&iface) {
                    for p in &info.interfaces {
                        q.push_back(p.clone());
                    }
                }
            }

            let mut to_add: Vec<IrMethod> = Vec::new();
            let self_name = program.classes[ci].name.clone();
            let mut candidate_sigs: Vec<&(String, String)> = default_by_sig.keys().collect();
            candidate_sigs.sort_unstable();

            for sig @ (mname, mdesc) in candidate_sigs {
                let entries = &default_by_sig[sig];
                let matching: Vec<&(String, String, String, String, KeepFlags)> = entries
                    .iter()
                    .filter(|(iface, ..)| super_ifaces.contains(iface))
                    .collect();
                if matching.is_empty() {
                    continue;
                }
                // Skip if `ci` or any superclass already provides a concrete method for `sig`.
                let mut has_concrete_super_or_self = false;
                let mut cur_c = Some(self_name.clone());
                let mut seen_c: FxHashSet<String> = FxHashSet::default();
                while let Some(cname) = cur_c {
                    if !seen_c.insert(cname.clone()) {
                        break;
                    }
                    if let Some(&pci) = cls_map.get(&cname) {
                        let pcls = &program.classes[pci];
                        if pcls.methods.iter().any(|pm| {
                            pm.name == *mname
                                && pm.descriptor == *mdesc
                                && (pm.access_flags & (ACC_STATIC | ACC_PRIVATE | ACC_ABSTRACT))
                                    == 0
                        }) {
                            has_concrete_super_or_self = true;
                            break;
                        }
                        cur_c = pcls.super_name.clone();
                    } else if let Some(info) = ext.classes.get(&cname) {
                        if let Some(&mf) = info.methods.get(&(mname.clone(), mdesc.clone()))
                            && (mf & (ACC_STATIC | ACC_PRIVATE | ACC_ABSTRACT)) == 0
                        {
                            has_concrete_super_or_self = true;
                            break;
                        }
                        cur_c = info.super_name.clone();
                    } else {
                        break;
                    }
                }
                if has_concrete_super_or_self {
                    continue;
                }

                // Pick most-specific matching interface (not a strict superinterface of another match).
                let is_super_of = |anc: &str, desc: &str| -> bool {
                    let mut qq = VecDeque::from([desc]);
                    let mut ss: FxHashSet<&str> = FxHashSet::default();
                    while let Some(x) = qq.pop_front() {
                        if !ss.insert(x) {
                            continue;
                        }
                        if x != desc && x == anc {
                            return true;
                        }
                        if let Some(ps) = iface_ancestors_map.get(x) {
                            for p in ps {
                                qq.push_back(p.as_str());
                            }
                        }
                    }
                    false
                };
                let chosen = matching
                    .iter()
                    .find(|(cand_i, ..)| {
                        !matching
                            .iter()
                            .any(|(other_i, ..)| other_i != cand_i && is_super_of(cand_i, other_i))
                    })
                    .copied()
                    .unwrap_or(matching[0]);

                let (_, cc_cls, cc_meth, cc_desc, abs_keep) = chosen;
                to_add.push(build_default_forwarding_method(
                    &self_name,
                    mname,
                    mdesc,
                    cc_cls,
                    cc_meth,
                    cc_desc,
                    *abs_keep | KeepFlags::REACHABLE,
                )?);
            }
            program.classes[ci].methods.extend(to_add);

            // JVMS §5.5: initializing a concrete class that implements an interface with default
            // methods must trigger `I.<clinit>()`. Since `I`'s default methods became abstract,
            // inject a read of `I$-CC.$r8x$clinit` at the start of `ci.<clinit>()`.
            if !default_clinit_ifaces.is_empty() {
                let mut triggers: Vec<(String, String)> = super_ifaces
                    .iter()
                    .filter(|iface| default_clinit_ifaces.contains(*iface))
                    .filter_map(|iface| clinit_ifaces.get(iface).cloned())
                    .collect();
                triggers.sort_unstable();
                triggers.dedup();
                if !triggers.is_empty() {
                    let cls = &mut program.classes[ci];
                    if let Some(clinit) = cls
                        .methods
                        .iter_mut()
                        .find(|m| m.name == "<clinit>" && !m.blocks.is_empty())
                    {
                        let mut prefix = Vec::with_capacity(triggers.len());
                        for (cc, tf) in triggers {
                            let tmp = alloc_val(IrType::Int, &mut clinit.value_types);
                            prefix.push(Stmt {
                                line: None,
                                insn: IrInsn::GetStatic {
                                    dst: tmp,
                                    owner: cc,
                                    name: tf,
                                    descriptor: "I".to_owned(),
                                    kind: RegKind::Prim32,
                                },
                            });
                        }
                        let old = std::mem::take(&mut clinit.blocks[0].insns);
                        prefix.extend(old);
                        clinit.blocks[0].insns = prefix;
                    } else {
                        let mut vt = Vec::new();
                        let mut insns = Vec::with_capacity(triggers.len());
                        for (cc, tf) in triggers {
                            let tmp = alloc_val(IrType::Int, &mut vt);
                            insns.push(Stmt {
                                line: None,
                                insn: IrInsn::GetStatic {
                                    dst: tmp,
                                    owner: cc,
                                    name: tf,
                                    descriptor: "I".to_owned(),
                                    kind: RegKind::Prim32,
                                },
                            });
                        }
                        cls.methods.push(IrMethod {
                            access_flags: ACC_STATIC | ACC_SYNTHETIC,
                            name: "<clinit>".to_owned(),
                            descriptor: "()V".to_owned(),
                            exceptions: Vec::new(),
                            signature: None,
                            annotations: Vec::new(),
                            annotation_default: None,
                            parameter_annotations: Vec::new(),
                            keep_flags: KeepFlags::REACHABLE,
                            mapped_lines: Vec::new(),
                            blocks: vec![BasicBlock {
                                id: BlockId(0),
                                insns,
                                terminator: Terminator::Return(None, None),
                                catch_handlers: Vec::new(),
                            }],
                            value_types: vt,
                            ins_size: 0,
                        });
                    }
                }
            }
        }
    }

    program.classes.extend(companion_classes);
    Ok(())
}

fn build_default_forwarding_method(
    owner_internal: &str,
    method_name: &str,
    method_desc: &str,
    cc_owner: &str,
    cc_method: &str,
    cc_desc: &str,
    keep_flags: KeepFlags,
) -> Result<IrMethod> {
    let (params, ret) = parse_method_descriptor(method_desc)
        .ok_or_else(|| anyhow::anyhow!("invalid default method descriptor {method_desc}"))?;
    let owner_desc = class_internal_to_descriptor(owner_internal);
    let mut value_types = Vec::new();
    let mut insns = Vec::new();
    let mut args = Vec::with_capacity(1 + params.len());

    let this_v = alloc_val(IrType::Ref(owner_desc.clone()), &mut value_types);
    insns.push(Stmt {
        line: None,
        insn: IrInsn::Param {
            dst: this_v,
            slot_offset: 0,
            ty: IrType::Ref(owner_desc),
        },
    });
    args.push(this_v);

    let mut slot = 1u16;
    for pdesc in params {
        let ty = IrType::from_descriptor(pdesc)
            .ok_or_else(|| anyhow::anyhow!("invalid param desc {pdesc}"))?;
        let wide = ty.is_wide();
        let pv = alloc_val(ty.clone(), &mut value_types);
        insns.push(Stmt {
            line: None,
            insn: IrInsn::Param {
                dst: pv,
                slot_offset: slot,
                ty,
            },
        });
        args.push(pv);
        slot += if wide { 2 } else { 1 };
    }

    let dst = IrType::from_descriptor(ret).map(|ty| alloc_val(ty, &mut value_types));
    insns.push(Stmt {
        line: None,
        insn: IrInsn::Invoke {
            dst,
            kind: DexInvokeKind::Static,
            owner: cc_owner.to_owned(),
            name: cc_method.to_owned(),
            descriptor: cc_desc.to_owned(),
            args,
        },
    });

    Ok(IrMethod {
        access_flags: ACC_PUBLIC | ACC_SYNTHETIC,
        name: method_name.to_owned(),
        descriptor: method_desc.to_owned(),
        exceptions: Vec::new(),
        signature: None,
        annotations: Vec::new(),
        annotation_default: None,
        parameter_annotations: Vec::new(),
        keep_flags: keep_flags | KeepFlags::SYNTHESIZED,
        mapped_lines: Vec::new(),
        blocks: vec![BasicBlock {
            id: BlockId(0),
            insns,
            terminator: Terminator::Return(dst, None),
            catch_handlers: Vec::new(),
        }],
        value_types,
        ins_size: slot,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_same_class_private_virtual_call_and_widens_cross_class() {
        let cls_a = IrClass {
            access_flags: ACC_PUBLIC,
            name: "test/A".to_owned(),
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: Vec::new(),
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            fields: Vec::new(),
            methods: vec![
                IrMethod {
                    access_flags: ACC_PRIVATE,
                    name: "sameClassPriv".to_owned(),
                    descriptor: "()V".to_owned(),
                    exceptions: Vec::new(),
                    signature: None,
                    annotations: Vec::new(),
                    annotation_default: None,
                    parameter_annotations: Vec::new(),
                    keep_flags: KeepFlags::REACHABLE,
                    mapped_lines: Vec::new(),
                    blocks: Vec::new(),
                    value_types: Vec::new(),
                    ins_size: 1,
                },
                IrMethod {
                    access_flags: ACC_PRIVATE,
                    name: "crossClassPriv".to_owned(),
                    descriptor: "()V".to_owned(),
                    exceptions: Vec::new(),
                    signature: None,
                    annotations: Vec::new(),
                    annotation_default: None,
                    parameter_annotations: Vec::new(),
                    keep_flags: KeepFlags::REACHABLE,
                    mapped_lines: Vec::new(),
                    blocks: Vec::new(),
                    value_types: Vec::new(),
                    ins_size: 1,
                },
                IrMethod {
                    access_flags: ACC_PUBLIC,
                    name: "caller".to_owned(),
                    descriptor: "()V".to_owned(),
                    exceptions: Vec::new(),
                    signature: None,
                    annotations: Vec::new(),
                    annotation_default: None,
                    parameter_annotations: Vec::new(),
                    keep_flags: KeepFlags::REACHABLE,
                    mapped_lines: Vec::new(),
                    blocks: vec![BasicBlock {
                        id: BlockId(0),
                        insns: vec![
                            Stmt {
                                line: None,
                                insn: IrInsn::Param {
                                    dst: ValueId(0),
                                    slot_offset: 0,
                                    ty: IrType::Ref("Ltest/A;".to_owned()),
                                },
                            },
                            Stmt {
                                line: None,
                                insn: IrInsn::Invoke {
                                    dst: None,
                                    kind: DexInvokeKind::Virtual,
                                    owner: "test/A".to_owned(),
                                    name: "sameClassPriv".to_owned(),
                                    descriptor: "()V".to_owned(),
                                    args: vec![ValueId(0)],
                                },
                            },
                        ],
                        terminator: Terminator::Return(None, None),
                        catch_handlers: Vec::new(),
                    }],
                    value_types: vec![IrType::Ref("Ltest/A;".to_owned())],
                    ins_size: 1,
                },
            ],
        };
        let cls_b = IrClass {
            access_flags: ACC_PUBLIC,
            name: "test/B".to_owned(),
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: Vec::new(),
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            fields: Vec::new(),
            methods: vec![IrMethod {
                access_flags: ACC_PUBLIC,
                name: "other".to_owned(),
                descriptor: "(Ltest/A;)V".to_owned(),
                exceptions: Vec::new(),
                signature: None,
                annotations: Vec::new(),
                annotation_default: None,
                parameter_annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
                mapped_lines: Vec::new(),
                blocks: vec![BasicBlock {
                    id: BlockId(0),
                    insns: vec![
                        Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(0),
                                slot_offset: 0,
                                ty: IrType::Ref("Ltest/B;".to_owned()),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(1),
                                slot_offset: 1,
                                ty: IrType::Ref("Ltest/A;".to_owned()),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: None,
                                kind: DexInvokeKind::Direct,
                                owner: "test/A".to_owned(),
                                name: "crossClassPriv".to_owned(),
                                descriptor: "()V".to_owned(),
                                args: vec![ValueId(1)],
                            },
                        },
                    ],
                    terminator: Terminator::Return(None, None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![
                    IrType::Ref("Ltest/B;".to_owned()),
                    IrType::Ref("Ltest/A;".to_owned()),
                ],
                ins_size: 2,
            }],
        };

        let mut program = IrProgram {
            classes: vec![cls_a, cls_b],
        };
        desugar_program(&mut program).unwrap();

        let a = &program.classes[0];
        assert_ne!(a.methods[0].access_flags & ACC_PRIVATE, 0);
        match &a.methods[2].blocks[0].insns[1].insn {
            IrInsn::Invoke { kind, .. } => assert_eq!(*kind, DexInvokeKind::Direct),
            other => panic!("unexpected insn: {other:?}"),
        }

        assert_eq!(a.methods[1].access_flags & ACC_PRIVATE, 0);
        match &program.classes[1].methods[0].blocks[0].insns[2].insn {
            IrInsn::Invoke { kind, .. } => assert_eq!(*kind, DexInvokeKind::Virtual),
            other => panic!("unexpected insn: {other:?}"),
        }
    }

    #[test]
    fn generates_nest_bridge_when_subclass_collides_with_private_signature() {
        let cls_outer = IrClass {
            access_flags: ACC_PUBLIC,
            name: "test/Outer".to_owned(),
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: Vec::new(),
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: vec!["test/Outer$Inner".to_owned()],
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            fields: Vec::new(),
            methods: vec![IrMethod {
                access_flags: ACC_PRIVATE,
                name: "secret".to_owned(),
                descriptor: "()Ljava/lang/String;".to_owned(),
                exceptions: Vec::new(),
                signature: None,
                annotations: Vec::new(),
                annotation_default: None,
                parameter_annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
                mapped_lines: Vec::new(),
                blocks: Vec::new(),
                value_types: Vec::new(),
                ins_size: 1,
            }],
        };
        let cls_inner = IrClass {
            access_flags: 0,
            name: "test/Outer$Inner".to_owned(),
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: Vec::new(),
            source_file: None,
            signature: None,
            nest_host: Some("test/Outer".to_owned()),
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            fields: Vec::new(),
            methods: vec![IrMethod {
                access_flags: ACC_PUBLIC,
                name: "call".to_owned(),
                descriptor: "(Ltest/Outer;)Ljava/lang/String;".to_owned(),
                exceptions: Vec::new(),
                signature: None,
                annotations: Vec::new(),
                annotation_default: None,
                parameter_annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
                mapped_lines: Vec::new(),
                blocks: vec![BasicBlock {
                    id: BlockId(0),
                    insns: vec![
                        Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(0),
                                slot_offset: 0,
                                ty: IrType::Ref("Ltest/Outer$Inner;".to_owned()),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(1),
                                slot_offset: 1,
                                ty: IrType::Ref("Ltest/Outer;".to_owned()),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(2)),
                                kind: DexInvokeKind::Virtual,
                                owner: "test/Outer".to_owned(),
                                name: "secret".to_owned(),
                                descriptor: "()Ljava/lang/String;".to_owned(),
                                args: vec![ValueId(1)],
                            },
                        },
                    ],
                    terminator: Terminator::Return(Some(ValueId(2)), None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![
                    IrType::Ref("Ltest/Outer$Inner;".to_owned()),
                    IrType::Ref("Ltest/Outer;".to_owned()),
                    IrType::Ref("Ljava/lang/String;".to_owned()),
                ],
                ins_size: 2,
            }],
        };
        let cls_sub = IrClass {
            access_flags: ACC_PUBLIC,
            name: "test/Sub".to_owned(),
            super_name: Some("test/Outer".to_owned()),
            interfaces: Vec::new(),
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            fields: Vec::new(),
            methods: vec![IrMethod {
                access_flags: ACC_PUBLIC,
                name: "secret".to_owned(),
                descriptor: "()Ljava/lang/String;".to_owned(),
                exceptions: Vec::new(),
                signature: None,
                annotations: Vec::new(),
                annotation_default: None,
                parameter_annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
                mapped_lines: Vec::new(),
                blocks: Vec::new(),
                value_types: Vec::new(),
                ins_size: 1,
            }],
        };

        let mut program = IrProgram {
            classes: vec![cls_outer, cls_inner, cls_sub],
        };
        desugar_program(&mut program).unwrap();

        let outer = &program.classes[0];
        assert_ne!(outer.methods[0].access_flags & ACC_PRIVATE, 0);
        assert!(outer.methods.iter().any(|m| m.name.starts_with("$r8x$nest$secret$")));
        assert!(outer.nest_members.is_empty());
        assert!(program.classes[1].nest_host.is_none());

        match &program.classes[1].methods[0].blocks[0].insns[2].insn {
            IrInsn::Invoke { kind, name, .. } => {
                assert_eq!(*kind, DexInvokeKind::Static);
                assert!(name.starts_with("$r8x$nest$secret$"));
            }
            other => panic!("unexpected insn: {other:?}"),
        }
    }

    #[test]
    fn lowers_switch_bootstraps_and_object_methods_record() {
        let rec_desc = "Ltest/Point;";
        let rec_cls = IrClass {
            access_flags: ACC_PUBLIC | ACC_FINAL,
            name: "test/Point".to_owned(),
            super_name: Some("java/lang/Record".to_owned()),
            interfaces: Vec::new(),
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            fields: vec![IrField {
                access_flags: ACC_PRIVATE | ACC_FINAL,
                name: "x".to_owned(),
                descriptor: "I".to_owned(),
                constant_value: None,
                signature: None,
                annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
            }],
            methods: vec![
                IrMethod {
                    access_flags: ACC_PUBLIC,
                    name: "<init>".to_owned(),
                    descriptor: "(I)V".to_owned(),
                    exceptions: Vec::new(),
                    signature: None,
                    annotations: Vec::new(),
                    annotation_default: None,
                    parameter_annotations: Vec::new(),
                    keep_flags: KeepFlags::REACHABLE,
                    mapped_lines: Vec::new(),
                    blocks: vec![BasicBlock {
                        id: BlockId(0),
                        insns: vec![
                            Stmt {
                                line: None,
                                insn: IrInsn::Param {
                                    dst: ValueId(0),
                                    slot_offset: 0,
                                    ty: IrType::Ref(rec_desc.to_owned()),
                                },
                            },
                            Stmt {
                                line: None,
                                insn: IrInsn::Invoke {
                                    dst: None,
                                    kind: DexInvokeKind::Direct,
                                    owner: "java/lang/Record".to_owned(),
                                    name: "<init>".to_owned(),
                                    descriptor: "()V".to_owned(),
                                    args: vec![ValueId(0)],
                                },
                            },
                        ],
                        terminator: Terminator::Return(None, None),
                        catch_handlers: Vec::new(),
                    }],
                    value_types: vec![IrType::Ref(rec_desc.to_owned())],
                    ins_size: 2,
                },
                IrMethod {
                    access_flags: ACC_PUBLIC | ACC_FINAL,
                    name: "toString".to_owned(),
                    descriptor: "()Ljava/lang/String;".to_owned(),
                    exceptions: Vec::new(),
                    signature: None,
                    annotations: Vec::new(),
                    annotation_default: None,
                    parameter_annotations: Vec::new(),
                    keep_flags: KeepFlags::REACHABLE,
                    mapped_lines: Vec::new(),
                    blocks: vec![BasicBlock {
                        id: BlockId(0),
                        insns: vec![
                            Stmt {
                                line: None,
                                insn: IrInsn::Param {
                                    dst: ValueId(0),
                                    slot_offset: 0,
                                    ty: IrType::Ref(rec_desc.to_owned()),
                                },
                            },
                            Stmt {
                                line: None,
                                insn: IrInsn::InvokeDynamic {
                                    dst: Some(ValueId(1)),
                                    bsm: BootstrapMethod {
                                        handle: MethodHandleRef {
                                            kind: MethodHandleKind::InvokeStatic,
                                            owner: "java/lang/runtime/ObjectMethods".to_owned(),
                                            name: "bootstrap".to_owned(),
                                            descriptor: "()Ljava/lang/Object;".to_owned(),
                                            is_interface: false,
                                        },
                                        args: vec![
                                            ConstValue::Class("test/Point".to_owned()),
                                            ConstValue::String("x".to_owned()),
                                            ConstValue::MethodHandle(MethodHandleRef {
                                                kind: MethodHandleKind::GetField,
                                                owner: "test/Point".to_owned(),
                                                name: "x".to_owned(),
                                                descriptor: "I".to_owned(),
                                                is_interface: false,
                                            }),
                                        ],
                                    },
                                    name: "toString".to_owned(),
                                    descriptor: "(Ltest/Point;)Ljava/lang/String;".to_owned(),
                                    args: vec![ValueId(0)],
                                },
                            },
                        ],
                        terminator: Terminator::Return(Some(ValueId(1)), None),
                        catch_handlers: Vec::new(),
                    }],
                    value_types: vec![
                        IrType::Ref(rec_desc.to_owned()),
                        IrType::Ref("Ljava/lang/String;".to_owned()),
                    ],
                    ins_size: 1,
                },
                IrMethod {
                    access_flags: ACC_PUBLIC | ACC_STATIC,
                    name: "probe".to_owned(),
                    descriptor: "(Ljava/lang/Object;I)I".to_owned(),
                    exceptions: Vec::new(),
                    signature: None,
                    annotations: Vec::new(),
                    annotation_default: None,
                    parameter_annotations: Vec::new(),
                    keep_flags: KeepFlags::REACHABLE,
                    mapped_lines: Vec::new(),
                    blocks: vec![BasicBlock {
                        id: BlockId(0),
                        insns: vec![
                            Stmt {
                                line: None,
                                insn: IrInsn::Param {
                                    dst: ValueId(0),
                                    slot_offset: 0,
                                    ty: IrType::Ref("Ljava/lang/Object;".to_owned()),
                                },
                            },
                            Stmt {
                                line: None,
                                insn: IrInsn::Param {
                                    dst: ValueId(1),
                                    slot_offset: 1,
                                    ty: IrType::Int,
                                },
                            },
                            Stmt {
                                line: None,
                                insn: IrInsn::InvokeDynamic {
                                    dst: Some(ValueId(2)),
                                    bsm: BootstrapMethod {
                                        handle: MethodHandleRef {
                                            kind: MethodHandleKind::InvokeStatic,
                                            owner: "java/lang/runtime/SwitchBootstraps".to_owned(),
                                            name: "typeSwitch".to_owned(),
                                            descriptor: "()Ljava/lang/invoke/CallSite;".to_owned(),
                                            is_interface: false,
                                        },
                                        args: vec![
                                            ConstValue::Class("java/lang/String".to_owned()),
                                            ConstValue::Int(7),
                                        ],
                                    },
                                    name: "typeSwitch".to_owned(),
                                    descriptor: "(Ljava/lang/Object;I)I".to_owned(),
                                    args: vec![ValueId(0), ValueId(1)],
                                },
                            },
                        ],
                        terminator: Terminator::Return(Some(ValueId(2)), None),
                        catch_handlers: Vec::new(),
                    }],
                    value_types: vec![
                        IrType::Ref("Ljava/lang/Object;".to_owned()),
                        IrType::Int,
                        IrType::Int,
                    ],
                    ins_size: 2,
                },
            ],
        };

        let mut prog = IrProgram {
            classes: vec![rec_cls],
        };
        desugar_program(&mut prog).unwrap();

        let p = &prog.classes[0];
        assert_eq!(p.super_name.as_deref(), Some("java/lang/Object"));
        match &p.methods[0].blocks[0].insns[1].insn {
            IrInsn::Invoke { owner, .. } => assert_eq!(owner, "java/lang/Object"),
            other => panic!("unexpected init invoke: {other:?}"),
        }
        assert!(p.methods.iter().any(|m| m.name.starts_with("$r8x$record$toString$")));
        assert!(p.methods.iter().any(|m| m.name.starts_with("$r8x$typeSwitch$")));
        for m in &p.methods {
            for b in &m.blocks {
                for s in &b.insns {
                    assert!(!matches!(s.insn, IrInsn::InvokeDynamic { .. }));
                }
            }
        }
    }

    #[test]
    fn invokespecial_on_interface_default_method_uses_super_not_virtual() {
        use crate::ir::IrType;
        use r8x_classfile::{
            ClassSkeleton, MethodHandleKind, MethodRefs, MethodSkeleton, MemberRef, InvokeKind,
            JvmInsn, decode_code_attribute,
        };

        // Construct a minimal classfile-style skeleton test through lower + desugar on interface default bridge.
        let _ = (InvokeKind::Special, MethodHandleKind::InvokeInterface, MemberRef {
            owner: String::new(), name: String::new(), descriptor: String::new(), is_interface: false
        }, decode_code_attribute);
        let iface = IrClass {
            access_flags: 0x0601,
            name: "api/IContact".to_owned(),
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: Vec::new(),
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            fields: Vec::new(),
            methods: vec![
                IrMethod {
                    access_flags: ACC_PUBLIC,
                    name: "getBigUrl".to_owned(),
                    descriptor: "()Ljava/lang/String;".to_owned(),
                    exceptions: Vec::new(),
                    signature: None,
                    annotations: Vec::new(),
                    annotation_default: None,
                    parameter_annotations: Vec::new(),
                    keep_flags: KeepFlags::REACHABLE,
                    mapped_lines: Vec::new(),
                    blocks: vec![BasicBlock {
                        id: BlockId(0),
                        insns: vec![Stmt {
                            line: None,
                            insn: IrInsn::ConstString {
                                dst: ValueId(1),
                                value: String::new(),
                            },
                        }],
                        terminator: Terminator::Return(Some(ValueId(1)), None),
                        catch_handlers: Vec::new(),
                    }],
                    value_types: vec![
                        IrType::Ref("Lapi/IContact;".to_owned()),
                        IrType::Ref("Ljava/lang/String;".to_owned()),
                    ],
                    ins_size: 1,
                },
                IrMethod {
                    access_flags: ACC_PUBLIC | ACC_STATIC | ACC_SYNTHETIC,
                    name: "access$getBigUrl$jd".to_owned(),
                    descriptor: "(Lapi/IContact;)Ljava/lang/String;".to_owned(),
                    exceptions: Vec::new(),
                    signature: None,
                    annotations: Vec::new(),
                    annotation_default: None,
                    parameter_annotations: Vec::new(),
                    keep_flags: KeepFlags::REACHABLE,
                    mapped_lines: Vec::new(),
                    blocks: vec![BasicBlock {
                        id: BlockId(0),
                        insns: vec![Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(1)),
                                kind: DexInvokeKind::Super,
                                owner: "api/IContact".to_owned(),
                                name: "getBigUrl".to_owned(),
                                descriptor: "()Ljava/lang/String;".to_owned(),
                                args: vec![ValueId(0)],
                            },
                        }],
                        terminator: Terminator::Return(Some(ValueId(1)), None),
                        catch_handlers: Vec::new(),
                    }],
                    value_types: vec![
                        IrType::Ref("Lapi/IContact;".to_owned()),
                        IrType::Ref("Ljava/lang/String;".to_owned()),
                    ],
                    ins_size: 1,
                },
                IrMethod {
                    access_flags: ACC_PRIVATE | ACC_SYNTHETIC,
                    name: "privDefault".to_owned(),
                    descriptor: "()V".to_owned(),
                    exceptions: Vec::new(),
                    signature: None,
                    annotations: Vec::new(),
                    annotation_default: None,
                    parameter_annotations: Vec::new(),
                    keep_flags: KeepFlags::REACHABLE,
                    mapped_lines: Vec::new(),
                    blocks: vec![BasicBlock {
                        id: BlockId(0),
                        insns: Vec::new(),
                        terminator: Terminator::Return(None, None),
                        catch_handlers: Vec::new(),
                    }],
                    value_types: vec![IrType::Ref("Lapi/IContact;".to_owned())],
                    ins_size: 1,
                },
            ],
        };
        let caller = IrClass {
            access_flags: ACC_PUBLIC,
            name: "api/Caller".to_owned(),
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: Vec::new(),
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            fields: Vec::new(),
            methods: vec![IrMethod {
                access_flags: ACC_PUBLIC | ACC_STATIC,
                name: "call".to_owned(),
                descriptor: "(Lapi/IContact;)V".to_owned(),
                exceptions: Vec::new(),
                signature: None,
                annotations: Vec::new(),
                annotation_default: None,
                parameter_annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
                mapped_lines: Vec::new(),
                blocks: vec![BasicBlock {
                    id: BlockId(0),
                    insns: vec![Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: None,
                            kind: DexInvokeKind::Direct,
                            owner: "api/IContact".to_owned(),
                            name: "privDefault".to_owned(),
                            descriptor: "()V".to_owned(),
                            args: vec![ValueId(0)],
                        },
                    }],
                    terminator: Terminator::Return(None, None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![IrType::Ref("Lapi/IContact;".to_owned())],
                ins_size: 1,
            }],
        };

        let _ = (ClassSkeleton {
            minor_version: 0,
            major_version: 61,
            access_flags: 0x0601,
            this_class: "api/I".to_owned(),
            super_class: None,
            interfaces: Vec::new(),
            fields: Vec::new(),
            methods: vec![MethodSkeleton {
                access_flags: ACC_PUBLIC,
                name: "m".to_owned(),
                descriptor: "()V".to_owned(),
                code_range: None,
                exceptions: Vec::new(),
                signature: None,
                annotations: Vec::new(),
                annotation_default: None,
                parameter_annotations: Vec::new(),
                refs: MethodRefs::default(),
            }],
            source_file: None,
            signature: None,
            bootstrap_methods: Vec::new(),
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
        }, JvmInsn::Return);

        let mut prog = IrProgram {
            classes: vec![iface, caller],
        };
        desugar_program(&mut prog).unwrap();

        match &prog.classes[0].methods[1].blocks[0].insns[0].insn {
            IrInsn::Invoke { kind, .. } => assert_eq!(*kind, DexInvokeKind::Super),
            other => panic!("expected Super, got {other:?}"),
        }
        match &prog.classes[1].methods[0].blocks[0].insns[0].insn {
            IrInsn::Invoke { kind, .. } => assert_eq!(*kind, DexInvokeKind::Interface),
            other => panic!("widened interface private method must use Interface, got {other:?}"),
        }
    }

    #[test]
    fn desugars_interface_default_static_and_private_methods_below_api_24() {
        let mk_program = || {
            let iface = IrClass {
                access_flags: ACC_PUBLIC | ACC_INTERFACE | ACC_ABSTRACT,
                name: "p/I".to_owned(),
                super_name: Some("java/lang/Object".to_owned()),
                interfaces: Vec::new(),
                source_file: Some("I.java".to_owned()),
                signature: None,
                nest_host: None,
                nest_members: Vec::new(),
                enclosing_method: None,
                inner_classes: Vec::new(),
                annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
                fields: Vec::new(),
                methods: vec![
                    IrMethod {
                        access_flags: ACC_PUBLIC,
                        name: "hello".to_owned(),
                        descriptor: "()Ljava/lang/String;".to_owned(),
                        exceptions: Vec::new(),
                        signature: None,
                        annotations: Vec::new(),
                        annotation_default: None,
                        parameter_annotations: Vec::new(),
                        keep_flags: KeepFlags::REACHABLE,
                        mapped_lines: Vec::new(),
                        blocks: vec![BasicBlock {
                            id: BlockId(0),
                            insns: vec![
                                Stmt {
                                    line: Some(2),
                                    insn: IrInsn::Param {
                                        dst: ValueId(0),
                                        slot_offset: 0,
                                        ty: IrType::Ref("Lp/I;".to_owned()),
                                    },
                                },
                                Stmt {
                                    line: Some(2),
                                    insn: IrInsn::Invoke {
                                        dst: Some(ValueId(1)),
                                        kind: DexInvokeKind::Direct,
                                        owner: "p/I".to_owned(),
                                        name: "helper".to_owned(),
                                        descriptor: "()Ljava/lang/String;".to_owned(),
                                        args: vec![ValueId(0)],
                                    },
                                },
                            ],
                            terminator: Terminator::Return(Some(ValueId(1)), Some(2)),
                            catch_handlers: Vec::new(),
                        }],
                        value_types: vec![
                            IrType::Ref("Lp/I;".to_owned()),
                            IrType::Ref("Ljava/lang/String;".to_owned()),
                        ],
                        ins_size: 1,
                    },
                    IrMethod {
                        access_flags: ACC_PRIVATE,
                        name: "helper".to_owned(),
                        descriptor: "()Ljava/lang/String;".to_owned(),
                        exceptions: Vec::new(),
                        signature: None,
                        annotations: Vec::new(),
                        annotation_default: None,
                        parameter_annotations: Vec::new(),
                        keep_flags: KeepFlags::REACHABLE,
                        mapped_lines: Vec::new(),
                        blocks: vec![BasicBlock {
                            id: BlockId(0),
                            insns: vec![
                                Stmt {
                                    line: Some(3),
                                    insn: IrInsn::Param {
                                        dst: ValueId(0),
                                        slot_offset: 0,
                                        ty: IrType::Ref("Lp/I;".to_owned()),
                                    },
                                },
                                Stmt {
                                    line: Some(3),
                                    insn: IrInsn::ConstString {
                                        dst: ValueId(1),
                                        value: "ok".to_owned(),
                                    },
                                },
                            ],
                            terminator: Terminator::Return(Some(ValueId(1)), Some(3)),
                            catch_handlers: Vec::new(),
                        }],
                        value_types: vec![
                            IrType::Ref("Lp/I;".to_owned()),
                            IrType::Ref("Ljava/lang/String;".to_owned()),
                        ],
                        ins_size: 1,
                    },
                    IrMethod {
                        access_flags: ACC_PUBLIC | ACC_STATIC,
                        name: "stat".to_owned(),
                        descriptor: "()I".to_owned(),
                        exceptions: Vec::new(),
                        signature: None,
                        annotations: Vec::new(),
                        annotation_default: None,
                        parameter_annotations: Vec::new(),
                        keep_flags: KeepFlags::REACHABLE,
                        mapped_lines: Vec::new(),
                        blocks: vec![BasicBlock {
                            id: BlockId(0),
                            insns: vec![Stmt {
                                line: Some(4),
                                insn: IrInsn::ConstInt {
                                    dst: ValueId(0),
                                    value: 42,
                                },
                            }],
                            terminator: Terminator::Return(Some(ValueId(0)), Some(4)),
                            catch_handlers: Vec::new(),
                        }],
                        value_types: vec![IrType::Int],
                        ins_size: 0,
                    },
                ],
            };
            let impl_cls = IrClass {
                access_flags: ACC_PUBLIC,
                name: "p/Impl".to_owned(),
                super_name: Some("java/lang/Object".to_owned()),
                interfaces: vec!["p/I".to_owned()],
                source_file: None,
                signature: None,
                nest_host: None,
                nest_members: Vec::new(),
                enclosing_method: None,
                inner_classes: Vec::new(),
                annotations: Vec::new(),
                keep_flags: KeepFlags::REACHABLE,
                fields: Vec::new(),
                methods: vec![IrMethod {
                    access_flags: ACC_PUBLIC | ACC_STATIC,
                    name: "useStat".to_owned(),
                    descriptor: "()I".to_owned(),
                    exceptions: Vec::new(),
                    signature: None,
                    annotations: Vec::new(),
                    annotation_default: None,
                    parameter_annotations: Vec::new(),
                    keep_flags: KeepFlags::REACHABLE,
                    mapped_lines: Vec::new(),
                    blocks: vec![BasicBlock {
                        id: BlockId(0),
                        insns: vec![Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(0)),
                                kind: DexInvokeKind::Static,
                                owner: "p/I".to_owned(),
                                name: "stat".to_owned(),
                                descriptor: "()I".to_owned(),
                                args: vec![],
                            },
                        }],
                        terminator: Terminator::Return(Some(ValueId(0)), None),
                        catch_handlers: Vec::new(),
                    }],
                    value_types: vec![IrType::Int],
                    ins_size: 0,
                }],
            };
            IrProgram {
                classes: vec![iface, impl_cls],
            }
        };

        let mut p29 = mk_program();
        desugar_program_with_min_sdk(&mut p29, &ExternalHierarchy::default(), 29).unwrap();
        assert_eq!(p29.classes.len(), 2, "min_sdk 29 must not desugar interfaces");

        let mut p21 = mk_program();
        desugar_program_with_min_sdk(&mut p21, &ExternalHierarchy::default(), 21).unwrap();
        let iface = p21.classes.iter().find(|c| c.name == "p/I").unwrap();
        assert_eq!(iface.methods.len(), 1);
        assert_eq!(iface.methods[0].name, "hello");
        assert!((iface.methods[0].access_flags & ACC_ABSTRACT) != 0);
        assert!(iface.methods[0].blocks.is_empty());

        let cc = p21.classes.iter().find(|c| c.name == "p/I$-CC").unwrap();
        assert!(cc.methods.iter().any(|m| m.name == "$default$hello"
            && m.descriptor == "(Lp/I;)Ljava/lang/String;"
            && (m.access_flags & ACC_STATIC) != 0));
        assert!(cc.methods.iter().any(|m| m.name == "$private$helper"
            && m.descriptor == "(Lp/I;)Ljava/lang/String;"
            && (m.access_flags & ACC_STATIC) != 0));
        assert!(cc.methods.iter().any(|m| m.name == "stat"
            && m.descriptor == "()I"
            && (m.access_flags & ACC_STATIC) != 0));

        let imp = p21.classes.iter().find(|c| c.name == "p/Impl").unwrap();
        assert!(imp.methods.iter().any(|m| m.name == "hello"
            && m.descriptor == "()Ljava/lang/String;"
            && !m.blocks.is_empty()));
        let use_stat = imp.methods.iter().find(|m| m.name == "useStat").unwrap();
        match &use_stat.blocks[0].insns[0].insn {
            IrInsn::Invoke { owner, kind, .. } => {
                assert_eq!(*kind, DexInvokeKind::Static);
                assert_eq!(owner, "p/I$-CC");
            }
            other => panic!("expected static invoke to companion, got {other:?}"),
        }
    }
}
