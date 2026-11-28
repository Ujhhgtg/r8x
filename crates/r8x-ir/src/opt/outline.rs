//! Local `StringBuilder` constant folding/simplification and repeated-sequence outlining (`$r8x$Outline$`).

use super::{
    ACC_FINAL, ACC_PUBLIC, ACC_STATIC, ACC_SYNTHETIC, alloc_ir_val, count_value_defs,
    count_value_uses, descriptor_to_internal_opt, insn_def, insn_may_throw, visit_insn_uses,
    visit_insn_uses_mut, visit_term_uses, visit_term_uses_mut,
};
use crate::ir::{
    BasicBlock, BinOp, BlockId, DexInvokeKind, ExternalHierarchy, InlineFrame, IrClass, IrInsn,
    IrMethod, IrProgram, IrType, MappedLineRange, OutlineCallsite, PrimKind, RegKind, Stmt, Terminator, UnOp, ValueId,
    parse_method_descriptor,
};
use r8x_symbols::KeepFlags;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::VecDeque;
use std::hash::{Hash, Hasher};

const MAX_OUTLINE_WINDOW: usize = 6;
const MIN_OUTLINE_WINDOW: usize = 2;
const HOT_STRING_THRESHOLD: usize = 4;
const MIN_OUTLINE_OCCURRENCES: u32 = 3;
const OUTLINE_HELPER_OVERHEAD_UNITS: usize = 64;
const MAX_OUTLINE_CLASS_METHODS: usize = 512;

#[derive(Clone, Debug)]
enum SbConst {
    Str(String),
    Int(i32),
    Long(i64),
    Null,
}

#[derive(Clone, Copy)]
enum SbOpKind {
    InitVoid,
    InitStr,
    Append,
}

/// Normalize local `StringBuilder.append` chains and fold constant/single-append chains.
pub fn fold_string_builders(program: &mut IrProgram) {
    program.classes.par_iter_mut().for_each(|cls| {
        for m in &mut cls.methods {
            if !m.blocks.is_empty() {
                normalize_sb_append_returns(m);
                simplify_sb_chains(m);
            }
        }
    });
}

fn is_sb_append_stmt(insn: &IrInsn) -> bool {
    matches!(
        insn,
        IrInsn::Invoke {
            kind: DexInvokeKind::Virtual,
            owner,
            name,
            descriptor,
            args,
            ..
        } if owner == "java/lang/StringBuilder"
            && name == "append"
            && descriptor.ends_with(")Ljava/lang/StringBuilder;")
            && !args.is_empty()
    )
}

fn count_uses_in_slice_and_term(
    insns: &[Stmt],
    terminator: &Terminator,
    target: ValueId,
) -> u32 {
    let mut c = 0u32;
    for stmt in insns {
        visit_insn_uses(&stmt.insn, |v| {
            if v == target {
                c += 1;
            }
        });
    }
    visit_term_uses(terminator, |v| {
        if v == target {
            c += 1;
        }
    });
    c
}

fn normalize_sb_append_returns(m: &mut IrMethod) {
    let defs = count_value_defs(m);
    let uses = count_value_uses(m);

    let mut sb_roots: FxHashSet<ValueId> = FxHashSet::default();
    for blk in &m.blocks {
        for stmt in &blk.insns {
            if let IrInsn::NewInstance { dst, class_desc } = &stmt.insn
                && class_desc == "Ljava/lang/StringBuilder;"
                && defs.get(dst.0 as usize).copied().unwrap_or(0) == 1
            {
                sb_roots.insert(*dst);
            }
        }
    }
    if sb_roots.is_empty() {
        return;
    }

    for blk in &mut m.blocks {
        let mut aliases: FxHashMap<ValueId, ValueId> = FxHashMap::default();
        let len = blk.insns.len();
        for si in 0..len {
            if !aliases.is_empty() {
                visit_insn_uses_mut(&mut blk.insns[si].insn, |v| {
                    if let Some(&root) = aliases.get(v) {
                        *v = root;
                    }
                });
            }
            if is_sb_append_stmt(&blk.insns[si].insn) {
                let (recv, dst_opt) = match &blk.insns[si].insn {
                    IrInsn::Invoke { dst, args, .. } => (args[0], *dst),
                    _ => unreachable!(),
                };
                let root = aliases
                    .get(&recv)
                    .copied()
                    .or_else(|| sb_roots.contains(&recv).then_some(recv));
                if let (Some(root_sb), Some(r)) = (root, dst_opt)
                    && defs.get(r.0 as usize).copied().unwrap_or(0) == 1
                {
                    let total_uses = uses.get(r.0 as usize).copied().unwrap_or(0);
                    let after_uses =
                        count_uses_in_slice_and_term(&blk.insns[si + 1..], &blk.terminator, r);
                    if after_uses == total_uses {
                        if let IrInsn::Invoke { dst, .. } = &mut blk.insns[si].insn {
                            *dst = None;
                        }
                        if total_uses > 0 {
                            aliases.insert(r, root_sb);
                        }
                    }
                }
            } else if let IrInsn::Copy { dst, src, .. } = blk.insns[si].insn
                && let Some(&root_sb) = aliases.get(&src)
                && defs.get(dst.0 as usize).copied().unwrap_or(0) == 1
            {
                let total_uses = uses.get(dst.0 as usize).copied().unwrap_or(0);
                let after_uses =
                    count_uses_in_slice_and_term(&blk.insns[si + 1..], &blk.terminator, dst);
                if after_uses == total_uses && total_uses > 0 {
                    aliases.insert(dst, root_sb);
                }
            }
        }
        if !aliases.is_empty() {
            visit_term_uses_mut(&mut blk.terminator, |v| {
                if let Some(&root) = aliases.get(v) {
                    *v = root;
                }
            });
        }
    }
}

fn extract_sb_const_map(m: &IrMethod, defs: &[u32]) -> FxHashMap<ValueId, SbConst> {
    let mut map: FxHashMap<ValueId, SbConst> = FxHashMap::default();
    let mut copies: Vec<(ValueId, ValueId)> = Vec::new();
    for blk in &m.blocks {
        for stmt in &blk.insns {
            match &stmt.insn {
                IrInsn::ConstString { dst, value }
                    if defs.get(dst.0 as usize).copied().unwrap_or(0) == 1 =>
                {
                    map.insert(*dst, SbConst::Str(value.clone()));
                }
                IrInsn::ConstInt { dst, value }
                    if defs.get(dst.0 as usize).copied().unwrap_or(0) == 1 =>
                {
                    map.insert(*dst, SbConst::Int(*value));
                }
                IrInsn::ConstLong { dst, value }
                    if defs.get(dst.0 as usize).copied().unwrap_or(0) == 1 =>
                {
                    map.insert(*dst, SbConst::Long(*value));
                }
                IrInsn::ConstNull { dst }
                    if defs.get(dst.0 as usize).copied().unwrap_or(0) == 1 =>
                {
                    map.insert(*dst, SbConst::Null);
                }
                IrInsn::Copy { dst, src, .. }
                    if defs.get(dst.0 as usize).copied().unwrap_or(0) == 1
                        && defs.get(src.0 as usize).copied().unwrap_or(0) == 1 =>
                {
                    copies.push((*dst, *src));
                }
                _ => {}
            }
        }
    }
    for _ in 0..2 {
        let mut changed = false;
        for &(d, s) in &copies {
            if !map.contains_key(&d)
                && let Some(c) = map.get(&s).cloned()
            {
                map.insert(d, c);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    map
}

fn sb_const_to_string(c: &SbConst, append_desc: &str) -> Option<String> {
    match (append_desc, c) {
        (
            "(Ljava/lang/String;)Ljava/lang/StringBuilder;"
            | "(Ljava/lang/Object;)Ljava/lang/StringBuilder;"
            | "(Ljava/lang/CharSequence;)Ljava/lang/StringBuilder;",
            SbConst::Str(s),
        ) => Some(s.clone()),
        (
            "(Ljava/lang/String;)Ljava/lang/StringBuilder;"
            | "(Ljava/lang/Object;)Ljava/lang/StringBuilder;"
            | "(Ljava/lang/CharSequence;)Ljava/lang/StringBuilder;",
            SbConst::Null,
        ) => Some("null".to_owned()),
        ("(I)Ljava/lang/StringBuilder;", SbConst::Int(v)) => Some(v.to_string()),
        ("(J)Ljava/lang/StringBuilder;", SbConst::Long(v)) => Some(v.to_string()),
        ("(Z)Ljava/lang/StringBuilder;", SbConst::Int(v)) => {
            Some(if *v != 0 { "true" } else { "false" }.to_owned())
        }
        ("(C)Ljava/lang/StringBuilder;", SbConst::Int(v)) => {
            char::from_u32((*v as u16) as u32).map(|ch| ch.to_string())
        }
        _ => None,
    }
}

fn append_desc_to_value_of(append_desc: &str) -> Option<&'static str> {
    match append_desc {
        "(Ljava/lang/Object;)Ljava/lang/StringBuilder;"
        | "(Ljava/lang/String;)Ljava/lang/StringBuilder;"
        | "(Ljava/lang/CharSequence;)Ljava/lang/StringBuilder;" => {
            Some("(Ljava/lang/Object;)Ljava/lang/String;")
        }
        "(I)Ljava/lang/StringBuilder;" => Some("(I)Ljava/lang/String;"),
        "(J)Ljava/lang/StringBuilder;" => Some("(J)Ljava/lang/String;"),
        "(F)Ljava/lang/StringBuilder;" => Some("(F)Ljava/lang/String;"),
        "(D)Ljava/lang/StringBuilder;" => Some("(D)Ljava/lang/String;"),
        "(Z)Ljava/lang/StringBuilder;" => Some("(Z)Ljava/lang/String;"),
        "(C)Ljava/lang/StringBuilder;" => Some("(C)Ljava/lang/String;"),
        _ => None,
    }
}

fn simplify_sb_chains(m: &mut IrMethod) {
    let defs = count_value_defs(m);
    let uses = count_value_uses(m);
    let const_map = extract_sb_const_map(m, &defs);
    let mut const_def_stmt: FxHashMap<ValueId, (usize, usize)> = FxHashMap::default();
    for (bi, blk) in m.blocks.iter().enumerate() {
        for (si, stmt) in blk.insns.iter().enumerate() {
            if let Some(d) = insn_def(&stmt.insn)
                && const_map.contains_key(&d)
            {
                const_def_stmt.insert(d, (bi, si));
            }
        }
    }

    let mut value_types = std::mem::take(&mut m.value_types);

    for (bi, blk) in m.blocks.iter_mut().enumerate() {
        let mut blk_use_counts: FxHashMap<ValueId, u32> = FxHashMap::default();
        for stmt in &blk.insns {
            visit_insn_uses(&stmt.insn, |v| {
                *blk_use_counts.entry(v).or_insert(0) += 1;
            });
        }
        let mut term_uses: FxHashSet<ValueId> = FxHashSet::default();
        visit_term_uses(&blk.terminator, |v| {
            term_uses.insert(v);
        });

        // Map each candidate local non-escaping StringBuilder ValueId -> stmt indices defining/using it.
        let mut sb_events: FxHashMap<ValueId, Vec<usize>> = FxHashMap::default();
        let mut candidate_sbs: Vec<ValueId> = Vec::new();
        for (si, stmt) in blk.insns.iter().enumerate() {
            if let IrInsn::NewInstance { dst, class_desc } = &stmt.insn
                && class_desc == "Ljava/lang/StringBuilder;"
                && defs.get(dst.0 as usize).copied().unwrap_or(0) == 1
                && !term_uses.contains(dst)
                && blk_use_counts.get(dst).copied().unwrap_or(0)
                    == uses.get(dst.0 as usize).copied().unwrap_or(0)
            {
                candidate_sbs.push(*dst);
                sb_events.insert(*dst, vec![si]);
            }
        }
        if candidate_sbs.is_empty() {
            continue;
        }
        for (si, stmt) in blk.insns.iter().enumerate() {
            visit_insn_uses(&stmt.insn, |v| {
                if let Some(ev) = sb_events.get_mut(&v)
                    && ev.last() != Some(&si)
                {
                    ev.push(si);
                }
            });
        }

        let mut delete_stmts: FxHashSet<usize> = FxHashSet::default();
        let mut replace_stmt: FxHashMap<usize, IrInsn> = FxHashMap::default();
        let mut insert_before: FxHashMap<usize, Vec<Stmt>> = FxHashMap::default();

        for sb in candidate_sbs {
            let events = &sb_events[&sb];
            if events.len() < 3 {
                continue;
            }
            let i_new = events[0];
            let i_init = events[1];
            let i_tos = *events.last().unwrap();

            // Validate `<init>`.
            let (init_const_opt, init_is_void, init_is_dynamic_str) = match &blk.insns[i_init].insn
            {
                IrInsn::Invoke {
                    dst: None,
                    kind: DexInvokeKind::Direct,
                    owner,
                    name,
                    descriptor,
                    args,
                } if owner == "java/lang/StringBuilder"
                    && name == "<init>"
                    && args.first().copied() == Some(sb) =>
                {
                    if descriptor == "()V" && args.len() == 1 {
                        (None, true, false)
                    } else if descriptor == "(Ljava/lang/String;)V"
                        && args.len() == 2
                        && args[1] != sb
                    {
                        if let Some(SbConst::Str(s)) = const_map.get(&args[1]) {
                            (Some(s.clone()), false, false)
                        } else {
                            (None, false, true)
                        }
                    } else {
                        continue;
                    }
                }
                _ => continue,
            };

            // Validate `toString()`.
            let tos_dst = match &blk.insns[i_tos].insn {
                IrInsn::Invoke {
                    dst,
                    kind: DexInvokeKind::Virtual,
                    owner,
                    name,
                    descriptor,
                    args,
                } if owner == "java/lang/StringBuilder"
                    && name == "toString"
                    && descriptor == "()Ljava/lang/String;"
                    && args == &[sb] =>
                {
                    *dst
                }
                _ => continue,
            };

            // Validate all middle `append`s.
            let mid_idxs = &events[2..events.len() - 1];
            let mut apps: Vec<(usize, String, ValueId, Option<String>)> =
                Vec::with_capacity(mid_idxs.len());
            let mut valid_chain = true;
            for &si in mid_idxs {
                match &blk.insns[si].insn {
                    IrInsn::Invoke {
                        dst,
                        kind: DexInvokeKind::Virtual,
                        owner,
                        name,
                        descriptor,
                        args,
                    } if owner == "java/lang/StringBuilder"
                        && name == "append"
                        && args.len() == 2
                        && args[0] == sb
                        && args[1] != sb
                        && dst.is_none_or(|d| uses.get(d.0 as usize).copied().unwrap_or(0) == 0) =>
                    {
                        let c_str = const_map
                            .get(&args[1])
                            .and_then(|c| sb_const_to_string(c, descriptor));
                        apps.push((si, descriptor.clone(), args[1], c_str));
                    }
                    _ => {
                        valid_chain = false;
                        break;
                    }
                }
            }
            if !valid_chain {
                continue;
            }
            if uses.get(sb.0 as usize).copied().unwrap_or(0) as usize != 1 + mid_idxs.len() + 1 {
                continue;
            }

            // Case 1: Full constant chain -> fold to `ConstString`.
            if !init_is_dynamic_str && apps.iter().all(|(_, _, _, cs)| cs.is_some()) {
                let mut combined = init_const_opt.unwrap_or_default();
                for (_, _, _, cs) in &apps {
                    combined.push_str(cs.as_deref().unwrap());
                }
                delete_stmts.insert(i_new);
                delete_stmts.insert(i_init);
                for (si, ..) in &apps {
                    delete_stmts.insert(*si);
                }
                if let Some(d) = tos_dst {
                    replace_stmt.insert(
                        i_tos,
                        IrInsn::ConstString {
                            dst: d,
                            value: combined,
                        },
                    );
                } else {
                    delete_stmts.insert(i_tos);
                }
                continue;
            }

            // Case 2: `new StringBuilder().append(x).toString()` -> `String.valueOf(x)`.
            // For non-immutable reference args (`Object`, `CharSequence`, `char[]`), deferring
            // `String.valueOf(x)` from `append(x)` to `toString()` is only sound if no intervening
            // instruction can mutate state or observe side effects.
            if init_is_void
                && apps.len() == 1
                && let Some(vo_desc) = append_desc_to_value_of(&apps[0].1)
            {
                let is_mutable_ref_arg = matches!(
                    apps[0].1.as_str(),
                    "(Ljava/lang/Object;)Ljava/lang/StringBuilder;"
                        | "(Ljava/lang/CharSequence;)Ljava/lang/StringBuilder;"
                        | "([C)Ljava/lang/StringBuilder;"
                );
                let safe_to_defer = !is_mutable_ref_arg
                    || ((apps[0].0 + 1)..i_tos).all(|k| {
                        !matches!(
                            &blk.insns[k].insn,
                            IrInsn::Invoke { .. }
                                | IrInsn::InvokeDynamic { .. }
                                | IrInsn::PutField { .. }
                                | IrInsn::PutStatic { .. }
                                | IrInsn::ArrayPut { .. }
                                | IrInsn::MonitorEnter { .. }
                                | IrInsn::MonitorExit { .. }
                        )
                    });
                if safe_to_defer {
                    let x = apps[0].2;
                    delete_stmts.insert(i_new);
                    delete_stmts.insert(i_init);
                    delete_stmts.insert(apps[0].0);
                    replace_stmt.insert(
                        i_tos,
                        IrInsn::Invoke {
                            dst: tos_dst,
                            kind: DexInvokeKind::Static,
                            owner: "java/lang/String".to_owned(),
                            name: "valueOf".to_owned(),
                            descriptor: vo_desc.to_owned(),
                            args: vec![x],
                        },
                    );
                    continue;
                }
            }

            // Case 3: Partial optimization (init() + leading ConstString append, and adjacent constant coalescing).
            struct ChainStep {
                stmt_idx: usize,
                kind: SbOpKind,
                const_str: Option<String>,
                existing_str_val: Option<ValueId>,
            }
            let mut steps: Vec<ChainStep> = Vec::with_capacity(1 + apps.len());
            if init_is_void {
                steps.push(ChainStep {
                    stmt_idx: i_init,
                    kind: SbOpKind::InitVoid,
                    const_str: None,
                    existing_str_val: None,
                });
            } else if !init_is_dynamic_str {
                let str_arg = match &blk.insns[i_init].insn {
                    IrInsn::Invoke { args, .. } => Some(args[1]),
                    _ => None,
                };
                steps.push(ChainStep {
                    stmt_idx: i_init,
                    kind: SbOpKind::InitStr,
                    const_str: init_const_opt,
                    existing_str_val: str_arg,
                });
            }
            for (si, desc, arg, cs) in apps {
                let is_str = desc == "(Ljava/lang/String;)Ljava/lang/StringBuilder;"
                    && matches!(const_map.get(&arg), Some(SbConst::Str(_)));
                steps.push(ChainStep {
                    stmt_idx: si,
                    kind: SbOpKind::Append,
                    const_str: cs,
                    existing_str_val: if is_str { Some(arg) } else { None },
                });
            }

            let mut cur_idx = 0usize;
            while cur_idx + 1 < steps.len() {
                let a_si = steps[cur_idx].stmt_idx;
                let b_si = steps[cur_idx + 1].stmt_idx;
                let between_safe = ((a_si + 1)..b_si).all(|k| {
                    delete_stmts.contains(&k)
                        || !insn_may_throw(&blk.insns[k].insn)
                        || matches!(&blk.insns[k].insn, IrInsn::ConstString { .. })
                });
                if !between_safe {
                    cur_idx += 1;
                    continue;
                }
                match (steps[cur_idx].kind, steps[cur_idx + 1].kind) {
                    // Fold `sb.<init>()V` + leading `ConstString` `sb.append(s)` -> `sb.<init>(s)V`.
                    (SbOpKind::InitVoid, SbOpKind::Append)
                        if steps[cur_idx + 1].existing_str_val.is_some()
                            && steps[cur_idx + 1].const_str.is_some() =>
                    {
                        let arg_v = steps[cur_idx + 1].existing_str_val.unwrap();
                        let s_val = steps[cur_idx + 1].const_str.clone().unwrap();
                        let can_hoist = blk.catch_handlers.is_empty()
                            || const_def_stmt
                                .get(&arg_v)
                                .is_some_and(|&(db, ds)| db != bi || ds < steps[cur_idx].stmt_idx);
                        if !can_hoist {
                            cur_idx += 1;
                            continue;
                        }
                        let init_si = steps[cur_idx].stmt_idx;
                        let app_si = steps[cur_idx + 1].stmt_idx;
                        let use_v = if const_def_stmt
                            .get(&arg_v)
                            .is_some_and(|&(db, ds)| db != bi || ds < init_si)
                        {
                            arg_v
                        } else {
                            let nv =
                                alloc_ir_val(IrType::Ref("Ljava/lang/String;".to_owned()), &mut value_types);
                            insert_before.entry(init_si).or_default().push(Stmt {
                                line: blk.insns[init_si].line,
                                insn: IrInsn::ConstString {
                                    dst: nv,
                                    value: s_val.clone(),
                                },
                            });
                            nv
                        };
                        replace_stmt.insert(
                            init_si,
                            IrInsn::Invoke {
                                dst: None,
                                kind: DexInvokeKind::Direct,
                                owner: "java/lang/StringBuilder".to_owned(),
                                name: "<init>".to_owned(),
                                descriptor: "(Ljava/lang/String;)V".to_owned(),
                                args: vec![sb, use_v],
                            },
                        );
                        delete_stmts.insert(app_si);
                        steps[cur_idx].kind = SbOpKind::InitStr;
                        steps[cur_idx].const_str = Some(s_val);
                        steps[cur_idx].existing_str_val = Some(use_v);
                        steps.remove(cur_idx + 1);
                    }
                    // Coalesce `<init>(ConstStr)` or `append(Const)` + next `append(Const)`.
                    (SbOpKind::InitStr | SbOpKind::Append, SbOpKind::Append)
                        if steps[cur_idx].const_str.is_some()
                            && steps[cur_idx + 1].const_str.is_some() =>
                    {
                        let mut merged = steps[cur_idx].const_str.take().unwrap();
                        merged.push_str(steps[cur_idx + 1].const_str.as_deref().unwrap());
                        let si_a = steps[cur_idx].stmt_idx;
                        let si_b = steps[cur_idx + 1].stmt_idx;
                        let mv = alloc_ir_val(
                            IrType::Ref("Ljava/lang/String;".to_owned()),
                            &mut value_types,
                        );
                        insert_before.entry(si_a).or_default().push(Stmt {
                            line: blk.insns[si_a].line,
                            insn: IrInsn::ConstString {
                                dst: mv,
                                value: merged.clone(),
                            },
                        });
                        if matches!(steps[cur_idx].kind, SbOpKind::InitStr) {
                            replace_stmt.insert(
                                si_a,
                                IrInsn::Invoke {
                                    dst: None,
                                    kind: DexInvokeKind::Direct,
                                    owner: "java/lang/StringBuilder".to_owned(),
                                    name: "<init>".to_owned(),
                                    descriptor: "(Ljava/lang/String;)V".to_owned(),
                                    args: vec![sb, mv],
                                },
                            );
                        } else {
                            replace_stmt.insert(
                                si_a,
                                IrInsn::Invoke {
                                    dst: None,
                                    kind: DexInvokeKind::Virtual,
                                    owner: "java/lang/StringBuilder".to_owned(),
                                    name: "append".to_owned(),
                                    descriptor: "(Ljava/lang/String;)Ljava/lang/StringBuilder;"
                                        .to_owned(),
                                    args: vec![sb, mv],
                                },
                            );
                        }
                        delete_stmts.insert(si_b);
                        steps[cur_idx].const_str = Some(merged);
                        steps[cur_idx].existing_str_val = Some(mv);
                        steps.remove(cur_idx + 1);
                    }
                    _ => {
                        cur_idx += 1;
                    }
                }
            }
        }

        if !delete_stmts.is_empty() || !replace_stmt.is_empty() || !insert_before.is_empty() {
            let old_insns = std::mem::take(&mut blk.insns);
            let mut new_insns = Vec::with_capacity(old_insns.len() + insert_before.len());
            for (si, mut stmt) in old_insns.into_iter().enumerate() {
                if let Some(extra) = insert_before.remove(&si) {
                    new_insns.extend(extra);
                }
                if delete_stmts.contains(&si) {
                    continue;
                }
                if let Some(rep) = replace_stmt.remove(&si) {
                    stmt.insn = rep;
                }
                new_insns.push(stmt);
            }
            blk.insns = new_insns;
        }
    }

    m.value_types = value_types;
}

// ============================================================================
// Part B: Repeated Instruction-Sequence Outlining
// ============================================================================

#[derive(Clone, Hash, PartialEq, Eq)]
enum OutlineOp {
    ConstInt {
        value: i32,
    },
    ConstLong {
        value: i64,
    },
    ConstFloat {
        bits: u32,
    },
    ConstDouble {
        bits: u64,
    },
    ConstNull,
    ConstString {
        value: String,
    },
    ConstClass {
        descriptor: String,
    },
    Copy {
        src: u16,
        kind: RegKind,
    },
    Unary {
        op: UnOp,
        src: u16,
    },
    Binary {
        op: BinOp,
        kind: PrimKind,
        lhs: u16,
        rhs: u16,
    },
    CmpLong {
        lhs: u16,
        rhs: u16,
    },
    CmpFloat {
        gt_bias: bool,
        lhs: u16,
        rhs: u16,
    },
    CmpDouble {
        gt_bias: bool,
        lhs: u16,
        rhs: u16,
    },
    GetStatic {
        owner: String,
        name: String,
        descriptor: String,
        kind: RegKind,
    },
    PutStatic {
        src: u16,
        owner: String,
        name: String,
        descriptor: String,
        kind: RegKind,
    },
    GetField {
        object: u16,
        owner: String,
        name: String,
        descriptor: String,
        kind: RegKind,
    },
    PutField {
        src: u16,
        object: u16,
        owner: String,
        name: String,
        descriptor: String,
        kind: RegKind,
    },
    NewInstance {
        class_desc: String,
    },
    NewArray {
        len: u16,
        array_desc: String,
    },
    CheckCast {
        value: u16,
        type_desc: String,
    },
    InstanceOf {
        value: u16,
        type_desc: String,
    },
    Invoke {
        has_dst: bool,
        kind: DexInvokeKind,
        owner: String,
        name: String,
        descriptor: String,
        args: Vec<u16>,
    },
}

#[derive(Clone, Hash, PartialEq, Eq)]
struct OutlineKey {
    ops: Vec<OutlineOp>,
    param_descs: Vec<String>,
    ret_desc: String,
    live_out_op_idx: Option<usize>,
}

impl OutlineKey {
    fn method_descriptor(&self) -> String {
        let mut s = String::from("(");
        for p in &self.param_descs {
            s.push_str(p);
        }
        s.push(')');
        s.push_str(&self.ret_desc);
        s
    }
}

struct SliceExtraction {
    key: OutlineKey,
    live_ins: Vec<ValueId>,
    live_out: Option<ValueId>,
    orig_units: usize,
    call_units: usize,
}

struct MatchInstance {
    key: OutlineKey,
    cls_idx: usize,
    meth_idx: usize,
    blk_idx: usize,
    start: usize,
    end: usize,
    live_ins: Vec<ValueId>,
    live_out: Option<ValueId>,
    orig_units: usize,
    call_units: usize,
}

struct BlkReplacement {
    start: usize,
    end: usize,
    owner: String,
    name: String,
    descriptor: String,
    live_ins: Vec<ValueId>,
    live_out: Option<ValueId>,
}

struct OutlinerEnv<'a> {
    pub_classes: FxHashSet<&'a str>,
    prog_cls_map: FxHashMap<&'a str, usize>,
    program: &'a IrProgram,
    ext: &'a ExternalHierarchy,
    hot_const_strings: FxHashSet<String>,
}

impl<'a> OutlinerEnv<'a> {
    fn is_public_class(&self, internal: &str) -> bool {
        if self.pub_classes.contains(internal) {
            return true;
        }
        false
    }

    fn is_public_type_desc(&self, desc: &str) -> bool {
        let base = desc.trim_start_matches('[');
        match base.as_bytes().first() {
            Some(b'L') => descriptor_to_internal_opt(base).is_some_and(|c| self.is_public_class(c)),
            Some(b'Z' | b'B' | b'C' | b'S' | b'I' | b'J' | b'F' | b'D' | b'V') => true,
            _ => false,
        }
    }

    fn is_public_member_resolved(
        &self,
        owner: &str,
        name: &str,
        descriptor: &str,
        is_field: bool,
        is_interface_call: bool,
    ) -> bool {
        if owner.starts_with('[') {
            return !is_field
                && name == "clone"
                && descriptor == "()Ljava/lang/Object;"
                && self.is_public_type_desc(owner);
        }
        if !self.is_public_class(owner) {
            return false;
        }
        let mut q = VecDeque::from([owner]);
        let mut seen: FxHashSet<&str> = FxHashSet::default();
        while let Some(cur) = q.pop_front() {
            if !seen.insert(cur) {
                continue;
            }
            if let Some(&ci) = self.prog_cls_map.get(cur) {
                let cls = &self.program.classes[ci];
                if is_field {
                    if let Some(f) = cls
                        .fields
                        .iter()
                        .find(|f| f.name == name && f.descriptor == descriptor)
                    {
                        return self.is_public_class(cur) && (f.access_flags & ACC_PUBLIC) != 0;
                    }
                } else if let Some(m) = cls
                    .methods
                    .iter()
                    .find(|m| m.name == name && m.descriptor == descriptor)
                {
                    return self.is_public_class(cur) && (m.access_flags & ACC_PUBLIC) != 0;
                }
                if let Some(sup) = &cls.super_name {
                    q.push_back(sup.as_str());
                }
                if is_interface_call {
                    for iface in &cls.interfaces {
                        q.push_back(iface.as_str());
                    }
                }
            } else if let Some(info) = self.ext.classes.get(cur) {
                let flags_opt = if is_field {
                    info.fields
                        .get(&(name.to_owned(), descriptor.to_owned()))
                        .copied()
                } else {
                    info.methods
                        .get(&(name.to_owned(), descriptor.to_owned()))
                        .copied()
                };
                if let Some(mf) = flags_opt {
                    return self.is_public_class(cur) && (mf & ACC_PUBLIC) != 0;
                }
                if let Some(sup) = &info.super_name {
                    q.push_back(sup.as_str());
                }
                if is_interface_call {
                    for iface in &info.interfaces {
                        q.push_back(iface.as_str());
                    }
                }
            } else if cur == "java/lang/Object" && !is_field {
                if matches!(
                    (name, descriptor),
                    ("toString", "()Ljava/lang/String;")
                        | ("hashCode", "()I")
                        | ("equals", "(Ljava/lang/Object;)Z")
                        | ("getClass", "()Ljava/lang/Class;")
                        | ("notify", "()V")
                        | ("notifyAll", "()V")
                        | ("wait", "()V")
                        | ("wait", "(J)V")
                        | ("wait", "(JI)V")
                ) {
                    return true;
                }
            }
        }
        false
    }

    fn is_subtype(&self, sub_internal: &str, sup_internal: &str) -> bool {
        if sub_internal == sup_internal || sup_internal == "java/lang/Object" {
            return true;
        }
        let mut q = VecDeque::from([sub_internal]);
        let mut seen: FxHashSet<&str> = FxHashSet::default();
        while let Some(cur) = q.pop_front() {
            if !seen.insert(cur) {
                continue;
            }
            if cur == sup_internal {
                return true;
            }
            if let Some(&ci) = self.prog_cls_map.get(cur) {
                let c = &self.program.classes[ci];
                if let Some(s) = &c.super_name {
                    q.push_back(s.as_str());
                }
                for iface in &c.interfaces {
                    q.push_back(iface.as_str());
                }
            } else if let Some(info) = self.ext.classes.get(cur) {
                if let Some(s) = &info.super_name {
                    q.push_back(s.as_str());
                }
                for iface in &info.interfaces {
                    q.push_back(iface.as_str());
                }
            }
        }
        false
    }

    fn is_ref_assignable(&self, sub_desc: &str, sup_desc: &str) -> bool {
        if sub_desc == sup_desc || sup_desc == "Ljava/lang/Object;" {
            return true;
        }
        if let (Some(sub_int), Some(sup_int)) = (
            descriptor_to_internal_opt(sub_desc),
            descriptor_to_internal_opt(sup_desc),
        ) {
            return self.is_subtype(sub_int, sup_int);
        }
        false
    }

    fn is_caller_val_assignable(&self, caller_ty: &IrType, expected_desc: &str) -> bool {
        match expected_desc.as_bytes().first() {
            Some(b'Z' | b'B' | b'C' | b'S' | b'I') => matches!(caller_ty, IrType::Int),
            Some(b'F') => matches!(caller_ty, IrType::Float),
            Some(b'J') => matches!(caller_ty, IrType::Long),
            Some(b'D') => matches!(caller_ty, IrType::Double),
            Some(b'L' | b'[') => match caller_ty {
                IrType::Null => true,
                IrType::Ref(cd) => self.is_ref_assignable(cd, expected_desc),
                _ => false,
            },
            _ => false,
        }
    }

    fn is_ret_assignable_to_caller(&self, actual_ret: &str, caller_ty: &IrType) -> bool {
        match actual_ret.as_bytes().first() {
            Some(b'Z' | b'B' | b'C' | b'S' | b'I') => matches!(caller_ty, IrType::Int),
            Some(b'F') => matches!(caller_ty, IrType::Float),
            Some(b'J') => matches!(caller_ty, IrType::Long),
            Some(b'D') => matches!(caller_ty, IrType::Double),
            Some(b'L' | b'[') => match caller_ty {
                IrType::Ref(cd) => self.is_ref_assignable(actual_ret, cd),
                _ => false,
            },
            _ => false,
        }
    }
}

#[inline]
fn prim_kind_desc(kind: PrimKind) -> &'static str {
    match kind {
        PrimKind::Int => "I",
        PrimKind::Long => "J",
        PrimKind::Float => "F",
        PrimKind::Double => "D",
    }
}

#[inline]
fn unop_src_and_dst_desc(op: UnOp) -> (&'static str, &'static str) {
    match op {
        UnOp::NegInt | UnOp::IntToByte | UnOp::IntToChar | UnOp::IntToShort => ("I", "I"),
        UnOp::NegLong => ("J", "J"),
        UnOp::NegFloat => ("F", "F"),
        UnOp::NegDouble => ("D", "D"),
        UnOp::IntToLong => ("I", "J"),
        UnOp::IntToFloat => ("I", "F"),
        UnOp::IntToDouble => ("I", "D"),
        UnOp::LongToInt => ("J", "I"),
        UnOp::LongToFloat => ("J", "F"),
        UnOp::LongToDouble => ("J", "D"),
        UnOp::FloatToInt => ("F", "I"),
        UnOp::FloatToLong => ("F", "J"),
        UnOp::FloatToDouble => ("F", "D"),
        UnOp::DoubleToInt => ("D", "I"),
        UnOp::DoubleToLong => ("D", "J"),
        UnOp::DoubleToFloat => ("D", "F"),
    }
}

#[inline]
fn insn_code_units(insn: &IrInsn, has_live_dst: bool) -> usize {
    match insn {
        IrInsn::ConstInt { value, .. } => {
            if (-8..=7).contains(value) {
                1
            } else if (-32768..=32767).contains(value) {
                2
            } else {
                3
            }
        }
        IrInsn::ConstLong { value, .. } => {
            if (-8..=7).contains(value) {
                1
            } else if (-32768..=32767).contains(value) {
                2
            } else if i32::try_from(*value).is_ok() {
                3
            } else {
                5
            }
        }
        IrInsn::ConstFloat { .. } => 2,
        IrInsn::ConstDouble { .. } => 2,
        IrInsn::ConstNull { .. } | IrInsn::Copy { .. } | IrInsn::Unary { .. } => 1,
        IrInsn::ConstString { .. }
        | IrInsn::ConstClass { .. }
        | IrInsn::Binary { .. }
        | IrInsn::CmpLong { .. }
        | IrInsn::CmpFloat { .. }
        | IrInsn::CmpDouble { .. }
        | IrInsn::GetStatic { .. }
        | IrInsn::PutStatic { .. }
        | IrInsn::GetField { .. }
        | IrInsn::PutField { .. }
        | IrInsn::NewInstance { .. }
        | IrInsn::NewArray { .. }
        | IrInsn::CheckCast { .. }
        | IrInsn::InstanceOf { .. } => 2,
        IrInsn::Invoke { .. } => 3 + usize::from(has_live_dst),
        _ => 2,
    }
}

#[inline]
fn is_heavy_insn(insn: &IrInsn) -> bool {
    matches!(
        insn,
        IrInsn::Invoke { .. }
            | IrInsn::NewInstance { .. }
            | IrInsn::CheckCast { .. }
            | IrInsn::InstanceOf { .. }
            | IrInsn::GetField { .. }
            | IrInsn::PutField { .. }
            | IrInsn::GetStatic { .. }
            | IrInsn::PutStatic { .. }
            | IrInsn::ConstString { .. }
            | IrInsn::NewArray { .. }
    )
}

#[inline]
fn is_bare_const_no_hot_string(insn: &IrInsn) -> bool {
    matches!(
        insn,
        IrInsn::ConstInt { .. }
            | IrInsn::ConstLong { .. }
            | IrInsn::ConstFloat { .. }
            | IrInsn::ConstDouble { .. }
            | IrInsn::ConstNull { .. }
    )
}

#[inline]
fn is_stmt_slice_allowed(
    insn: &IrInsn,
    init_this: Option<ValueId>,
    env: &OutlinerEnv<'_>,
) -> bool {
    if let Some(tv) = init_this {
        let mut uses_this = false;
        visit_insn_uses(insn, |v| {
            if v == tv {
                uses_this = true;
            }
        });
        if uses_this {
            return false;
        }
    }
    match insn {
        IrInsn::ConstInt { .. }
        | IrInsn::ConstLong { .. }
        | IrInsn::ConstFloat { .. }
        | IrInsn::ConstDouble { .. }
        | IrInsn::ConstNull { .. }
        | IrInsn::Copy { .. }
        | IrInsn::Unary { .. }
        | IrInsn::Binary { .. }
        | IrInsn::CmpLong { .. }
        | IrInsn::CmpFloat { .. }
        | IrInsn::CmpDouble { .. } => true,
        IrInsn::ConstMethodType { .. } | IrInsn::ConstMethodHandle { .. } => false,
        IrInsn::ConstString { value, .. } => env.hot_const_strings.contains(value),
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
        } => env.is_public_type_desc(descriptor),
        IrInsn::NewInstance { class_desc, .. } => env.is_public_type_desc(class_desc),
        IrInsn::GetStatic {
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
        }
        | IrInsn::GetField {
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
        } => {
            env.is_public_type_desc(descriptor)
                && env.is_public_member_resolved(owner, name, descriptor, true, false)
        }
        IrInsn::Invoke {
            kind,
            owner,
            name,
            descriptor,
            ..
        } => match kind {
            DexInvokeKind::Super | DexInvokeKind::Polymorphic => false,
            DexInvokeKind::Direct => {
                name == "<init>"
                    && env.is_public_class(owner)
                    && env.is_public_member_resolved(owner, name, descriptor, false, false)
            }
            DexInvokeKind::Static | DexInvokeKind::Virtual | DexInvokeKind::Interface => {
                let is_iface = *kind == DexInvokeKind::Interface;
                if let Some((ps, ret)) = parse_method_descriptor(descriptor) {
                    env.is_public_member_resolved(owner, name, descriptor, false, is_iface)
                        && ps.into_iter().all(|p| env.is_public_type_desc(p))
                        && env.is_public_type_desc(ret)
                } else {
                    false
                }
            }
        },
        IrInsn::Param { .. }
        | IrInsn::MoveException { .. }
        | IrInsn::ArrayGet { .. }
        | IrInsn::ArrayPut { .. }
        | IrInsn::ArrayLength { .. }
        | IrInsn::MonitorEnter { .. }
        | IrInsn::MonitorExit { .. }
        | IrInsn::InvokeDynamic { .. } => false,
    }
}

fn merge_param_desc(cur: &mut Option<String>, required: &str) -> bool {
    match cur {
        None => {
            *cur = Some(required.to_owned());
            true
        }
        Some(existing) if existing == required => true,
        Some(existing)
            if existing == "Ljava/lang/Object;"
                && (required.starts_with('L') || required.starts_with('[')) =>
        {
            *existing = required.to_owned();
            true
        }
        Some(existing)
            if required == "Ljava/lang/Object;"
                && (existing.starts_with('L') || existing.starts_with('[')) =>
        {
            true
        }
        Some(_) => false,
    }
}

fn infer_def_ret_desc(insn: &IrInsn) -> Option<String> {
    match insn {
        IrInsn::NewInstance { class_desc, .. } => Some(class_desc.clone()),
        IrInsn::NewArray { array_desc, .. } => Some(array_desc.clone()),
        IrInsn::ConstString { .. } => Some("Ljava/lang/String;".to_owned()),
        IrInsn::ConstClass { .. } => Some("Ljava/lang/Class;".to_owned()),
        IrInsn::CheckCast { type_desc, .. } => Some(type_desc.clone()),
        IrInsn::InstanceOf { .. } => Some("Z".to_owned()),
        IrInsn::GetStatic { descriptor, .. } | IrInsn::GetField { descriptor, .. } => {
            Some(descriptor.clone())
        }
        IrInsn::Binary { kind, .. } => Some(prim_kind_desc(*kind).to_owned()),
        IrInsn::Unary { op, .. } => Some(unop_src_and_dst_desc(*op).1.to_owned()),
        IrInsn::CmpLong { .. } | IrInsn::CmpFloat { .. } | IrInsn::CmpDouble { .. } => {
            Some("I".to_owned())
        }
        IrInsn::Invoke { descriptor, .. } => {
            let (_, ret) = parse_method_descriptor(descriptor)?;
            if ret == "V" {
                None
            } else {
                Some(ret.to_owned())
            }
        }
        _ => None,
    }
}

#[inline]
fn slice_def_if_emitted(insn: &IrInsn, uses: &[u32]) -> Option<ValueId> {
    match insn {
        IrInsn::Invoke { dst: Some(d), .. } => {
            if uses.get(d.0 as usize).copied().unwrap_or(0) > 0 {
                Some(*d)
            } else {
                None
            }
        }
        other => insn_def(other),
    }
}

fn fingerprint_slice(
    blk: &BasicBlock,
    start: usize,
    end: usize,
    defs: &[u32],
    uses: &[u32],
) -> Option<u64> {
    if is_bare_const_no_hot_string(&blk.insns[start].insn) {
        return None;
    }
    let slice = &blk.insns[start..=end];
    if slice.len() > MAX_OUTLINE_WINDOW {
        return None;
    }

    let mut live_in_vals = [ValueId(0); 5];
    let mut live_in_len = 0usize;
    let mut def_vals = [ValueId(0); MAX_OUTLINE_WINDOW];
    let mut def_insns: [Option<&IrInsn>; MAX_OUTLINE_WINDOW] = [None; MAX_OUTLINE_WINDOW];
    let mut def_in_slice_uses = [0u32; MAX_OUTLINE_WINDOW];
    let mut uninit_flags = [false; MAX_OUTLINE_WINDOW];
    let mut def_emitted = [false; MAX_OUTLINE_WINDOW];
    let mut def_len = 0usize;
    let mut heavy = 0usize;

    let find_def = |v: ValueId, arr: &[ValueId; MAX_OUTLINE_WINDOW], len: usize| -> Option<usize> {
        (0..len).find(|&i| arr[i] == v)
    };
    let find_in = |v: ValueId, arr: &[ValueId; 5], len: usize| -> Option<usize> {
        (0..len).find(|&i| arr[i] == v)
    };

    for stmt in slice {
        let insn = &stmt.insn;
        if is_heavy_insn(insn) {
            heavy += 1;
        }
        match insn {
            IrInsn::Invoke {
                kind: DexInvokeKind::Direct,
                name,
                args,
                ..
            } if name == "<init>" => {
                let obj = *args.first()?;
                let dk = find_def(obj, &def_vals, def_len)?;
                if !uninit_flags[dk] {
                    return None;
                }
                uninit_flags[dk] = false;
                for &a in &args[1..] {
                    if let Some(ak) = find_def(a, &def_vals, def_len)
                        && uninit_flags[ak]
                    {
                        return None;
                    }
                }
            }
            _ => {
                let mut touches_uninit = false;
                visit_insn_uses(insn, |v| {
                    if let Some(dk) = find_def(v, &def_vals, def_len)
                        && uninit_flags[dk]
                    {
                        touches_uninit = true;
                    }
                });
                if touches_uninit {
                    return None;
                }
            }
        }

        let mut overflow = false;
        visit_insn_uses(insn, |v| {
            if overflow {
                return;
            }
            if let Some(dk) = find_def(v, &def_vals, def_len) {
                def_in_slice_uses[dk] += 1;
            } else if find_in(v, &live_in_vals, live_in_len).is_none() {
                if live_in_len >= 5 {
                    overflow = true;
                } else {
                    live_in_vals[live_in_len] = v;
                    live_in_len += 1;
                }
            }
        });
        if overflow {
            return None;
        }

        if let Some(d) = insn_def(insn) {
            if find_in(d, &live_in_vals, live_in_len).is_some()
                || find_def(d, &def_vals, def_len).is_some()
                || def_len >= MAX_OUTLINE_WINDOW
            {
                return None;
            }
            def_vals[def_len] = d;
            def_insns[def_len] = Some(insn);
            uninit_flags[def_len] = matches!(insn, IrInsn::NewInstance { .. });
            def_emitted[def_len] = slice_def_if_emitted(insn, uses).is_some();
            def_len += 1;
        }
    }
    if heavy < 2 || uninit_flags[..def_len].iter().any(|&u| u) {
        return None;
    }

    let mut live_out: Option<ValueId> = None;
    for dk in 0..def_len {
        let d = def_vals[dk];
        let total_u = uses.get(d.0 as usize).copied().unwrap_or(0);
        if total_u > def_in_slice_uses[dk] {
            if live_out.is_some()
                || defs.get(d.0 as usize).copied().unwrap_or(0) != 1
                || is_bare_const_no_hot_string(def_insns[dk].unwrap())
            {
                return None;
            }
            live_out = Some(d);
        } else if defs.get(d.0 as usize).copied().unwrap_or(0) != 1 {
            return None;
        }
    }

    let n_in = live_in_len as u16;
    let mut def_slots = [0u16; MAX_OUTLINE_WINDOW];
    let mut def_ord = 0u16;
    for dk in 0..def_len {
        if def_emitted[dk] {
            def_slots[dk] = n_in + def_ord;
            def_ord += 1;
        }
    }

    let slot_of = |v: ValueId| -> u16 {
        if let Some(dk) = find_def(v, &def_vals, def_len) {
            def_slots[dk]
        } else if let Some(ik) = find_in(v, &live_in_vals, live_in_len) {
            ik as u16
        } else {
            u16::MAX
        }
    };

    let mut h = rustc_hash::FxHasher::default();
    slice.len().hash(&mut h);
    n_in.hash(&mut h);
    for (i, stmt) in slice.iter().enumerate() {
        let insn = &stmt.insn;
        let is_lo = live_out.is_some_and(|v| insn_def(insn) == Some(v));
        if is_lo {
            (i as u16 + 1000).hash(&mut h);
        }
        match insn {
            IrInsn::ConstInt { value, .. } => {
                1u8.hash(&mut h);
                value.hash(&mut h);
            }
            IrInsn::ConstLong { value, .. } => {
                2u8.hash(&mut h);
                value.hash(&mut h);
            }
            IrInsn::ConstFloat { bits, .. } => {
                3u8.hash(&mut h);
                bits.hash(&mut h);
            }
            IrInsn::ConstDouble { bits, .. } => {
                4u8.hash(&mut h);
                bits.hash(&mut h);
            }
            IrInsn::ConstNull { .. } => 5u8.hash(&mut h),
            IrInsn::ConstString { value, .. } => {
                6u8.hash(&mut h);
                value.hash(&mut h);
            }
            IrInsn::ConstClass { descriptor, .. } => {
                7u8.hash(&mut h);
                descriptor.hash(&mut h);
            }
            IrInsn::Copy { src, kind, .. } => {
                8u8.hash(&mut h);
                slot_of(*src).hash(&mut h);
                kind.hash(&mut h);
            }
            IrInsn::Unary { op, src, .. } => {
                9u8.hash(&mut h);
                op.hash(&mut h);
                slot_of(*src).hash(&mut h);
            }
            IrInsn::Binary { op, kind, lhs, rhs, .. } => {
                10u8.hash(&mut h);
                op.hash(&mut h);
                kind.hash(&mut h);
                slot_of(*lhs).hash(&mut h);
                slot_of(*rhs).hash(&mut h);
            }
            IrInsn::CmpLong { lhs, rhs, .. } => {
                11u8.hash(&mut h);
                slot_of(*lhs).hash(&mut h);
                slot_of(*rhs).hash(&mut h);
            }
            IrInsn::CmpFloat { gt_bias, lhs, rhs, .. } => {
                12u8.hash(&mut h);
                gt_bias.hash(&mut h);
                slot_of(*lhs).hash(&mut h);
                slot_of(*rhs).hash(&mut h);
            }
            IrInsn::CmpDouble { gt_bias, lhs, rhs, .. } => {
                13u8.hash(&mut h);
                gt_bias.hash(&mut h);
                slot_of(*lhs).hash(&mut h);
                slot_of(*rhs).hash(&mut h);
            }
            IrInsn::GetStatic {
                owner,
                name,
                descriptor,
                ..
            } => {
                14u8.hash(&mut h);
                owner.hash(&mut h);
                name.hash(&mut h);
                descriptor.hash(&mut h);
            }
            IrInsn::PutStatic {
                src,
                owner,
                name,
                descriptor,
                ..
            } => {
                15u8.hash(&mut h);
                slot_of(*src).hash(&mut h);
                owner.hash(&mut h);
                name.hash(&mut h);
                descriptor.hash(&mut h);
            }
            IrInsn::GetField {
                object,
                owner,
                name,
                descriptor,
                ..
            } => {
                16u8.hash(&mut h);
                slot_of(*object).hash(&mut h);
                owner.hash(&mut h);
                name.hash(&mut h);
                descriptor.hash(&mut h);
            }
            IrInsn::PutField {
                src,
                object,
                owner,
                name,
                descriptor,
                ..
            } => {
                17u8.hash(&mut h);
                slot_of(*src).hash(&mut h);
                slot_of(*object).hash(&mut h);
                owner.hash(&mut h);
                name.hash(&mut h);
                descriptor.hash(&mut h);
            }
            IrInsn::NewInstance { class_desc, .. } => {
                18u8.hash(&mut h);
                class_desc.hash(&mut h);
            }
            IrInsn::NewArray {
                len, array_desc, ..
            } => {
                19u8.hash(&mut h);
                slot_of(*len).hash(&mut h);
                array_desc.hash(&mut h);
            }
            IrInsn::CheckCast {
                value, type_desc, ..
            } => {
                20u8.hash(&mut h);
                slot_of(*value).hash(&mut h);
                type_desc.hash(&mut h);
            }
            IrInsn::InstanceOf {
                value, type_desc, ..
            } => {
                21u8.hash(&mut h);
                slot_of(*value).hash(&mut h);
                type_desc.hash(&mut h);
            }
            IrInsn::Invoke {
                dst,
                kind,
                owner,
                name,
                descriptor,
                args,
            } => {
                22u8.hash(&mut h);
                let live_d = dst.is_some_and(|d| {
                    uses.get(d.0 as usize).copied().unwrap_or(0) > 0
                });
                live_d.hash(&mut h);
                kind.hash(&mut h);
                owner.hash(&mut h);
                name.hash(&mut h);
                descriptor.hash(&mut h);
                for a in args {
                    slot_of(*a).hash(&mut h);
                }
            }
            _ => return None,
        }
    }
    Some(h.finish())
}

fn extract_slice(
    m: &IrMethod,
    blk: &BasicBlock,
    start: usize,
    end: usize,
    defs: &[u32],
    uses: &[u32],
    env: &OutlinerEnv<'_>,
) -> Option<SliceExtraction> {
    if is_bare_const_no_hot_string(&blk.insns[start].insn) {
        return None;
    }
    let slice = &blk.insns[start..=end];
    let mut live_in_slot: FxHashMap<ValueId, u16> = FxHashMap::default();
    let mut live_ins: Vec<ValueId> = Vec::new();
    let mut defined_in_slice: FxHashSet<ValueId> = FxHashSet::default();
    let mut in_slice_uses: FxHashMap<ValueId, u32> = FxHashMap::default();
    let mut uninit_vals: FxHashSet<ValueId> = FxHashSet::default();
    let mut heavy = 0usize;

    for stmt in slice {
        let insn = &stmt.insn;
        if is_heavy_insn(insn) {
            heavy += 1;
        }
        match insn {
            IrInsn::Invoke {
                kind: DexInvokeKind::Direct,
                name,
                args,
                ..
            } if name == "<init>" => {
                let obj = *args.first()?;
                if !uninit_vals.remove(&obj) {
                    return None;
                }
                for &a in &args[1..] {
                    if uninit_vals.contains(&a) {
                        return None;
                    }
                }
            }
            _ => {
                let mut bad_uninit = false;
                visit_insn_uses(insn, |v| {
                    if uninit_vals.contains(&v) {
                        bad_uninit = true;
                    }
                });
                if bad_uninit {
                    return None;
                }
            }
        }
        visit_insn_uses(insn, |v| {
            if defined_in_slice.contains(&v) {
                *in_slice_uses.entry(v).or_insert(0) += 1;
            } else if !live_in_slot.contains_key(&v) {
                let idx = live_ins.len() as u16;
                live_in_slot.insert(v, idx);
                live_ins.push(v);
            }
        });
        if let Some(d) = insn_def(insn) {
            if live_in_slot.contains_key(&d) || !defined_in_slice.insert(d) {
                return None;
            }
            if matches!(insn, IrInsn::NewInstance { .. }) {
                uninit_vals.insert(d);
            }
        }
    }
    if heavy < 2 || !uninit_vals.is_empty() || live_ins.len() > 5 {
        return None;
    }

    let mut live_out: Option<(usize, ValueId, &IrInsn)> = None;
    for (idx, stmt) in slice.iter().enumerate() {
        if let Some(d) = insn_def(&stmt.insn) {
            let total_u = uses.get(d.0 as usize).copied().unwrap_or(0);
            let inner_u = in_slice_uses.get(&d).copied().unwrap_or(0);
            if total_u > inner_u {
                if live_out.is_some()
                    || defs.get(d.0 as usize).copied().unwrap_or(0) != 1
                    || is_bare_const_no_hot_string(&stmt.insn)
                {
                    return None;
                }
                live_out = Some((idx, d, &stmt.insn));
            } else if defs.get(d.0 as usize).copied().unwrap_or(0) != 1 {
                return None;
            }
        }
    }

    // Infer exact DEX descriptors for each live-in solely from slice use sites.
    let mut param_req: Vec<Option<String>> = vec![None; live_ins.len()];
    let mut check_live_in_req = |v: ValueId, req_desc: &str| -> bool {
        if let Some(&pi) = live_in_slot.get(&v) {
            merge_param_desc(&mut param_req[pi as usize], req_desc)
        } else {
            true
        }
    };

    for stmt in slice {
        match &stmt.insn {
            IrInsn::Copy { src, .. } => {
                if live_in_slot.contains_key(src) {
                    return None;
                }
            }
            IrInsn::Unary { op, src, .. } => {
                if !check_live_in_req(*src, unop_src_and_dst_desc(*op).0) {
                    return None;
                }
            }
            IrInsn::Binary { kind, lhs, rhs, .. } => {
                let d = prim_kind_desc(*kind);
                if !check_live_in_req(*lhs, d) || !check_live_in_req(*rhs, d) {
                    return None;
                }
            }
            IrInsn::CmpLong { lhs, rhs, .. } => {
                if !check_live_in_req(*lhs, "J") || !check_live_in_req(*rhs, "J") {
                    return None;
                }
            }
            IrInsn::CmpFloat { lhs, rhs, .. } => {
                if !check_live_in_req(*lhs, "F") || !check_live_in_req(*rhs, "F") {
                    return None;
                }
            }
            IrInsn::CmpDouble { lhs, rhs, .. } => {
                if !check_live_in_req(*lhs, "D") || !check_live_in_req(*rhs, "D") {
                    return None;
                }
            }
            IrInsn::PutStatic {
                src, descriptor, ..
            } => {
                if !check_live_in_req(*src, descriptor) {
                    return None;
                }
            }
            IrInsn::GetField { object, owner, .. } => {
                let od = format!("L{owner};");
                if !check_live_in_req(*object, &od) {
                    return None;
                }
            }
            IrInsn::PutField {
                src,
                object,
                owner,
                descriptor,
                ..
            } => {
                let od = format!("L{owner};");
                if !check_live_in_req(*object, &od) || !check_live_in_req(*src, descriptor) {
                    return None;
                }
            }
            IrInsn::NewArray { len, .. } => {
                if !check_live_in_req(*len, "I") {
                    return None;
                }
            }
            IrInsn::CheckCast { value, .. } | IrInsn::InstanceOf { value, .. } => {
                if !check_live_in_req(*value, "Ljava/lang/Object;") {
                    return None;
                }
            }
            IrInsn::Invoke {
                kind,
                owner,
                descriptor,
                args,
                ..
            } => {
                let (params, _) = parse_method_descriptor(descriptor)?;
                let arg_base = usize::from(*kind != DexInvokeKind::Static);
                if args.len() != arg_base + params.len() {
                    return None;
                }
                if arg_base == 1 {
                    let recv_desc = if owner.starts_with('[') {
                        owner.clone()
                    } else {
                        format!("L{owner};")
                    };
                    if !check_live_in_req(args[0], &recv_desc) {
                        return None;
                    }
                }
                for (pi, pdesc) in params.iter().enumerate() {
                    if !check_live_in_req(args[arg_base + pi], pdesc) {
                        return None;
                    }
                }
            }
            _ => {}
        }
    }

    let mut param_descs = Vec::with_capacity(live_ins.len());
    let mut param_slots = 0usize;
    for (pi, req_opt) in param_req.into_iter().enumerate() {
        let pdesc = req_opt?;
        if !env.is_public_type_desc(&pdesc) {
            return None;
        }
        let caller_ty = m.value_types.get(live_ins[pi].0 as usize)?;
        if !env.is_caller_val_assignable(caller_ty, &pdesc) {
            return None;
        }
        param_slots += if matches!(pdesc.as_str(), "J" | "D") {
            2
        } else {
            1
        };
        param_descs.push(pdesc);
    }
    if param_slots > 5 {
        return None;
    }

    let (live_out_op_idx, live_out_val, ret_desc) = if let Some((idx, lo_v, lo_insn)) = live_out {
        let rdesc = infer_def_ret_desc(lo_insn)?;
        if !env.is_public_type_desc(&rdesc) {
            return None;
        }
        let caller_ret_ty = m.value_types.get(lo_v.0 as usize)?;
        if !env.is_ret_assignable_to_caller(&rdesc, caller_ret_ty) {
            return None;
        }
        (Some(idx), Some(lo_v), rdesc)
    } else {
        (None, None, "V".to_owned())
    };

    let n_in = live_ins.len() as u16;
    let mut slot_of = live_in_slot;
    let mut def_ord = 0u16;
    for stmt in slice {
        if let Some(d) = slice_def_if_emitted(&stmt.insn, uses) {
            slot_of.insert(d, n_in + def_ord);
            def_ord += 1;
        }
    }

    let mut ops = Vec::with_capacity(slice.len());
    let mut orig_units = 0usize;
    for stmt in slice {
        let live_d = insn_def(&stmt.insn).is_some_and(|d| {
            uses.get(d.0 as usize).copied().unwrap_or(0) > 0
        });
        orig_units += insn_code_units(&stmt.insn, live_d);
        let op = match &stmt.insn {
            IrInsn::ConstInt { value, .. } => OutlineOp::ConstInt { value: *value },
            IrInsn::ConstLong { value, .. } => OutlineOp::ConstLong { value: *value },
            IrInsn::ConstFloat { bits, .. } => OutlineOp::ConstFloat { bits: *bits },
            IrInsn::ConstDouble { bits, .. } => OutlineOp::ConstDouble { bits: *bits },
            IrInsn::ConstNull { .. } => OutlineOp::ConstNull,
            IrInsn::ConstString { value, .. } => OutlineOp::ConstString {
                value: value.clone(),
            },
            IrInsn::ConstClass { descriptor, .. } => OutlineOp::ConstClass {
                descriptor: descriptor.clone(),
            },
            IrInsn::Copy { src, kind, .. } => OutlineOp::Copy {
                src: slot_of[src],
                kind: *kind,
            },
            IrInsn::Unary { op, src, .. } => OutlineOp::Unary {
                op: *op,
                src: slot_of[src],
            },
            IrInsn::Binary {
                op, kind, lhs, rhs, ..
            } => OutlineOp::Binary {
                op: *op,
                kind: *kind,
                lhs: slot_of[lhs],
                rhs: slot_of[rhs],
            },
            IrInsn::CmpLong { lhs, rhs, .. } => OutlineOp::CmpLong {
                lhs: slot_of[lhs],
                rhs: slot_of[rhs],
            },
            IrInsn::CmpFloat {
                gt_bias, lhs, rhs, ..
            } => OutlineOp::CmpFloat {
                gt_bias: *gt_bias,
                lhs: slot_of[lhs],
                rhs: slot_of[rhs],
            },
            IrInsn::CmpDouble {
                gt_bias, lhs, rhs, ..
            } => OutlineOp::CmpDouble {
                gt_bias: *gt_bias,
                lhs: slot_of[lhs],
                rhs: slot_of[rhs],
            },
            IrInsn::GetStatic {
                owner,
                name,
                descriptor,
                kind,
                ..
            } => OutlineOp::GetStatic {
                owner: owner.clone(),
                name: name.clone(),
                descriptor: descriptor.clone(),
                kind: *kind,
            },
            IrInsn::PutStatic {
                src,
                owner,
                name,
                descriptor,
                kind,
            } => OutlineOp::PutStatic {
                src: slot_of[src],
                owner: owner.clone(),
                name: name.clone(),
                descriptor: descriptor.clone(),
                kind: *kind,
            },
            IrInsn::GetField {
                object,
                owner,
                name,
                descriptor,
                kind,
                ..
            } => OutlineOp::GetField {
                object: slot_of[object],
                owner: owner.clone(),
                name: name.clone(),
                descriptor: descriptor.clone(),
                kind: *kind,
            },
            IrInsn::PutField {
                src,
                object,
                owner,
                name,
                descriptor,
                kind,
            } => OutlineOp::PutField {
                src: slot_of[src],
                object: slot_of[object],
                owner: owner.clone(),
                name: name.clone(),
                descriptor: descriptor.clone(),
                kind: *kind,
            },
            IrInsn::NewInstance { class_desc, .. } => OutlineOp::NewInstance {
                class_desc: class_desc.clone(),
            },
            IrInsn::NewArray {
                len, array_desc, ..
            } => OutlineOp::NewArray {
                len: slot_of[len],
                array_desc: array_desc.clone(),
            },
            IrInsn::CheckCast {
                value, type_desc, ..
            } => OutlineOp::CheckCast {
                value: slot_of[value],
                type_desc: type_desc.clone(),
            },
            IrInsn::InstanceOf {
                value, type_desc, ..
            } => OutlineOp::InstanceOf {
                value: slot_of[value],
                type_desc: type_desc.clone(),
            },
            IrInsn::Invoke {
                dst,
                kind,
                owner,
                name,
                descriptor,
                args,
            } => OutlineOp::Invoke {
                has_dst: dst.is_some_and(|d| uses.get(d.0 as usize).copied().unwrap_or(0) > 0),
                kind: *kind,
                owner: owner.clone(),
                name: name.clone(),
                descriptor: descriptor.clone(),
                args: args.iter().map(|a| slot_of[a]).collect(),
            },
            _ => return None,
        };
        ops.push(op);
    }

    let call_units = 3 + usize::from(live_out_val.is_some());
    if orig_units < call_units + 2 {
        return None;
    }

    Some(SliceExtraction {
        key: OutlineKey {
            ops,
            param_descs,
            ret_desc,
            live_out_op_idx,
        },
        live_ins,
        live_out: live_out_val,
        orig_units,
        call_units,
    })
}

fn build_outlined_method(name: &str, key: &OutlineKey) -> IrMethod {
    let mut value_types: Vec<IrType> = Vec::new();
    let mut insns: Vec<Stmt> = Vec::with_capacity(key.param_descs.len() + key.ops.len());
    let mut slot_vals: Vec<ValueId> = Vec::with_capacity(key.param_descs.len() + key.ops.len());

    let mut cur_slot = 0u16;
    for pdesc in &key.param_descs {
        let ty = IrType::from_descriptor(pdesc)
            .unwrap_or_else(|| IrType::Ref("Ljava/lang/Object;".to_owned()));
        let wide = ty.is_wide();
        let pv = alloc_ir_val(ty.clone(), &mut value_types);
        insns.push(Stmt {
            line: None,
            insn: IrInsn::Param {
                dst: pv,
                slot_offset: cur_slot,
                ty,
            },
        });
        slot_vals.push(pv);
        cur_slot += if wide { 2 } else { 1 };
    }
    let ins_size = cur_slot;

    let mut ret_val = None;
    for (op_idx, op) in key.ops.iter().enumerate() {
        let insn = match op {
            OutlineOp::ConstInt { value } => {
                let d = alloc_ir_val(IrType::Int, &mut value_types);
                slot_vals.push(d);
                IrInsn::ConstInt {
                    dst: d,
                    value: *value,
                }
            }
            OutlineOp::ConstLong { value } => {
                let d = alloc_ir_val(IrType::Long, &mut value_types);
                slot_vals.push(d);
                IrInsn::ConstLong {
                    dst: d,
                    value: *value,
                }
            }
            OutlineOp::ConstFloat { bits } => {
                let d = alloc_ir_val(IrType::Float, &mut value_types);
                slot_vals.push(d);
                IrInsn::ConstFloat { dst: d, bits: *bits }
            }
            OutlineOp::ConstDouble { bits } => {
                let d = alloc_ir_val(IrType::Double, &mut value_types);
                slot_vals.push(d);
                IrInsn::ConstDouble { dst: d, bits: *bits }
            }
            OutlineOp::ConstNull => {
                let d = alloc_ir_val(IrType::Null, &mut value_types);
                slot_vals.push(d);
                IrInsn::ConstNull { dst: d }
            }
            OutlineOp::ConstString { value } => {
                let d = alloc_ir_val(IrType::Ref("Ljava/lang/String;".to_owned()), &mut value_types);
                slot_vals.push(d);
                IrInsn::ConstString {
                    dst: d,
                    value: value.clone(),
                }
            }
            OutlineOp::ConstClass { descriptor } => {
                let d = alloc_ir_val(IrType::Ref("Ljava/lang/Class;".to_owned()), &mut value_types);
                slot_vals.push(d);
                IrInsn::ConstClass {
                    dst: d,
                    descriptor: descriptor.clone(),
                }
            }
            OutlineOp::Copy { src, kind } => {
                let s = slot_vals[*src as usize];
                let d = alloc_ir_val(value_types[s.0 as usize].clone(), &mut value_types);
                slot_vals.push(d);
                IrInsn::Copy {
                    dst: d,
                    src: s,
                    kind: *kind,
                }
            }
            OutlineOp::Unary { op, src } => {
                let (_, rdesc) = unop_src_and_dst_desc(*op);
                let ty = IrType::from_descriptor(rdesc).unwrap_or(IrType::Int);
                let d = alloc_ir_val(ty, &mut value_types);
                slot_vals.push(d);
                IrInsn::Unary {
                    dst: d,
                    op: *op,
                    src: slot_vals[*src as usize],
                }
            }
            OutlineOp::Binary { op, kind, lhs, rhs } => {
                let ty = IrType::from_descriptor(prim_kind_desc(*kind)).unwrap_or(IrType::Int);
                let d = alloc_ir_val(ty, &mut value_types);
                slot_vals.push(d);
                IrInsn::Binary {
                    dst: d,
                    op: *op,
                    kind: *kind,
                    lhs: slot_vals[*lhs as usize],
                    rhs: slot_vals[*rhs as usize],
                }
            }
            OutlineOp::CmpLong { lhs, rhs } => {
                let d = alloc_ir_val(IrType::Int, &mut value_types);
                slot_vals.push(d);
                IrInsn::CmpLong {
                    dst: d,
                    lhs: slot_vals[*lhs as usize],
                    rhs: slot_vals[*rhs as usize],
                }
            }
            OutlineOp::CmpFloat { gt_bias, lhs, rhs } => {
                let d = alloc_ir_val(IrType::Int, &mut value_types);
                slot_vals.push(d);
                IrInsn::CmpFloat {
                    dst: d,
                    gt_bias: *gt_bias,
                    lhs: slot_vals[*lhs as usize],
                    rhs: slot_vals[*rhs as usize],
                }
            }
            OutlineOp::CmpDouble { gt_bias, lhs, rhs } => {
                let d = alloc_ir_val(IrType::Int, &mut value_types);
                slot_vals.push(d);
                IrInsn::CmpDouble {
                    dst: d,
                    gt_bias: *gt_bias,
                    lhs: slot_vals[*lhs as usize],
                    rhs: slot_vals[*rhs as usize],
                }
            }
            OutlineOp::GetStatic {
                owner,
                name,
                descriptor,
                kind,
            } => {
                let ty = IrType::from_descriptor(descriptor)
                    .unwrap_or_else(|| IrType::Ref("Ljava/lang/Object;".to_owned()));
                let d = alloc_ir_val(ty, &mut value_types);
                slot_vals.push(d);
                IrInsn::GetStatic {
                    dst: d,
                    owner: owner.clone(),
                    name: name.clone(),
                    descriptor: descriptor.clone(),
                    kind: *kind,
                }
            }
            OutlineOp::PutStatic {
                src,
                owner,
                name,
                descriptor,
                kind,
            } => IrInsn::PutStatic {
                src: slot_vals[*src as usize],
                owner: owner.clone(),
                name: name.clone(),
                descriptor: descriptor.clone(),
                kind: *kind,
            },
            OutlineOp::GetField {
                object,
                owner,
                name,
                descriptor,
                kind,
            } => {
                let ty = IrType::from_descriptor(descriptor)
                    .unwrap_or_else(|| IrType::Ref("Ljava/lang/Object;".to_owned()));
                let d = alloc_ir_val(ty, &mut value_types);
                slot_vals.push(d);
                IrInsn::GetField {
                    dst: d,
                    object: slot_vals[*object as usize],
                    owner: owner.clone(),
                    name: name.clone(),
                    descriptor: descriptor.clone(),
                    kind: *kind,
                }
            }
            OutlineOp::PutField {
                src,
                object,
                owner,
                name,
                descriptor,
                kind,
            } => IrInsn::PutField {
                src: slot_vals[*src as usize],
                object: slot_vals[*object as usize],
                owner: owner.clone(),
                name: name.clone(),
                descriptor: descriptor.clone(),
                kind: *kind,
            },
            OutlineOp::NewInstance { class_desc } => {
                let d = alloc_ir_val(IrType::Ref(class_desc.clone()), &mut value_types);
                slot_vals.push(d);
                IrInsn::NewInstance {
                    dst: d,
                    class_desc: class_desc.clone(),
                }
            }
            OutlineOp::NewArray { len, array_desc } => {
                let d = alloc_ir_val(IrType::Ref(array_desc.clone()), &mut value_types);
                slot_vals.push(d);
                IrInsn::NewArray {
                    dst: d,
                    len: slot_vals[*len as usize],
                    array_desc: array_desc.clone(),
                }
            }
            OutlineOp::CheckCast { value, type_desc } => {
                let d = alloc_ir_val(IrType::Ref(type_desc.clone()), &mut value_types);
                slot_vals.push(d);
                IrInsn::CheckCast {
                    dst: d,
                    value: slot_vals[*value as usize],
                    type_desc: type_desc.clone(),
                }
            }
            OutlineOp::InstanceOf { value, type_desc } => {
                let d = alloc_ir_val(IrType::Int, &mut value_types);
                slot_vals.push(d);
                IrInsn::InstanceOf {
                    dst: d,
                    value: slot_vals[*value as usize],
                    type_desc: type_desc.clone(),
                }
            }
            OutlineOp::Invoke {
                has_dst,
                kind,
                owner,
                name,
                descriptor,
                args,
            } => {
                let dst = if *has_dst {
                    let (_, ret) = parse_method_descriptor(descriptor).unwrap();
                    let ty = IrType::from_descriptor(ret)
                        .unwrap_or_else(|| IrType::Ref("Ljava/lang/Object;".to_owned()));
                    let d = alloc_ir_val(ty, &mut value_types);
                    slot_vals.push(d);
                    Some(d)
                } else {
                    None
                };
                IrInsn::Invoke {
                    dst,
                    kind: *kind,
                    owner: owner.clone(),
                    name: name.clone(),
                    descriptor: descriptor.clone(),
                    args: args.iter().map(|&s| slot_vals[s as usize]).collect(),
                }
            }
        };
        if key.live_out_op_idx == Some(op_idx) {
            ret_val = insn_def(&insn);
        }
        insns.push(Stmt { line: Some(op_idx as u32 + 1), insn });
    }

    let term = if key.ret_desc == "V" {
        Terminator::Return(None, None)
    } else {
        Terminator::Return(ret_val, None)
    };

    IrMethod {
        access_flags: ACC_PUBLIC | ACC_STATIC | ACC_SYNTHETIC,
        name: name.to_owned(),
        descriptor: key.method_descriptor(),
        exceptions: Vec::new(),
        signature: None,
        annotations: Vec::new(),
        annotation_default: None,
        parameter_annotations: Vec::new(),
        keep_flags: KeepFlags::REACHABLE | KeepFlags::SYNTHESIZED | KeepFlags::OUTLINE,
        mapped_lines: Vec::new(),
        blocks: vec![BasicBlock {
            id: BlockId(0),
            insns,
            terminator: term,
            catch_handlers: Vec::new(),
        }],
        value_types,
        ins_size,
    }
}

/// Extract repeated verifier-safe basic-block instruction sequences into `$r8x$Outline$*` helpers.
pub fn outline_repeated_sequences(program: &mut IrProgram, ext: &ExternalHierarchy) {
    if program.classes.is_empty() {
        return;
    }

    // Collect hot constant strings occurring >= 6 times.
    let string_counts: FxHashMap<&str, usize> = program
        .classes
        .par_iter()
        .fold(
            || FxHashMap::<&str, usize>::default(),
            |mut counts, cls| {
                if cls.keep_flags.contains(KeepFlags::OUTLINE) {
                    return counts;
                }
                for m in &cls.methods {
                    for blk in &m.blocks {
                        for stmt in &blk.insns {
                            if let IrInsn::ConstString { value, .. } = &stmt.insn {
                                *counts.entry(value.as_str()).or_insert(0) += 1;
                            }
                        }
                    }
                }
                counts
            },
        )
        .reduce(
            || FxHashMap::default(),
            |mut a, b| {
                for (k, v) in b {
                    *a.entry(k).or_insert(0) += v;
                }
                a
            },
        );
    let hot_const_strings: FxHashSet<String> = string_counts
        .into_iter()
        .filter(|&(_, cnt)| cnt >= HOT_STRING_THRESHOLD)
        .map(|(s, _)| s.to_owned())
        .collect();

    let mut pub_classes: FxHashSet<&str> = FxHashSet::default();
    let mut prog_cls_map: FxHashMap<&str, usize> =
        FxHashMap::with_capacity_and_hasher(program.classes.len(), Default::default());
    for (ci, cls) in program.classes.iter().enumerate() {
        prog_cls_map.insert(cls.name.as_str(), ci);
        if (cls.access_flags & ACC_PUBLIC) != 0 {
            pub_classes.insert(cls.name.as_str());
        }
    }
    for (name, info) in &ext.classes {
        if (info.access_flags & ACC_PUBLIC) != 0 {
            pub_classes.insert(name.as_str());
        }
    }
    let env = OutlinerEnv {
        pub_classes,
        prog_cls_map,
        program,
        ext,
        hot_const_strings,
    };

    // Sub-pass 1: Parallel `u64` fingerprint scan (zero heap allocations for unique slices).
    let fp_counts: FxHashMap<u64, u32> = program
        .classes
        .par_iter()
        .fold(
            || FxHashMap::<u64, u32>::default(),
            |mut acc, cls| {
                if cls.keep_flags.contains(KeepFlags::OUTLINE) {
                    return acc;
                }
                for m in &cls.methods {
                    if m.name == "<clinit>"
                        || m.blocks.is_empty()
                        || !m.blocks.iter().any(|b| b.insns.len() >= MIN_OUTLINE_WINDOW)
                    {
                        continue;
                    }
                    let init_this = if m.name == "<init>" {
                        m.blocks[0].insns.iter().find_map(|s| match s.insn {
                            IrInsn::Param {
                                dst,
                                slot_offset: 0,
                                ..
                            } => Some(dst),
                            _ => None,
                        })
                    } else {
                        None
                    };
                    let defs = count_value_defs(m);
                    let uses = count_value_uses(m);
                    for blk in &m.blocks {
                        if blk.insns.len() < MIN_OUTLINE_WINDOW {
                            continue;
                        }
                        let allowed: Vec<bool> = blk
                            .insns
                            .iter()
                            .map(|s| is_stmt_slice_allowed(&s.insn, init_this, &env))
                            .collect();
                        let len = blk.insns.len();
                        for start in 0..len {
                            if !allowed[start] {
                                continue;
                            }
                            for wlen in MIN_OUTLINE_WINDOW..=MAX_OUTLINE_WINDOW {
                                let end = start + wlen - 1;
                                if end >= len || !allowed[end] {
                                    break;
                                }
                                if let Some(fp) = fingerprint_slice(blk, start, end, &defs, &uses) {
                                    let e = acc.entry(fp).or_insert(0);
                                    *e = e.saturating_add(1);
                                }
                            }
                        }
                    }
                }
                acc
            },
        )
        .reduce(
            || FxHashMap::default(),
            |mut a, b| {
                for (k, v) in b {
                    let e = a.entry(k).or_insert(0);
                    *e = e.saturating_add(v);
                }
                a
            },
        );

    let hot_fps: FxHashSet<u64> = fp_counts
        .into_iter()
        .filter(|&(_, c)| c >= MIN_OUTLINE_OCCURRENCES)
        .map(|(fp, _)| fp)
        .collect();
    if hot_fps.is_empty() {
        return;
    }

    // Sub-pass 2: Parallel exact slice extraction ONLY for `hot_fps` windows.
    let matches: Vec<MatchInstance> = program
        .classes
        .par_iter()
        .enumerate()
        .flat_map_iter(|(ci, cls)| {
            let mut local_matches = Vec::new();
            if cls.keep_flags.contains(KeepFlags::OUTLINE) {
                return local_matches;
            }
            for (mi, m) in cls.methods.iter().enumerate() {
                if m.name == "<clinit>"
                    || m.blocks.is_empty()
                    || !m.blocks.iter().any(|b| b.insns.len() >= MIN_OUTLINE_WINDOW)
                {
                    continue;
                }
                let init_this = if m.name == "<init>" {
                    m.blocks[0].insns.iter().find_map(|s| match s.insn {
                        IrInsn::Param {
                            dst,
                            slot_offset: 0,
                            ..
                        } => Some(dst),
                        _ => None,
                    })
                } else {
                    None
                };
                let defs = count_value_defs(m);
                let uses = count_value_uses(m);
                for (bi, blk) in m.blocks.iter().enumerate() {
                    if blk.insns.len() < MIN_OUTLINE_WINDOW {
                        continue;
                    }
                    let allowed: Vec<bool> = blk
                        .insns
                        .iter()
                        .map(|s| is_stmt_slice_allowed(&s.insn, init_this, &env))
                        .collect();
                    let len = blk.insns.len();
                    for start in 0..len {
                        if !allowed[start] {
                            continue;
                        }
                        for wlen in MIN_OUTLINE_WINDOW..=MAX_OUTLINE_WINDOW {
                            let end = start + wlen - 1;
                            if end >= len || !allowed[end] {
                                break;
                            }
                            if let Some(fp) = fingerprint_slice(blk, start, end, &defs, &uses)
                                && hot_fps.contains(&fp)
                                && let Some(ext_s) =
                                    extract_slice(m, blk, start, end, &defs, &uses, &env)
                            {
                                local_matches.push(MatchInstance {
                                    key: ext_s.key,
                                    cls_idx: ci,
                                    meth_idx: mi,
                                    blk_idx: bi,
                                    start,
                                    end,
                                    live_ins: ext_s.live_ins,
                                    live_out: ext_s.live_out,
                                    orig_units: ext_s.orig_units,
                                    call_units: ext_s.call_units,
                                });
                            }
                        }
                    }
                }
            }
            local_matches
        })
        .collect();

    if matches.is_empty() {
        return;
    }

    // Sub-pass 3: Intern keys, filter profitable candidates, greedily resolve overlaps per block.
    let mut key_to_id: FxHashMap<OutlineKey, usize> = FxHashMap::default();
    let mut keys: Vec<(OutlineKey, usize, usize)> = Vec::new(); // (key, orig_units, call_units)
    let mut blk_matches: FxHashMap<(usize, usize, usize), Vec<(usize, usize, usize, usize)>> =
        FxHashMap::default();

    for (m_idx, inst) in matches.iter().enumerate() {
        let kid = if let Some(&id) = key_to_id.get(&inst.key) {
            id
        } else {
            let id = keys.len();
            key_to_id.insert(inst.key.clone(), id);
            keys.push((inst.key.clone(), inst.orig_units, inst.call_units));
            id
        };
        blk_matches
            .entry((inst.cls_idx, inst.meth_idx, inst.blk_idx))
            .or_default()
            .push((m_idx, kid, inst.start, inst.end));
    }

    // Two-iteration greedy non-overlapping filter so no helper survives with unprofitable callers.
    let mut allowed_kids: Vec<bool> = vec![true; keys.len()];
    let mut winners_by_blk: FxHashMap<(usize, usize, usize), Vec<(usize, usize)>> =
        FxHashMap::default();

    for round in 0..2 {
        // Compute non-overlapping per-key count estimation for scoring.
        let mut est_counts = vec![0usize; keys.len()];
        for cands in blk_matches.values() {
            let mut per_k_last_end: FxHashMap<usize, usize> = FxHashMap::default();
            for &(_, kid, start, end) in cands {
                if !allowed_kids[kid] {
                    continue;
                }
                let prev = per_k_last_end.get(&kid).copied();
                if prev.is_none_or(|pe| start > pe) {
                    est_counts[kid] += 1;
                    per_k_last_end.insert(kid, end);
                }
            }
        }
        let mut net_savings = vec![0isize; keys.len()];
        for (kid, (_, orig_u, call_u)) in keys.iter().enumerate() {
            if !allowed_kids[kid] {
                continue;
            }
            let cnt = est_counts[kid];
            let gain = cnt * (*orig_u - *call_u);
            let cost = *orig_u + OUTLINE_HELPER_OVERHEAD_UNITS;
            if gain > cost {
                net_savings[kid] = (gain - cost) as isize;
            } else {
                allowed_kids[kid] = false;
            }
        }

        // Resolve overlaps greedily per block prioritizing highest `net_savings`, then length, then start.
        winners_by_blk.clear();
        let mut real_counts = vec![0usize; keys.len()];
        for (&loc, cands) in &blk_matches {
            let mut ranked: Vec<(usize, usize, usize, usize)> = cands
                .iter()
                .copied()
                .filter(|&(_, kid, _, _)| allowed_kids[kid])
                .collect();
            if ranked.is_empty() {
                continue;
            }
            ranked.sort_by(|a, b| {
                net_savings[b.1]
                    .cmp(&net_savings[a.1])
                    .then_with(|| (b.3 - b.2).cmp(&(a.3 - a.2)))
                    .then_with(|| a.2.cmp(&b.2))
            });
            let mut chosen: Vec<(usize, usize, usize, usize)> = Vec::new();
            for (m_idx, kid, start, end) in ranked {
                let overlaps = chosen
                    .iter()
                    .any(|&(_, _, cs, ce)| !(end < cs || start > ce));
                if !overlaps {
                    chosen.push((m_idx, kid, start, end));
                    real_counts[kid] += 1;
                }
            }
            if !chosen.is_empty() {
                chosen.sort_by_key(|x| x.2);
                winners_by_blk.insert(
                    loc,
                    chosen
                        .into_iter()
                        .map(|(m_idx, kid, _, _)| (m_idx, kid))
                        .collect(),
                );
            }
        }

        let mut pruned_any = false;
        for (kid, (_, orig_u, call_u)) in keys.iter().enumerate() {
            if !allowed_kids[kid] {
                continue;
            }
            let cnt = real_counts[kid];
            if cnt * (*orig_u - *call_u) <= *orig_u + OUTLINE_HELPER_OVERHEAD_UNITS {
                allowed_kids[kid] = false;
                pruned_any = true;
            }
        }
        if !pruned_any || round == 1 {
            break;
        }
    }

    let mut active_kids: Vec<usize> = (0..keys.len()).filter(|&k| allowed_kids[k]).collect();
    if active_kids.is_empty() {
        return;
    }

    let mut final_counts = vec![0usize; keys.len()];
    let mut profile_flags = vec![KeepFlags::empty(); keys.len()];
    for (&(class_index, method_index, _), sites) in &winners_by_blk {
        let caller_flags = program.classes[class_index].methods[method_index].keep_flags;
        for &(_, kid) in sites {
            final_counts[kid] += 1;
            profile_flags[kid] |= caller_flags & KeepFlags::ART_METHOD_FLAGS;
        }
    }
    active_kids.sort_by(|&a, &b| {
        let sa = final_counts[a] * (keys[a].1 - keys[a].2) - (keys[a].1 + OUTLINE_HELPER_OVERHEAD_UNITS);
        let sb = final_counts[b] * (keys[b].1 - keys[b].2) - (keys[b].1 + OUTLINE_HELPER_OVERHEAD_UNITS);
        sb.cmp(&sa)
            .then_with(|| keys[a].0.method_descriptor().cmp(&keys[b].0.method_descriptor()))
    });

    // Generate `$r8x$Outline$G` classes packed at <= 512 methods/class.
    let mut existing_names: FxHashSet<String> =
        program.classes.iter().map(|c| c.name.clone()).collect();
    let mut group_idx = 0usize;
    let mut new_classes: Vec<IrClass> = Vec::new();
    let mut target_of_kid: Vec<Option<(String, String, String)>> = vec![None; keys.len()];

    for chunk in active_kids.chunks(MAX_OUTLINE_CLASS_METHODS) {
        let cls_name = loop {
            let cand = format!("$r8x$Outline${group_idx}");
            group_idx += 1;
            if existing_names.insert(cand.clone()) {
                break cand;
            }
        };
        let mut methods = Vec::with_capacity(chunk.len());
        let mut meth_seq = 0usize;
        let mut used_sigs: FxHashSet<(String, String)> = FxHashSet::default();
        for &kid in chunk {
            let key = &keys[kid].0;
            let desc = key.method_descriptor();
            let mname = loop {
                let cand = format!("$r8x$ol${meth_seq}");
                meth_seq += 1;
                if used_sigs.insert((cand.clone(), desc.clone())) {
                    break cand;
                }
            };
            let mut helper = build_outlined_method(&mname, key);
            helper.keep_flags |= profile_flags[kid];
            methods.push(helper);
            target_of_kid[kid] = Some((cls_name.clone(), mname, desc));
        }
        new_classes.push(IrClass {
            access_flags: ACC_PUBLIC | ACC_FINAL | ACC_SYNTHETIC,
            name: cls_name,
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: Vec::new(),
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE | KeepFlags::SYNTHESIZED | KeepFlags::OUTLINE
                | if chunk.iter().any(|&kid| !profile_flags[kid].is_empty()) {
                    KeepFlags::ART_PROFILE
                } else {
                    KeepFlags::empty()
                },
            fields: Vec::new(),
            methods,
        });
    }

    // Build per-class replacement lists and apply in parallel.
    let mut class_replacements: FxHashMap<usize, Vec<(usize, usize, BlkReplacement)>> =
        FxHashMap::default();
    for ((ci, mi, bi), wins) in winners_by_blk {
        let entry = class_replacements.entry(ci).or_default();
        for (m_idx, kid) in wins {
            let Some((owner, name, desc)) = target_of_kid[kid].as_ref() else {
                continue;
            };
            let inst = &matches[m_idx];
            entry.push((
                mi,
                bi,
                BlkReplacement {
                    start: inst.start,
                    end: inst.end,
                    owner: owner.clone(),
                    name: name.clone(),
                    descriptor: desc.clone(),
                    live_ins: inst.live_ins.clone(),
                    live_out: inst.live_out,
                },
            ));
        }
    }

    drop(env);

    program
        .classes
        .par_iter_mut()
        .enumerate()
        .for_each(|(ci, cls)| {
            let Some(replacements) = class_replacements.get(&ci) else {
                return;
            };
            let mut sorted: Vec<_> = replacements.iter().collect();
            sorted.sort_unstable_by_key(|(method, block, site)| (*method, *block, site.start));
            let max_existing = cls.methods.iter().map(IrMethod::max_line).max().unwrap_or(0);
            let mut next_callsite_pos = max_existing.max(512) + 1;
            let mut next_virtual_pos = max_existing.max(u32::from(u16::MAX)) + 1;
            for method_sites in sorted.chunk_by(|left, right| left.0 == right.0) {
                let method = &mut cls.methods[method_sites[0].0];
                let mut old_ranges: Vec<_> = method.mapped_lines.iter().collect();
                old_ranges.sort_unstable_by_key(|range| range.mapped_start);
                let frames_at = |line| {
                    let index = old_ranges.partition_point(|range| range.mapped_end < line);
                    if let Some(range) = old_ranges.get(index).filter(|range| range.mapped_start <= line) {
                        range.frames.clone()
                    } else {
                        vec![InlineFrame {
                            orig_class: cls.name.clone(),
                            orig_method: method.name.clone(),
                            orig_descriptor: method.descriptor.clone(),
                            orig_line: line,
                            synthesized: method.keep_flags.contains(KeepFlags::SYNTHESIZED),
                        }]
                    }
                };
                let mut virtual_positions = FxHashMap::default();
                let mut new_ranges = Vec::new();
                for block_sites in method_sites.chunk_by(|left, right| left.1 == right.1) {
                    let block = &mut method.blocks[block_sites[0].1];
                    let mut old = std::mem::take(&mut block.insns).into_iter();
                    block.insns.reserve(old.len());
                    let mut cursor = 0;
                    for (_, _, site) in block_sites.iter().copied() {
                        block.insns.extend(old.by_ref().take(site.start - cursor));
                        let fallback = old.as_slice()[0].line.unwrap_or(0);
                        let positions = old.by_ref().take(site.end - site.start + 1).map(|stmt| {
                            let line = stmt.line.unwrap_or(0);
                            *virtual_positions.entry(line).or_insert_with(|| {
                                let position = next_virtual_pos;
                                next_virtual_pos += 1;
                                new_ranges.push(MappedLineRange {
                                    mapped_start: position,
                                    mapped_end: position,
                                    frames: frames_at(line),
                                    outline_callsite: None,
                                });
                                position
                            })
                        }).collect();
                        let position = next_callsite_pos;
                        next_callsite_pos += 1;
                        new_ranges.push(MappedLineRange {
                            mapped_start: position,
                            mapped_end: position,
                            frames: frames_at(fallback),
                            outline_callsite: Some(Box::new(OutlineCallsite {
                                outline: format!("L{};{}{}", site.owner, site.name, site.descriptor),
                                positions,
                            })),
                        });
                        block.insns.push(Stmt {
                            line: Some(position),
                            insn: IrInsn::Invoke {
                                dst: site.live_out,
                                kind: DexInvokeKind::Static,
                                owner: site.owner.clone(),
                                name: site.name.clone(),
                                descriptor: site.descriptor.clone(),
                                args: site.live_ins.clone(),
                            },
                        });
                        cursor = site.end + 1;
                    }
                    block.insns.extend(old);
                }
                method.mapped_lines.extend(new_ranges);
            }
        });

    program.classes.extend(new_classes);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::ExternalClassInfo;

    fn mk_public_ext(methods: &[(&str, &str, u16)]) -> ExternalClassInfo {
        ExternalClassInfo {
            access_flags: ACC_PUBLIC,
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: Vec::new(),
            virtual_methods: FxHashSet::default(),
            fields: FxHashMap::default(),
            methods: methods
                .iter()
                .map(|&(n, d, f)| ((n.to_owned(), d.to_owned()), f))
                .collect(),
            abstract_methods: FxHashSet::default(),
        }
    }

    #[test]
    fn folds_constant_string_builders_and_single_append_and_init_prefix() {
        // Method 1: `new StringBuilder().append("x=").append(42).append(true).toString()` -> `"x=42true"`.
        let fold_const_m = IrMethod {
            access_flags: ACC_PUBLIC | ACC_STATIC,
            name: "constChain".to_owned(),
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
                        insn: IrInsn::NewInstance {
                            dst: ValueId(0),
                            class_desc: "Ljava/lang/StringBuilder;".to_owned(),
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: None,
                            kind: DexInvokeKind::Direct,
                            owner: "java/lang/StringBuilder".to_owned(),
                            name: "<init>".to_owned(),
                            descriptor: "()V".to_owned(),
                            args: vec![ValueId(0)],
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::ConstString {
                            dst: ValueId(1),
                            value: "x=".to_owned(),
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: Some(ValueId(2)),
                            kind: DexInvokeKind::Virtual,
                            owner: "java/lang/StringBuilder".to_owned(),
                            name: "append".to_owned(),
                            descriptor: "(Ljava/lang/String;)Ljava/lang/StringBuilder;".to_owned(),
                            args: vec![ValueId(0), ValueId(1)],
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::ConstInt {
                            dst: ValueId(3),
                            value: 42,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: Some(ValueId(4)),
                            kind: DexInvokeKind::Virtual,
                            owner: "java/lang/StringBuilder".to_owned(),
                            name: "append".to_owned(),
                            descriptor: "(I)Ljava/lang/StringBuilder;".to_owned(),
                            args: vec![ValueId(2), ValueId(3)],
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::ConstInt {
                            dst: ValueId(5),
                            value: 1,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: Some(ValueId(6)),
                            kind: DexInvokeKind::Virtual,
                            owner: "java/lang/StringBuilder".to_owned(),
                            name: "append".to_owned(),
                            descriptor: "(Z)Ljava/lang/StringBuilder;".to_owned(),
                            args: vec![ValueId(4), ValueId(5)],
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: Some(ValueId(7)),
                            kind: DexInvokeKind::Virtual,
                            owner: "java/lang/StringBuilder".to_owned(),
                            name: "toString".to_owned(),
                            descriptor: "()Ljava/lang/String;".to_owned(),
                            args: vec![ValueId(6)],
                        },
                    },
                ],
                terminator: Terminator::Return(Some(ValueId(7)), None),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![
                IrType::Ref("Ljava/lang/StringBuilder;".to_owned()),
                IrType::Ref("Ljava/lang/String;".to_owned()),
                IrType::Ref("Ljava/lang/StringBuilder;".to_owned()),
                IrType::Int,
                IrType::Ref("Ljava/lang/StringBuilder;".to_owned()),
                IrType::Int,
                IrType::Ref("Ljava/lang/StringBuilder;".to_owned()),
                IrType::Ref("Ljava/lang/String;".to_owned()),
            ],
            ins_size: 0,
        };

        // Method 2: Single dynamic append -> `String.valueOf(Object)`
        let single_m = IrMethod {
            access_flags: ACC_PUBLIC | ACC_STATIC,
            name: "singleApp".to_owned(),
            descriptor: "(Ljava/lang/String;)Ljava/lang/String;".to_owned(),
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
                            ty: IrType::Ref("Ljava/lang/String;".to_owned()),
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::NewInstance {
                            dst: ValueId(1),
                            class_desc: "Ljava/lang/StringBuilder;".to_owned(),
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: None,
                            kind: DexInvokeKind::Direct,
                            owner: "java/lang/StringBuilder".to_owned(),
                            name: "<init>".to_owned(),
                            descriptor: "()V".to_owned(),
                            args: vec![ValueId(1)],
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: Some(ValueId(2)),
                            kind: DexInvokeKind::Virtual,
                            owner: "java/lang/StringBuilder".to_owned(),
                            name: "append".to_owned(),
                            descriptor: "(Ljava/lang/String;)Ljava/lang/StringBuilder;".to_owned(),
                            args: vec![ValueId(1), ValueId(0)],
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: Some(ValueId(3)),
                            kind: DexInvokeKind::Virtual,
                            owner: "java/lang/StringBuilder".to_owned(),
                            name: "toString".to_owned(),
                            descriptor: "()Ljava/lang/String;".to_owned(),
                            args: vec![ValueId(2)],
                        },
                    },
                ],
                terminator: Terminator::Return(Some(ValueId(3)), None),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![
                IrType::Ref("Ljava/lang/String;".to_owned()),
                IrType::Ref("Ljava/lang/StringBuilder;".to_owned()),
                IrType::Ref("Ljava/lang/StringBuilder;".to_owned()),
                IrType::Ref("Ljava/lang/String;".to_owned()),
            ],
            ins_size: 1,
        };

        // Method 3: Mixed chain `sb.<init>() + append("pre:") + append(9) + append(x) -> <init>("pre:9") + append(x)`.
        let mixed_m = IrMethod {
            access_flags: ACC_PUBLIC | ACC_STATIC,
            name: "mixedChain".to_owned(),
            descriptor: "(I)Ljava/lang/String;".to_owned(),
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
                            ty: IrType::Int,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::NewInstance {
                            dst: ValueId(1),
                            class_desc: "Ljava/lang/StringBuilder;".to_owned(),
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: None,
                            kind: DexInvokeKind::Direct,
                            owner: "java/lang/StringBuilder".to_owned(),
                            name: "<init>".to_owned(),
                            descriptor: "()V".to_owned(),
                            args: vec![ValueId(1)],
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::ConstString {
                            dst: ValueId(2),
                            value: "pre:".to_owned(),
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: Some(ValueId(3)),
                            kind: DexInvokeKind::Virtual,
                            owner: "java/lang/StringBuilder".to_owned(),
                            name: "append".to_owned(),
                            descriptor: "(Ljava/lang/String;)Ljava/lang/StringBuilder;".to_owned(),
                            args: vec![ValueId(1), ValueId(2)],
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::ConstInt {
                            dst: ValueId(4),
                            value: 9,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: Some(ValueId(5)),
                            kind: DexInvokeKind::Virtual,
                            owner: "java/lang/StringBuilder".to_owned(),
                            name: "append".to_owned(),
                            descriptor: "(I)Ljava/lang/StringBuilder;".to_owned(),
                            args: vec![ValueId(3), ValueId(4)],
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: Some(ValueId(6)),
                            kind: DexInvokeKind::Virtual,
                            owner: "java/lang/StringBuilder".to_owned(),
                            name: "append".to_owned(),
                            descriptor: "(I)Ljava/lang/StringBuilder;".to_owned(),
                            args: vec![ValueId(5), ValueId(0)],
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: Some(ValueId(7)),
                            kind: DexInvokeKind::Virtual,
                            owner: "java/lang/StringBuilder".to_owned(),
                            name: "toString".to_owned(),
                            descriptor: "()Ljava/lang/String;".to_owned(),
                            args: vec![ValueId(6)],
                        },
                    },
                ],
                terminator: Terminator::Return(Some(ValueId(7)), None),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![
                IrType::Int,
                IrType::Ref("Ljava/lang/StringBuilder;".to_owned()),
                IrType::Ref("Ljava/lang/String;".to_owned()),
                IrType::Ref("Ljava/lang/StringBuilder;".to_owned()),
                IrType::Int,
                IrType::Ref("Ljava/lang/StringBuilder;".to_owned()),
                IrType::Ref("Ljava/lang/StringBuilder;".to_owned()),
                IrType::Ref("Ljava/lang/String;".to_owned()),
            ],
            ins_size: 1,
        };

        let cls = IrClass {
            access_flags: ACC_PUBLIC,
            name: "p/SbTest".to_owned(),
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: Vec::new(),
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT,
            fields: Vec::new(),
            methods: vec![fold_const_m, single_m, mixed_m],
        };

        let mut prog = IrProgram { classes: vec![cls] };
        fold_string_builders(&mut prog);

        let ms = &prog.classes[0].methods;
        assert!(ms[0].blocks[0].insns.iter().any(|s| matches!(
            &s.insn,
            IrInsn::ConstString { dst, value } if *dst == ValueId(7) && value == "x=42true"
        )));
        assert!(!ms[0].blocks[0].insns.iter().any(|s| matches!(&s.insn, IrInsn::NewInstance { .. })));

        assert!(ms[1].blocks[0].insns.iter().any(|s| matches!(
            &s.insn,
            IrInsn::Invoke {
                dst: Some(d),
                kind: DexInvokeKind::Static,
                owner,
                name,
                descriptor,
                args,
            } if *d == ValueId(3)
                && owner == "java/lang/String"
                && name == "valueOf"
                && descriptor == "(Ljava/lang/Object;)Ljava/lang/String;"
                && args == &vec![ValueId(0)]
        )));

        assert!(ms[2].blocks[0].insns.iter().any(|s| matches!(
            &s.insn,
            IrInsn::ConstString { value, .. } if value == "pre:9"
        )));
        assert!(ms[2].blocks[0].insns.iter().any(|s| matches!(
            &s.insn,
            IrInsn::Invoke {
                kind: DexInvokeKind::Direct,
                name,
                descriptor,
                ..
            } if name == "<init>" && descriptor == "(Ljava/lang/String;)V"
        )));
        let app_cnt = ms[2].blocks[0]
            .insns
            .iter()
            .filter(|s| is_sb_append_stmt(&s.insn))
            .count();
        assert_eq!(app_cnt, 1, "leading ConstString and ConstInt(9) must coalesce into <init>(String) leaving 1 append(I)");
    }

    #[test]
    fn outlines_repeated_string_builder_and_throw_sequences_with_verifier_safe_types() {
        let mut ext = ExternalHierarchy::default();
        ext.classes.insert(
            "java/lang/Object".to_owned(),
            mk_public_ext(&[("toString", "()Ljava/lang/String;", ACC_PUBLIC)]),
        );
        ext.classes.insert(
            "java/lang/String".to_owned(),
            mk_public_ext(&[]),
        );
        ext.classes.insert(
            "java/lang/CharSequence".to_owned(),
            ExternalClassInfo {
                access_flags: ACC_PUBLIC | super::super::ACC_INTERFACE,
                ..Default::default()
            },
        );
        ext.classes.insert(
            "java/lang/StringBuilder".to_owned(),
            mk_public_ext(&[
                ("<init>", "(Ljava/lang/String;)V", ACC_PUBLIC),
                ("append", "(I)Ljava/lang/StringBuilder;", ACC_PUBLIC),
                ("toString", "()Ljava/lang/String;", ACC_PUBLIC),
            ]),
        );

        let mk_caller_method = |name: &str, prefix: &str| {
            IrMethod {
                access_flags: ACC_PUBLIC | ACC_STATIC,
                name: name.to_owned(),
                descriptor: "(I)Ljava/lang/String;".to_owned(),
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
                                ty: IrType::Int,
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::ConstString {
                                dst: ValueId(1),
                                value: prefix.to_owned(),
                            },
                        },
                        // 4-instruction repeated sequence: NewInstance + <init>(String) + append(I) + toString()
                        Stmt {
                            line: None,
                            insn: IrInsn::NewInstance {
                                dst: ValueId(2),
                                class_desc: "Ljava/lang/StringBuilder;".to_owned(),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: None,
                                kind: DexInvokeKind::Direct,
                                owner: "java/lang/StringBuilder".to_owned(),
                                name: "<init>".to_owned(),
                                descriptor: "(Ljava/lang/String;)V".to_owned(),
                                args: vec![ValueId(2), ValueId(1)],
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(4)), // dead invoke result before next op
                                kind: DexInvokeKind::Virtual,
                                owner: "java/lang/StringBuilder".to_owned(),
                                name: "append".to_owned(),
                                descriptor: "(I)Ljava/lang/StringBuilder;".to_owned(),
                                args: vec![ValueId(2), ValueId(0)],
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(3)),
                                kind: DexInvokeKind::Virtual,
                                owner: "java/lang/StringBuilder".to_owned(),
                                name: "toString".to_owned(),
                                descriptor: "()Ljava/lang/String;".to_owned(),
                                args: vec![ValueId(2)],
                            },
                        },
                    ],
                    terminator: Terminator::Return(Some(ValueId(3)), None),
                    catch_handlers: Vec::new(),
                }],
                value_types: vec![
                    IrType::Int,
                    IrType::Ref("Ljava/lang/String;".to_owned()),
                    IrType::Ref("Ljava/lang/StringBuilder;".to_owned()),
                    IrType::Ref("Ljava/lang/String;".to_owned()),
                    IrType::Ref("Ljava/lang/StringBuilder;".to_owned()),
                ],
                ins_size: 1,
            }
        };

        // 10 occurrences of `[NewInstance, <init>(String), append(I), toString()]`:
        // orig_units = 2 + 3 + 3 + 4 = 12, call_units = 4 -> 10 * 8 = 80 > 12 + 25 = 37 (profitable!).
        let methods: Vec<IrMethod> = (0..10)
            .map(|i| mk_caller_method(&format!("m{i}"), &format!("prefix_{i}")))
            .collect();
        let host = IrClass {
            access_flags: ACC_PUBLIC,
            name: "p/OlHost".to_owned(),
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: Vec::new(),
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT,
            fields: Vec::new(),
            methods,
        };

        let mut prog = IrProgram { classes: vec![host] };
        outline_repeated_sequences(&mut prog, &ext);

        let ol_cls = prog
            .classes
            .iter()
            .find(|c| c.name == "$r8x$Outline$0")
            .expect("expected $r8x$Outline$0 class");
        assert_eq!(ol_cls.methods.len(), 1);
        assert_eq!(ol_cls.methods[0].descriptor, "(Ljava/lang/String;I)Ljava/lang/String;");

        for i in 0..10 {
            let m = &prog.classes[0].methods[i];
            assert!(m.blocks[0].insns.iter().any(|s| matches!(
                &s.insn,
                IrInsn::Invoke {
                    dst: Some(d),
                    kind: DexInvokeKind::Static,
                    owner,
                    descriptor,
                    args,
                    ..
                } if *d == ValueId(3)
                    && owner == "$r8x$Outline$0"
                    && descriptor == "(Ljava/lang/String;I)Ljava/lang/String;"
                    && args == &vec![ValueId(1), ValueId(0)]
            )));
            assert!(
                !m.blocks[0]
                    .insns
                    .iter()
                    .any(|s| matches!(&s.insn, IrInsn::NewInstance { .. })),
                "NewInstance must have moved into outlined helper"
            );
        }
    }

    #[test]
    fn does_not_fold_second_string_builder_passed_to_same_call() {
        let m = IrMethod {
            access_flags: ACC_PUBLIC | ACC_STATIC,
            name: "buildDebug".to_owned(),
            descriptor: "()Ljava/lang/String;".to_owned(),
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT,
            mapped_lines: Vec::new(),
            blocks: vec![BasicBlock {
                id: BlockId(0),
                insns: vec![
                    Stmt {
                        line: None,
                        insn: IrInsn::NewInstance {
                            dst: ValueId(0),
                            class_desc: "Ljava/lang/StringBuilder;".to_owned(),
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: None,
                            kind: DexInvokeKind::Direct,
                            owner: "java/lang/StringBuilder".to_owned(),
                            name: "<init>".to_owned(),
                            descriptor: "()V".to_owned(),
                            args: vec![ValueId(0)],
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::NewInstance {
                            dst: ValueId(1),
                            class_desc: "Ljava/lang/StringBuilder;".to_owned(),
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: None,
                            kind: DexInvokeKind::Direct,
                            owner: "java/lang/StringBuilder".to_owned(),
                            name: "<init>".to_owned(),
                            descriptor: "()V".to_owned(),
                            args: vec![ValueId(1)],
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: None,
                            kind: DexInvokeKind::Static,
                            owner: "p/Host".to_owned(),
                            name: "appendNode".to_owned(),
                            descriptor: "(Ljava/lang/StringBuilder;Ljava/lang/StringBuilder;)V"
                                .to_owned(),
                            args: vec![ValueId(0), ValueId(1)],
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: Some(ValueId(2)),
                            kind: DexInvokeKind::Virtual,
                            owner: "java/lang/StringBuilder".to_owned(),
                            name: "toString".to_owned(),
                            descriptor: "()Ljava/lang/String;".to_owned(),
                            args: vec![ValueId(1)],
                        },
                    },
                ],
                terminator: Terminator::Return(Some(ValueId(2)), None),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![
                IrType::Ref("Ljava/lang/StringBuilder;".to_owned()),
                IrType::Ref("Ljava/lang/StringBuilder;".to_owned()),
                IrType::Ref("Ljava/lang/String;".to_owned()),
            ],
            ins_size: 0,
        };

        let cls = IrClass {
            access_flags: ACC_PUBLIC,
            name: "p/Host".to_owned(),
            super_name: Some("java/lang/Object".to_owned()),
            interfaces: Vec::new(),
            source_file: None,
            signature: None,
            nest_host: None,
            nest_members: Vec::new(),
            enclosing_method: None,
            inner_classes: Vec::new(),
            annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE | KeepFlags::KEPT_ROOT,
            fields: Vec::new(),
            methods: vec![m],
        };

        let mut prog = IrProgram { classes: vec![cls] };
        fold_string_builders(&mut prog);

        let insns = &prog.classes[0].methods[0].blocks[0].insns;
        let sb_news = insns
            .iter()
            .filter(|s| matches!(&s.insn, IrInsn::NewInstance { class_desc, .. } if class_desc == "Ljava/lang/StringBuilder;"))
            .count();
        assert_eq!(sb_news, 2, "neither sb1 nor sb2 may be folded away when both are passed to appendNode");
        assert!(insns.iter().any(|s| matches!(
            &s.insn,
            IrInsn::Invoke {
                kind: DexInvokeKind::Virtual,
                owner,
                name,
                ..
            } if owner == "java/lang/StringBuilder" && name == "toString"
        )));
    }
}
