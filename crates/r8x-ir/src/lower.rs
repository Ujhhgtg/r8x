//! Phase-3 parallel JVM bytecode-to-typed-IR lowering (`Code` attributes of surviving methods only).

use crate::ir::{
    ArrayElemKind, BasicBlock, BinOp, BlockId, CatchHandler, CmpCond, DexInvokeKind, IrClass,
    IrField, IrInsn, IrMethod, IrProgram, IrType, PrimKind, RegKind, Stmt, Terminator, UnOp,
    ValueId, class_internal_to_descriptor, parse_method_descriptor,
};
use crate::shake::{LoadedSkeleton, ShakenSet};
use anyhow::{Context, Result, bail};
use r8x_classfile::{
    ClassSkeleton, ConstValue, JvmInsn, MethodSkeleton, decode_code_attribute,
};
use r8x_symbols::KeepFlags;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::{BTreeSet, VecDeque};

/// Lower all surviving program classes and methods in parallel using `rayon`.
pub fn lower_shaken_program(
    loaded: &[LoadedSkeleton<'_>],
    raw_bytes: &[&[u8]],
    shaken: &ShakenSet,
) -> Result<IrProgram> {
    let classes: Vec<Result<IrClass>> = shaken
        .classes
        .par_iter()
        .map(|sc| {
            let skel = loaded[sc.class_idx].skeleton;
            let bytes = raw_bytes[sc.class_idx];
            lower_class(skel, bytes, sc.keep_flags, &sc.keep_fields, &sc.keep_methods)
        })
        .collect();

    let mut out = Vec::with_capacity(classes.len());
    for res in classes {
        out.push(res?);
    }
    Ok(IrProgram { classes: out })
}

fn lower_class(
    skel: &ClassSkeleton,
    bytes: &[u8],
    class_flags: KeepFlags,
    keep_fields: &[(usize, KeepFlags)],
    keep_methods: &[(usize, KeepFlags)],
) -> Result<IrClass> {
    let fields = keep_fields
        .iter()
        .map(|&(idx, flags)| {
            let f = &skel.fields[idx];
            IrField {
                access_flags: f.access_flags,
                name: f.name.clone(),
                descriptor: f.descriptor.clone(),
                constant_value: f.constant_value.clone(),
                signature: f.signature.clone(),
                annotations: f.annotations.clone(),
                keep_flags: flags,
            }
        })
        .collect();

    let mut methods = Vec::with_capacity(keep_methods.len());
    for &(idx, flags) in keep_methods {
        let m = &skel.methods[idx];
        methods.push(lower_method(skel, m, bytes, flags).with_context(|| {
            format!(
                "failed lowering method {}.{}{} ",
                skel.this_class, m.name, m.descriptor
            )
        })?);
    }

    Ok(IrClass {
        access_flags: skel.access_flags,
        name: skel.this_class.clone(),
        super_name: skel.super_class.clone(),
        interfaces: skel.interfaces.clone(),
        source_file: skel.source_file.clone(),
        signature: skel.signature.clone(),
        nest_host: skel.nest_host.clone(),
        nest_members: skel.nest_members.clone(),
        enclosing_method: skel.enclosing_method.clone(),
        inner_classes: skel.inner_classes.clone(),
        annotations: skel.annotations.clone(),
        keep_flags: class_flags,
        fields,
        methods,
    })
}

#[derive(Clone)]
struct JvmBlock {
    start_pc: u32,
    insns: Vec<(u32, JvmInsn)>,
    normal_succs: Vec<usize>,
    catch_handlers: Vec<(usize, Option<String>)>,
    has_throwing_insn: bool,
}

#[derive(Clone)]
struct TypedVal {
    id: ValueId,
    ty: IrType,
}

pub fn compute_ins_size(is_static: bool, descriptor: &str) -> Result<u16> {
    let (params, _) = parse_method_descriptor(descriptor)
        .ok_or_else(|| anyhow::anyhow!("invalid method descriptor: {descriptor}"))?;
    let mut slots: u16 = if is_static { 0 } else { 1 };
    for p in params {
        let ty = IrType::from_descriptor(p)
            .ok_or_else(|| anyhow::anyhow!("invalid param type {p} in {descriptor}"))?;
        slots += if ty.is_wide() { 2 } else { 1 };
    }
    Ok(slots)
}

fn lower_method(
    skel: &ClassSkeleton,
    m: &MethodSkeleton,
    class_bytes: &[u8],
    keep_flags: KeepFlags,
) -> Result<IrMethod> {
    let is_static = (m.access_flags & 0x0008) != 0;
    let ins_size = compute_ins_size(is_static, &m.descriptor)?;

    let Some(code_range) = &m.code_range else {
        return Ok(IrMethod {
            access_flags: m.access_flags,
            name: m.name.clone(),
            descriptor: m.descriptor.clone(),
            exceptions: m.exceptions.clone(),
            signature: m.signature.clone(),
            annotations: m.annotations.clone(),
            annotation_default: m.annotation_default.clone(),
            parameter_annotations: m.parameter_annotations.clone(),
            keep_flags,
            mapped_lines: Vec::new(),
            blocks: Vec::new(),
            value_types: Vec::new(),
            ins_size,
        });
    };

    let decoded = decode_code_attribute(class_bytes, code_range.clone())?;
    let max_locals = (decoded.max_locals as usize).max(ins_size as usize);

    // 1. Collect basic block leaders.
    let mut leaders = BTreeSet::new();
    if !decoded.instructions.is_empty() {
        leaders.insert(0u32);
    }
    for (idx, (pc, insn)) in decoded.instructions.iter().enumerate() {
        let next_pc = decoded.instructions.get(idx + 1).map(|(p, _)| *p);
        match insn {
            JvmInsn::Ifeq(t)
            | JvmInsn::Ifne(t)
            | JvmInsn::Iflt(t)
            | JvmInsn::Ifge(t)
            | JvmInsn::Ifgt(t)
            | JvmInsn::Ifle(t)
            | JvmInsn::IfIcmpeq(t)
            | JvmInsn::IfIcmpne(t)
            | JvmInsn::IfIcmplt(t)
            | JvmInsn::IfIcmpge(t)
            | JvmInsn::IfIcmpgt(t)
            | JvmInsn::IfIcmple(t)
            | JvmInsn::IfAcmpeq(t)
            | JvmInsn::IfAcmpne(t)
            | JvmInsn::IfNull(t)
            | JvmInsn::IfNonNull(t)
            | JvmInsn::Goto(t)
            | JvmInsn::Jsr(t) => {
                leaders.insert(*t);
                if let Some(np) = next_pc {
                    leaders.insert(np);
                }
            }
            JvmInsn::TableSwitch {
                default_pc,
                targets,
                ..
            } => {
                leaders.insert(*default_pc);
                for &t in targets {
                    leaders.insert(t);
                }
                if let Some(np) = next_pc {
                    leaders.insert(np);
                }
            }
            JvmInsn::LookupSwitch { default_pc, pairs } => {
                leaders.insert(*default_pc);
                for &(_, t) in pairs {
                    leaders.insert(t);
                }
                if let Some(np) = next_pc {
                    leaders.insert(np);
                }
            }
            JvmInsn::Ireturn
            | JvmInsn::Lreturn
            | JvmInsn::Freturn
            | JvmInsn::Dreturn
            | JvmInsn::Areturn
            | JvmInsn::Return
            | JvmInsn::AThrow
            | JvmInsn::Ret(_) => {
                if let Some(np) = next_pc {
                    leaders.insert(np);
                }
            }
            _ => {
                let _ = pc;
            }
        }
    }
    for eh in &decoded.exception_handlers {
        if eh.start_pc < decoded.code_len {
            leaders.insert(eh.start_pc);
        }
        if eh.end_pc < decoded.code_len {
            leaders.insert(eh.end_pc);
        }
        if eh.handler_pc < decoded.code_len {
            leaders.insert(eh.handler_pc);
        }
    }

    let leader_list: Vec<u32> = leaders.into_iter().collect();
    let mut pc_to_raw_block: FxHashMap<u32, usize> = FxHashMap::default();
    for (b_idx, &lpc) in leader_list.iter().enumerate() {
        pc_to_raw_block.insert(lpc, b_idx);
    }

    let mut raw_blocks: Vec<JvmBlock> = Vec::with_capacity(leader_list.len());
    let mut cur_insn_idx = 0usize;
    for (b_idx, &start_pc) in leader_list.iter().enumerate() {
        let limit_pc = leader_list
            .get(b_idx + 1)
            .copied()
            .unwrap_or(decoded.code_len);
        let mut insns = Vec::new();
        while cur_insn_idx < decoded.instructions.len()
            && decoded.instructions[cur_insn_idx].0 < limit_pc
        {
            insns.push(decoded.instructions[cur_insn_idx].clone());
            cur_insn_idx += 1;
        }
        let has_throwing_insn = insns.iter().any(|(_, i)| insn_can_throw(i));
        let mut normal_succs = Vec::new();
        if let Some((_, last_insn)) = insns.last() {
            match last_insn {
                JvmInsn::Goto(t) => {
                    normal_succs.push(pc_to_raw_block[t]);
                }
                JvmInsn::Ifeq(t)
                | JvmInsn::Ifne(t)
                | JvmInsn::Iflt(t)
                | JvmInsn::Ifge(t)
                | JvmInsn::Ifgt(t)
                | JvmInsn::Ifle(t)
                | JvmInsn::IfIcmpeq(t)
                | JvmInsn::IfIcmpne(t)
                | JvmInsn::IfIcmplt(t)
                | JvmInsn::IfIcmpge(t)
                | JvmInsn::IfIcmpgt(t)
                | JvmInsn::IfIcmple(t)
                | JvmInsn::IfAcmpeq(t)
                | JvmInsn::IfAcmpne(t)
                | JvmInsn::IfNull(t)
                | JvmInsn::IfNonNull(t) => {
                    normal_succs.push(pc_to_raw_block[t]);
                    if b_idx + 1 < leader_list.len() {
                        normal_succs.push(b_idx + 1);
                    }
                }
                JvmInsn::TableSwitch {
                    default_pc,
                    targets,
                    ..
                } => {
                    for &t in targets {
                        normal_succs.push(pc_to_raw_block[&t]);
                    }
                    normal_succs.push(pc_to_raw_block[default_pc]);
                }
                JvmInsn::LookupSwitch { default_pc, pairs } => {
                    for &(_, t) in pairs {
                        normal_succs.push(pc_to_raw_block[&t]);
                    }
                    normal_succs.push(pc_to_raw_block[default_pc]);
                }
                JvmInsn::Ireturn
                | JvmInsn::Lreturn
                | JvmInsn::Freturn
                | JvmInsn::Dreturn
                | JvmInsn::Areturn
                | JvmInsn::Return
                | JvmInsn::AThrow
                | JvmInsn::Ret(_) => {}
                JvmInsn::Jsr(_) => {
                    bail!("legacy JSR/RET subroutine bytecode is not supported in M1")
                }
                _ => {
                    if b_idx + 1 < leader_list.len() {
                        normal_succs.push(b_idx + 1);
                    }
                }
            }
        } else if b_idx + 1 < leader_list.len() {
            normal_succs.push(b_idx + 1);
        }

        let mut catch_handlers = Vec::new();
        if has_throwing_insn {
            for eh in &decoded.exception_handlers {
                if eh.start_pc <= start_pc && start_pc < eh.end_pc {
                    if let Some(&h_bb) = pc_to_raw_block.get(&eh.handler_pc) {
                        catch_handlers.push((h_bb, eh.catch_type.clone()));
                    }
                }
            }
        }

        raw_blocks.push(JvmBlock {
            start_pc,
            insns,
            normal_succs,
            catch_handlers,
            has_throwing_insn,
        });
    }

    // 2. Reachability from block 0 & RPO ordering.
    let mut visited = vec![false; raw_blocks.len()];
    let mut postorder = Vec::new();
    dfs_postorder(0, &raw_blocks, &mut visited, &mut postorder);
    postorder.reverse();
    let mut num_reach = postorder.len();
    let mut raw_to_reach = vec![usize::MAX; raw_blocks.len()];
    for (r_idx, &raw_idx) in postorder.iter().enumerate() {
        raw_to_reach[raw_idx] = r_idx;
    }

    let mut blocks: Vec<JvmBlock> = postorder
        .iter()
        .map(|&raw_idx| {
            let rb = &raw_blocks[raw_idx];
            JvmBlock {
                start_pc: rb.start_pc,
                insns: rb.insns.clone(),
                normal_succs: rb
                    .normal_succs
                    .iter()
                    .filter_map(|&s| (raw_to_reach[s] != usize::MAX).then_some(raw_to_reach[s]))
                    .collect(),
                catch_handlers: rb
                    .catch_handlers
                    .iter()
                    .filter_map(|(h, ty)| {
                        (raw_to_reach[*h] != usize::MAX).then_some((raw_to_reach[*h], ty.clone()))
                    })
                    .collect(),
                has_throwing_insn: rb.has_throwing_insn,
            }
        })
        .collect();

    // Prepend a synthetic entry block if any reachable edge targets entry block 0 (PC 0)
    // so `Param` initialization never executes again on loop back-edges.
    if blocks.iter().any(|b| {
        b.normal_succs.contains(&0) || b.catch_handlers.iter().any(|&(h, _)| h == 0)
    }) {
        for b in &mut blocks {
            for s in &mut b.normal_succs {
                *s += 1;
            }
            for (h, _) in &mut b.catch_handlers {
                *h += 1;
            }
        }
        for r in &mut raw_to_reach {
            if *r != usize::MAX {
                *r += 1;
            }
        }
        blocks.insert(
            0,
            JvmBlock {
                start_pc: 0,
                insns: Vec::new(),
                normal_succs: vec![1],
                catch_handlers: Vec::new(),
                has_throwing_insn: false,
            },
        );
        num_reach += 1;
    }

    // 3. Initial type & stack-depth simulation (Pre-pass 1).
    let (param_types, _) = parse_method_descriptor(&m.descriptor)
        .ok_or_else(|| anyhow::anyhow!("invalid method descriptor {}", m.descriptor))?;
    let mut init_locals: Vec<Option<IrType>> = vec![None; max_locals];
    let mut slot = 0usize;
    if !is_static {
        init_locals[slot] = Some(IrType::Ref(class_internal_to_descriptor(&skel.this_class)));
        slot += 1;
    }
    for p in &param_types {
        let ty = IrType::from_descriptor(p).unwrap();
        let wide = ty.is_wide();
        if slot < max_locals {
            init_locals[slot] = Some(ty);
        }
        slot += if wide { 2 } else { 1 };
    }

    let mut in_stack: Vec<Option<Vec<IrType>>> = vec![None; num_reach];
    let mut in_locals: Vec<Option<Vec<Option<IrType>>>> = vec![None; num_reach];
    let mut handler_exc_type: Vec<Option<String>> = vec![None; num_reach];

    in_stack[0] = Some(Vec::new());
    in_locals[0] = Some(init_locals);

    let mut worklist: VecDeque<usize> = VecDeque::from([0]);
    while let Some(b_idx) = worklist.pop_front() {
        let mut stack = in_stack[b_idx].clone().unwrap();
        let mut locals = in_locals[b_idx].clone().unwrap();

        // Track every local write inside `b_idx` so catch handlers get merged types.
        let mut handler_locals_union = locals.clone();

        for (_, insn) in &blocks[b_idx].insns {
            simulate_types(insn, &mut stack, &mut locals, &mut handler_locals_union)?;
        }

        for &succ in &blocks[b_idx].normal_succs {
            if merge_state(
                &mut in_stack[succ],
                &mut in_locals[succ],
                &stack,
                &locals,
            ) {
                worklist.push_back(succ);
            }
        }

        for (h_bb, catch_ty) in &blocks[b_idx].catch_handlers {
            let exc_desc = match catch_ty {
                Some(internal) => class_internal_to_descriptor(internal),
                None => "Ljava/lang/Throwable;".to_owned(),
            };
            let joined_exc = match &handler_exc_type[*h_bb] {
                None => exc_desc.clone(),
                Some(prev) if prev == &exc_desc => prev.clone(),
                Some(_) => "Ljava/lang/Throwable;".to_owned(),
            };
            handler_exc_type[*h_bb] = Some(joined_exc.clone());

            let exc_stack = vec![IrType::Ref(joined_exc)];
            if merge_state(
                &mut in_stack[*h_bb],
                &mut in_locals[*h_bb],
                &exc_stack,
                &handler_locals_union,
            ) {
                worklist.push_back(*h_bb);
            }
        }
    }

    // 4. Backward local-slot liveness (Pre-pass 2).
    let (live_in, _live_out) = compute_local_liveness(&blocks, max_locals);

    // 5. Count normal predecessors, compute dominator tree + IDF, and allocate entry merge / handler home slots.
    let mut normal_preds = vec![0usize; num_reach];
    for b in &blocks {
        for &s in &b.normal_succs {
            normal_preds[s] += 1;
        }
    }

    let (all_preds, idom) = compute_dominators(num_reach, &blocks);
    let df = compute_dominance_frontiers(num_reach, &all_preds, &idom);

    let mut value_types: Vec<IrType> = Vec::new();
    let alloc_val = |ty: IrType, vtypes: &mut Vec<IrType>| -> ValueId {
        let id = ValueId(vtypes.len() as u32);
        vtypes.push(ty);
        id
    };

    let mut handler_home: Vec<Vec<Option<TypedVal>>> = vec![vec![None; max_locals]; num_reach];
    let mut handler_exc_val: Vec<Option<TypedVal>> = vec![None; num_reach];
    for b_idx in 0..num_reach {
        if let Some(exc_desc) = &handler_exc_type[b_idx] {
            let exc_ty = IrType::Ref(exc_desc.clone());
            handler_exc_val[b_idx] = Some(TypedVal {
                id: alloc_val(exc_ty.clone(), &mut value_types),
                ty: exc_ty,
            });
            if let Some(locs) = &in_locals[b_idx] {
                for slot in 0..max_locals {
                    if live_in[b_idx][slot]
                        && let Some(ty) = &locs[slot]
                    {
                        handler_home[b_idx][slot] = Some(TypedVal {
                            id: alloc_val(ty.clone(), &mut value_types),
                            ty: ty.clone(),
                        });
                    }
                }
            }
        }
    }

    // Minimal-SSA IDF over JVM local slots so unmodified locals across branches/diamonds
    // reuse their dominating ValueId instead of creating O(blocks * locals) Copies.
    let mut def_blocks: Vec<Vec<usize>> = vec![Vec::new(); max_locals];
    let mut def_in_block: Vec<Vec<bool>> = vec![vec![false; max_locals]; num_reach];
    if let Some(entry_locs) = in_locals[0].as_ref() {
        for slot in 0..max_locals {
            if entry_locs.get(slot).and_then(|o| o.as_ref()).is_some() {
                def_blocks[slot].push(0);
                def_in_block[0][slot] = true;
            }
        }
    }
    let mark_def = |b_idx: usize,
                    slot: usize,
                    def_blocks: &mut [Vec<usize>],
                    def_in_block: &mut [Vec<bool>]| {
        if slot < max_locals && !def_in_block[b_idx][slot] {
            def_in_block[b_idx][slot] = true;
            def_blocks[slot].push(b_idx);
        }
    };
    let mut slot_may_be_wide = vec![false; max_locals];
    for locs in in_locals.iter().flatten() {
        for (s, ty_opt) in locs.iter().enumerate() {
            if s < max_locals && ty_opt.as_ref().is_some_and(|t| t.is_wide()) {
                slot_may_be_wide[s] = true;
            }
        }
    }
    for blk in &blocks {
        for (_, insn) in &blk.insns {
            if let JvmInsn::Lstore(i) | JvmInsn::Dstore(i) = insn {
                let s = *i as usize;
                if s < max_locals {
                    slot_may_be_wide[s] = true;
                }
            }
        }
    }
    for (b_idx, blk) in blocks.iter().enumerate() {
        for (_, insn) in &blk.insns {
            match insn {
                JvmInsn::Istore(i)
                | JvmInsn::Fstore(i)
                | JvmInsn::Astore(i) => {
                    let s = *i as usize;
                    mark_def(b_idx, s, &mut def_blocks, &mut def_in_block);
                    if s > 0 && slot_may_be_wide[s - 1] {
                        mark_def(b_idx, s - 1, &mut def_blocks, &mut def_in_block);
                    }
                }
                JvmInsn::Iinc { index, .. } => {
                    let s = *index as usize;
                    mark_def(b_idx, s, &mut def_blocks, &mut def_in_block);
                    if s > 0 && slot_may_be_wide[s - 1] {
                        mark_def(b_idx, s - 1, &mut def_blocks, &mut def_in_block);
                    }
                }
                JvmInsn::Lstore(i) | JvmInsn::Dstore(i) => {
                    let s = *i as usize;
                    mark_def(b_idx, s, &mut def_blocks, &mut def_in_block);
                    mark_def(b_idx, s + 1, &mut def_blocks, &mut def_in_block);
                    if s > 0 && slot_may_be_wide[s - 1] {
                        mark_def(b_idx, s - 1, &mut def_blocks, &mut def_in_block);
                    }
                }
                _ => {}
            }
        }
        if handler_exc_val[b_idx].is_some() {
            for slot in 0..max_locals {
                if handler_home[b_idx][slot].is_some() {
                    mark_def(b_idx, slot, &mut def_blocks, &mut def_in_block);
                }
            }
        }
        // `emit_handler_home_sync_*` may snapshot aliased live-in slots inside try-covered blocks.
        if !blk.catch_handlers.is_empty() {
            for slot in 0..max_locals {
                if live_in[b_idx][slot] {
                    mark_def(b_idx, slot, &mut def_blocks, &mut def_in_block);
                }
            }
        }
    }

    let mut needs_phi = vec![vec![false; max_locals]; num_reach];
    let mut queued = vec![false; num_reach];
    let mut idf_work = VecDeque::new();
    for slot in 0..max_locals {
        if def_blocks[slot].is_empty() {
            continue;
        }
        queued.fill(false);
        for &db in &def_blocks[slot] {
            if !queued[db] {
                queued[db] = true;
                idf_work.push_back(db);
            }
        }
        while let Some(d) = idf_work.pop_front() {
            for &f in &df[d] {
                if !needs_phi[f][slot] {
                    needs_phi[f][slot] = true;
                    if !queued[f] {
                        queued[f] = true;
                        idf_work.push_back(f);
                    }
                }
            }
        }
    }

    let mut merge_stack: Vec<Vec<TypedVal>> = vec![Vec::new(); num_reach];
    let mut merge_locals: Vec<Vec<Option<TypedVal>>> = vec![vec![None; max_locals]; num_reach];
    for b_idx in 0..num_reach {
        let needs_merge =
            normal_preds[b_idx] > 1 || (normal_preds[b_idx] > 0 && handler_exc_val[b_idx].is_some());
        if needs_merge {
            if let Some(st) = &in_stack[b_idx] {
                merge_stack[b_idx] = st
                    .iter()
                    .map(|ty| TypedVal {
                        id: alloc_val(ty.clone(), &mut value_types),
                        ty: ty.clone(),
                    })
                    .collect();
            }
            if let Some(locs) = &in_locals[b_idx] {
                let d_idx = idom[b_idx];
                for slot in 0..max_locals {
                    if live_in[b_idx][slot]
                        && let Some(ty) = &locs[slot]
                    {
                        let dom_missing_slot =
                            d_idx == b_idx || (!live_in[d_idx][slot] && !def_in_block[d_idx][slot]);
                        if needs_phi[b_idx][slot]
                            || handler_exc_val[b_idx].is_some()
                            || dom_missing_slot
                        {
                            merge_locals[b_idx][slot] = Some(TypedVal {
                                id: alloc_val(ty.clone(), &mut value_types),
                                ty: ty.clone(),
                            });
                        }
                    }
                }
            }
        }
    }

    // If a block is both a catch target and reached by normal predecessors, route catch
    // entry through a dedicated trampoline so `MoveException` stays catch-only and merges cleanly.
    let mut catch_tramp_for: Vec<Option<BlockId>> = vec![None; num_reach];
    let mut catch_trampolines: Vec<BasicBlock> = Vec::new();
    for b_idx in 0..num_reach {
        if let Some(exc_tv) = &handler_exc_val[b_idx]
            && normal_preds[b_idx] > 0
        {
            let tramp_id = BlockId((num_reach + catch_trampolines.len()) as u32);
            let first_line = line_at_pc(&decoded.line_numbers, blocks[b_idx].start_pc);
            let mut c_insns = vec![Stmt {
                line: first_line,
                insn: IrInsn::MoveException {
                    dst: exc_tv.id,
                    ty: exc_tv.ty.clone(),
                },
            }];
            c_insns.extend(build_merge_copies(
                std::slice::from_ref(exc_tv),
                &handler_home[b_idx],
                &merge_stack[b_idx],
                &merge_locals[b_idx],
                &mut value_types,
            ));
            catch_trampolines.push(BasicBlock {
                id: tramp_id,
                insns: c_insns,
                terminator: Terminator::Goto(BlockId(b_idx as u32)),
                catch_handlers: Vec::new(),
            });
            catch_tramp_for[b_idx] = Some(tramp_id);
        }
    }

    // 6. Emit IR in RPO order!
    let mut out_blocks: Vec<Option<BasicBlock>> = vec![None; num_reach];
    let mut trampolines: Vec<BasicBlock> = catch_trampolines;
    let mut single_pred_out_stack: Vec<Option<Vec<TypedVal>>> = vec![None; num_reach];
    let mut single_pred_out_locals: Vec<Option<Vec<Option<TypedVal>>>> = vec![None; num_reach];

    // Pre-assign normal_preds==1 successor state mapping.
    let mut unique_pred: Vec<Option<usize>> = vec![None; num_reach];
    for (p_idx, b) in blocks.iter().enumerate() {
        for &s in &b.normal_succs {
            if normal_preds[s] == 1 {
                unique_pred[s] = Some(p_idx);
            }
        }
    }

    for b_idx in 0..num_reach {
        let mut insns: Vec<Stmt> = Vec::new();
        let mut stack: Vec<TypedVal>;
        let mut locals: Vec<Option<TypedVal>>;

        if b_idx == 0 {
            stack = Vec::new();
            locals = vec![None; max_locals];
            let mut slot_off: u16 = 0;
            if !is_static {
                let ty = IrType::Ref(class_internal_to_descriptor(&skel.this_class));
                let id = alloc_val(ty.clone(), &mut value_types);
                insns.push(Stmt {
                    line: None,
                    insn: IrInsn::Param {
                        dst: id,
                        slot_offset: slot_off,
                        ty: ty.clone(),
                    },
                });
                locals[slot_off as usize] = Some(TypedVal { id, ty });
                slot_off += 1;
            }
            for p in &param_types {
                let ty = IrType::from_descriptor(p).unwrap();
                let wide = ty.is_wide();
                let id = alloc_val(ty.clone(), &mut value_types);
                insns.push(Stmt {
                    line: None,
                    insn: IrInsn::Param {
                        dst: id,
                        slot_offset: slot_off,
                        ty: ty.clone(),
                    },
                });
                if (slot_off as usize) < max_locals {
                    locals[slot_off as usize] = Some(TypedVal { id, ty });
                }
                slot_off += if wide { 2 } else { 1 };
            }
        } else if let Some(exc_tv) = &handler_exc_val[b_idx]
            && normal_preds[b_idx] == 0
        {
            stack = vec![exc_tv.clone()];
            locals = handler_home[b_idx].clone();
            let first_line = line_at_pc(&decoded.line_numbers, blocks[b_idx].start_pc);
            insns.push(Stmt {
                line: first_line,
                insn: IrInsn::MoveException {
                    dst: exc_tv.id,
                    ty: exc_tv.ty.clone(),
                },
            });
        } else if normal_preds[b_idx] == 1 && handler_exc_val[b_idx].is_none() {
            let p_idx = unique_pred[b_idx].expect("unique pred");
            stack = single_pred_out_stack[p_idx]
                .clone()
                .expect("RPO predecessor lowered");
            locals = single_pred_out_locals[p_idx]
                .clone()
                .expect("RPO predecessor locals");
        } else {
            stack = merge_stack[b_idx].clone();
            let idom_idx = idom[b_idx];
            let idom_locals = single_pred_out_locals[idom_idx]
                .as_ref()
                .expect("idom lowered before dominated block in RPO");
            locals = vec![None; max_locals.max(idom_locals.len())];
            for slot in 0..max_locals {
                if let Some(mtv) = &merge_locals[b_idx][slot] {
                    locals[slot] = Some(mtv.clone());
                } else if live_in[b_idx][slot] {
                    locals[slot] = idom_locals.get(slot).and_then(|o| o.clone());
                }
            }
        }

        // Sync live-in handler home slots at entry to try-covered block.
        let active_catch_bbs: Vec<usize> = blocks[b_idx]
            .catch_handlers
            .iter()
            .map(|(h, _)| *h)
            .collect();
        if !active_catch_bbs.is_empty() {
            let first_line = line_at_pc(&decoded.line_numbers, blocks[b_idx].start_pc);
            emit_handler_home_sync_all(
                &active_catch_bbs,
                &handler_home,
                &mut stack,
                &mut locals,
                &live_in[b_idx],
                first_line,
                &mut value_types,
                &mut insns,
            );
        }

        let mut explicit_term: Option<Terminator> = None;
        let num_jvm_insns = blocks[b_idx].insns.len();
        for (i_idx, (pc, jinsn)) in blocks[b_idx].insns.iter().enumerate() {
            let line = line_at_pc(&decoded.line_numbers, *pc);
            let is_last = i_idx + 1 == num_jvm_insns;
            if let Some(term) = emit_jvm_insn(
                skel,
                *pc,
                jinsn,
                line,
                is_last,
                &blocks[b_idx].normal_succs,
                &raw_to_reach,
                &pc_to_raw_block,
                &mut stack,
                &mut locals,
                &active_catch_bbs,
                &handler_home,
                &mut value_types,
                &mut insns,
            )? {
                explicit_term = Some(term);
                break;
            }
        }

        let mut term = match explicit_term {
            Some(t) => t,
            None => {
                let target = *blocks[b_idx]
                    .normal_succs
                    .first()
                    .ok_or_else(|| anyhow::anyhow!("block {b_idx} fell off end of method"))?;
                Terminator::Goto(BlockId(target as u32))
            }
        };

        single_pred_out_stack[b_idx] = Some(stack.clone());
        single_pred_out_locals[b_idx] = Some(locals.clone());

        // Emit merge edge copies (using trampolines on critical edges!).
        let succs = term.successors();
        let needs_trampoline = succs.len() > 1;
        let mut remapped_targets: FxHashMap<usize, BlockId> = FxHashMap::default();

        for s_bb in succs {
            let s = s_bb.0 as usize;
            let needs_merge =
                normal_preds[s] > 1 || (normal_preds[s] > 0 && handler_exc_val[s].is_some());
            if needs_merge && !remapped_targets.contains_key(&s) {
                let copies = build_merge_copies(
                    &stack,
                    &locals,
                    &merge_stack[s],
                    &merge_locals[s],
                    &mut value_types,
                );
                if copies.is_empty() {
                    continue;
                }
                if !needs_trampoline {
                    insns.extend(copies);
                } else {
                    let tramp_id = BlockId((num_reach + trampolines.len()) as u32);
                    trampolines.push(BasicBlock {
                        id: tramp_id,
                        insns: copies,
                        terminator: Terminator::Goto(s_bb),
                        catch_handlers: Vec::new(),
                    });
                    remapped_targets.insert(s, tramp_id);
                }
            }
        }

        if !remapped_targets.is_empty() {
            remap_terminator(&mut term, &remapped_targets);
        }

        let catch_handlers = blocks[b_idx]
            .catch_handlers
            .iter()
            .map(|(h, ty)| CatchHandler {
                catch_type: ty.clone(),
                target_bb: catch_tramp_for[*h].unwrap_or(BlockId(*h as u32)),
            })
            .collect();

        out_blocks[b_idx] = Some(BasicBlock {
            id: BlockId(b_idx as u32),
            insns,
            terminator: term,
            catch_handlers,
        });
    }

    let mut final_blocks: Vec<BasicBlock> = out_blocks.into_iter().map(Option::unwrap).collect();
    final_blocks.extend(trampolines);
    if (m.access_flags & 0x0020) != 0 && !final_blocks.is_empty() {
        wrap_synchronized_method(&mut final_blocks, &mut value_types, &skel.this_class, is_static);
    }

    Ok(IrMethod {
        access_flags: m.access_flags,
        name: m.name.clone(),
        descriptor: m.descriptor.clone(),
        exceptions: m.exceptions.clone(),
        signature: m.signature.clone(),
        annotations: m.annotations.clone(),
        annotation_default: m.annotation_default.clone(),
        parameter_annotations: m.parameter_annotations.clone(),
        keep_flags,
        mapped_lines: Vec::new(),
        blocks: final_blocks,
        value_types,
        ins_size,
    })
}

fn compute_dominators(num_reach: usize, blocks: &[JvmBlock]) -> (Vec<Vec<usize>>, Vec<usize>) {
    let mut all_preds = vec![Vec::new(); num_reach];
    for (b_idx, blk) in blocks.iter().enumerate() {
        for &s in &blk.normal_succs {
            if s < num_reach && !all_preds[s].contains(&b_idx) {
                all_preds[s].push(b_idx);
            }
        }
        for &(h, _) in &blk.catch_handlers {
            if h < num_reach && !all_preds[h].contains(&b_idx) {
                all_preds[h].push(b_idx);
            }
        }
    }
    let mut idom = vec![usize::MAX; num_reach];
    if num_reach == 0 {
        return (all_preds, idom);
    }
    idom[0] = 0;

    #[inline]
    fn intersect(mut b1: usize, mut b2: usize, idom: &[usize]) -> usize {
        while b1 != b2 {
            while b1 > b2 {
                b1 = idom[b1];
            }
            while b2 > b1 {
                b2 = idom[b2];
            }
        }
        b1
    }

    loop {
        let mut changed = false;
        for b in 1..num_reach {
            let mut new_idom = usize::MAX;
            for &p in &all_preds[b] {
                if idom[p] != usize::MAX {
                    new_idom = p;
                    break;
                }
            }
            if new_idom == usize::MAX {
                continue;
            }
            for &p in &all_preds[b] {
                if p != new_idom && idom[p] != usize::MAX {
                    new_idom = intersect(p, new_idom, &idom);
                }
            }
            if idom[b] != new_idom {
                idom[b] = new_idom;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    (all_preds, idom)
}

fn compute_dominance_frontiers(
    num_reach: usize,
    all_preds: &[Vec<usize>],
    idom: &[usize],
) -> Vec<Vec<usize>> {
    let mut df = vec![Vec::new(); num_reach];
    for b in 0..num_reach {
        if all_preds[b].len() < 2 {
            continue;
        }
        let b_idom = idom[b];
        if b_idom == usize::MAX {
            continue;
        }
        for &p in &all_preds[b] {
            let mut runner = p;
            while runner != b_idom && runner != usize::MAX {
                if !df[runner].contains(&b) {
                    df[runner].push(b);
                }
                let next = idom[runner];
                if next == runner {
                    break;
                }
                runner = next;
            }
        }
    }
    df
}

fn dfs_postorder(
    raw_idx: usize,
    raw_blocks: &[JvmBlock],
    visited: &mut [bool],
    postorder: &mut Vec<usize>,
) {
    if visited[raw_idx] {
        return;
    }
    visited[raw_idx] = true;
    for &s in &raw_blocks[raw_idx].normal_succs {
        dfs_postorder(s, raw_blocks, visited, postorder);
    }
    for &(h, _) in &raw_blocks[raw_idx].catch_handlers {
        dfs_postorder(h, raw_blocks, visited, postorder);
    }
    postorder.push(raw_idx);
}

fn insn_can_throw(insn: &JvmInsn) -> bool {
    matches!(
        insn,
        JvmInsn::Iaload
            | JvmInsn::Laload
            | JvmInsn::Faload
            | JvmInsn::Daload
            | JvmInsn::Aaload
            | JvmInsn::Baload
            | JvmInsn::Caload
            | JvmInsn::Saload
            | JvmInsn::Iastore
            | JvmInsn::Lastore
            | JvmInsn::Fastore
            | JvmInsn::Dastore
            | JvmInsn::Aastore
            | JvmInsn::Bastore
            | JvmInsn::Castore
            | JvmInsn::Sastore
            | JvmInsn::Idiv
            | JvmInsn::Ldiv
            | JvmInsn::Irem
            | JvmInsn::Lrem
            | JvmInsn::GetStatic(_)
            | JvmInsn::PutStatic(_)
            | JvmInsn::GetField(_)
            | JvmInsn::PutField(_)
            | JvmInsn::InvokeVirtual(_)
            | JvmInsn::InvokeSpecial(_)
            | JvmInsn::InvokeStatic(_)
            | JvmInsn::InvokeInterface(_)
            | JvmInsn::InvokeDynamic(_)
            | JvmInsn::New(_)
            | JvmInsn::NewArray(_)
            | JvmInsn::ANewArray(_)
            | JvmInsn::ArrayLength
            | JvmInsn::AThrow
            | JvmInsn::CheckCast(_)
            | JvmInsn::InstanceOf(_)
            | JvmInsn::Ldc(
                ConstValue::Class(_) | ConstValue::MethodType(_) | ConstValue::MethodHandle(_),
            )
            | JvmInsn::MonitorEnter
            | JvmInsn::MonitorExit
            | JvmInsn::MultiANewArray { .. }
    )
}

fn merge_state(
    target_stack: &mut Option<Vec<IrType>>,
    target_locals: &mut Option<Vec<Option<IrType>>>,
    new_stack: &[IrType],
    new_locals: &[Option<IrType>],
) -> bool {
    let mut changed = false;
    match target_stack {
        None => {
            *target_stack = Some(new_stack.to_vec());
            changed = true;
        }
        Some(existing) => {
            for (slot, nt) in existing.iter_mut().zip(new_stack.iter()) {
                let joined = slot.join(nt);
                if &joined != slot {
                    *slot = joined;
                    changed = true;
                }
            }
        }
    }
    match target_locals {
        None => {
            *target_locals = Some(new_locals.to_vec());
            changed = true;
        }
        Some(existing) => {
            for (slot, nl) in existing.iter_mut().zip(new_locals.iter()) {
                match (slot.as_ref(), nl.as_ref()) {
                    (None, Some(t)) => {
                        *slot = Some(t.clone());
                        changed = true;
                    }
                    (Some(cur), Some(nt)) => {
                        let joined = cur.join(nt);
                        if &joined != cur {
                            *slot = Some(joined);
                            changed = true;
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    changed
}

fn simulate_types(
    insn: &JvmInsn,
    stack: &mut Vec<IrType>,
    locals: &mut Vec<Option<IrType>>,
    handler_union: &mut Vec<Option<IrType>>,
) -> Result<()> {
    let set_local = |idx: u16,
                     ty: IrType,
                     locs: &mut Vec<Option<IrType>>,
                     h_union: &mut Vec<Option<IrType>>| {
        let i = idx as usize;
        if i >= locs.len() {
            locs.resize(i + 1, None);
            h_union.resize(i + 1, None);
        }
        locs[i] = Some(ty.clone());
        h_union[i] = Some(match &h_union[i] {
            None => ty,
            Some(prev) if prev.reg_kind() == ty.reg_kind() => prev.join(&ty),
            Some(_) => ty,
        });
    };

    match insn {
        JvmInsn::Nop => {}
        JvmInsn::AconstNull => stack.push(IrType::Null),
        JvmInsn::Iconst(_) => stack.push(IrType::Int),
        JvmInsn::Lconst(_) => stack.push(IrType::Long),
        JvmInsn::Fconst(_) => stack.push(IrType::Float),
        JvmInsn::Dconst(_) => stack.push(IrType::Double),
        JvmInsn::Ldc(cv) | JvmInsn::Ldc2(cv) => {
            stack.push(match cv {
                ConstValue::Int(_) => IrType::Int,
                ConstValue::Float(_) => IrType::Float,
                ConstValue::Long(_) => IrType::Long,
                ConstValue::Double(_) => IrType::Double,
                ConstValue::String(_) => IrType::Ref("Ljava/lang/String;".to_owned()),
                ConstValue::Class(_) => IrType::Ref("Ljava/lang/Class;".to_owned()),
                ConstValue::MethodType(_) => IrType::Ref("Ljava/lang/invoke/MethodType;".to_owned()),
                ConstValue::MethodHandle(_) => {
                    IrType::Ref("Ljava/lang/invoke/MethodHandle;".to_owned())
                }
                ConstValue::Dynamic { descriptor, .. } => {
                    IrType::from_descriptor(descriptor).unwrap_or(IrType::Ref("Ljava/lang/Object;".to_owned()))
                }
                ConstValue::EnumDesc { .. } => {
                    IrType::Ref("Ljava/lang/Enum$EnumDesc;".to_owned())
                }
            });
        }
        JvmInsn::Iload(idx) => {
            let _ = idx;
            stack.push(IrType::Int);
        }
        JvmInsn::Lload(_) => stack.push(IrType::Long),
        JvmInsn::Fload(_) => stack.push(IrType::Float),
        JvmInsn::Dload(_) => stack.push(IrType::Double),
        JvmInsn::Aload(idx) => {
            let ty = locals
                .get(*idx as usize)
                .and_then(|o| o.clone())
                .unwrap_or_else(|| IrType::Ref("Ljava/lang/Object;".to_owned()));
            stack.push(ty);
        }
        JvmInsn::Iaload | JvmInsn::Baload | JvmInsn::Caload | JvmInsn::Saload => {
            pop_n(stack, 2)?;
            stack.push(IrType::Int);
        }
        JvmInsn::Laload => {
            pop_n(stack, 2)?;
            stack.push(IrType::Long);
        }
        JvmInsn::Faload => {
            pop_n(stack, 2)?;
            stack.push(IrType::Float);
        }
        JvmInsn::Daload => {
            pop_n(stack, 2)?;
            stack.push(IrType::Double);
        }
        JvmInsn::Aaload => {
            pop_n(stack, 1)?; // index
            let arr = pop_one(stack)?;
            let elem_ty = match arr {
                IrType::Ref(d) if d.starts_with('[') => {
                    IrType::from_descriptor(&d[1..]).unwrap_or(IrType::Ref("Ljava/lang/Object;".to_owned()))
                }
                _ => IrType::Ref("Ljava/lang/Object;".to_owned()),
            };
            stack.push(elem_ty);
        }
        JvmInsn::Istore(idx) => {
            pop_one(stack)?;
            set_local(*idx, IrType::Int, locals, handler_union);
        }
        JvmInsn::Lstore(idx) => {
            pop_one(stack)?;
            set_local(*idx, IrType::Long, locals, handler_union);
        }
        JvmInsn::Fstore(idx) => {
            pop_one(stack)?;
            set_local(*idx, IrType::Float, locals, handler_union);
        }
        JvmInsn::Dstore(idx) => {
            pop_one(stack)?;
            set_local(*idx, IrType::Double, locals, handler_union);
        }
        JvmInsn::Astore(idx) => {
            let ty = pop_one(stack)?;
            set_local(*idx, ty, locals, handler_union);
        }
        JvmInsn::Iastore
        | JvmInsn::Lastore
        | JvmInsn::Fastore
        | JvmInsn::Dastore
        | JvmInsn::Aastore
        | JvmInsn::Bastore
        | JvmInsn::Castore
        | JvmInsn::Sastore => pop_n(stack, 3)?,

        JvmInsn::Pop => pop_n(stack, 1)?,
        JvmInsn::Pop2 => {
            let top = pop_one(stack)?;
            if !top.is_wide() {
                pop_n(stack, 1)?;
            }
        }
        JvmInsn::Dup => {
            let top = pop_one(stack)?;
            stack.push(top.clone());
            stack.push(top);
        }
        JvmInsn::DupX1 => {
            let v1 = pop_one(stack)?;
            let v2 = pop_one(stack)?;
            stack.push(v1.clone());
            stack.push(v2);
            stack.push(v1);
        }
        JvmInsn::DupX2 => {
            let v1 = pop_one(stack)?;
            let v2 = pop_one(stack)?;
            if v2.is_wide() {
                stack.push(v1.clone());
                stack.push(v2);
                stack.push(v1);
            } else {
                let v3 = pop_one(stack)?;
                stack.push(v1.clone());
                stack.push(v3);
                stack.push(v2);
                stack.push(v1);
            }
        }
        JvmInsn::Dup2 => {
            let v1 = pop_one(stack)?;
            if v1.is_wide() {
                stack.push(v1.clone());
                stack.push(v1);
            } else {
                let v2 = pop_one(stack)?;
                stack.push(v2.clone());
                stack.push(v1.clone());
                stack.push(v2);
                stack.push(v1);
            }
        }
        JvmInsn::Dup2X1 => {
            let v1 = pop_one(stack)?;
            if v1.is_wide() {
                let v2 = pop_one(stack)?;
                stack.push(v1.clone());
                stack.push(v2);
                stack.push(v1);
            } else {
                let v2 = pop_one(stack)?;
                let v3 = pop_one(stack)?;
                stack.push(v2.clone());
                stack.push(v1.clone());
                stack.push(v3);
                stack.push(v2);
                stack.push(v1);
            }
        }
        JvmInsn::Dup2X2 => {
            let v1 = pop_one(stack)?;
            if v1.is_wide() {
                let v2 = pop_one(stack)?;
                if v2.is_wide() {
                    stack.push(v1.clone());
                    stack.push(v2);
                    stack.push(v1);
                } else {
                    let v3 = pop_one(stack)?;
                    stack.push(v1.clone());
                    stack.push(v3);
                    stack.push(v2);
                    stack.push(v1);
                }
            } else {
                let v2 = pop_one(stack)?;
                let v3 = pop_one(stack)?;
                if v3.is_wide() {
                    stack.push(v2.clone());
                    stack.push(v1.clone());
                    stack.push(v3);
                    stack.push(v2);
                    stack.push(v1);
                } else {
                    let v4 = pop_one(stack)?;
                    stack.push(v2.clone());
                    stack.push(v1.clone());
                    stack.push(v4);
                    stack.push(v3);
                    stack.push(v2);
                    stack.push(v1);
                }
            }
        }
        JvmInsn::Swap => {
            let v1 = pop_one(stack)?;
            let v2 = pop_one(stack)?;
            stack.push(v1);
            stack.push(v2);
        }
        JvmInsn::Iadd
        | JvmInsn::Isub
        | JvmInsn::Imul
        | JvmInsn::Idiv
        | JvmInsn::Irem
        | JvmInsn::Ishl
        | JvmInsn::Ishr
        | JvmInsn::Iushr
        | JvmInsn::Iand
        | JvmInsn::Ior
        | JvmInsn::Ixor => {
            pop_n(stack, 2)?;
            stack.push(IrType::Int);
        }
        JvmInsn::Ladd
        | JvmInsn::Lsub
        | JvmInsn::Lmul
        | JvmInsn::Ldiv
        | JvmInsn::Lrem
        | JvmInsn::Lshl
        | JvmInsn::Lshr
        | JvmInsn::Lushr
        | JvmInsn::Land
        | JvmInsn::Lor
        | JvmInsn::Lxor => {
            pop_n(stack, 2)?;
            stack.push(IrType::Long);
        }
        JvmInsn::Fadd | JvmInsn::Fsub | JvmInsn::Fmul | JvmInsn::Fdiv | JvmInsn::Frem => {
            pop_n(stack, 2)?;
            stack.push(IrType::Float);
        }
        JvmInsn::Dadd | JvmInsn::Dsub | JvmInsn::Dmul | JvmInsn::Ddiv | JvmInsn::Drem => {
            pop_n(stack, 2)?;
            stack.push(IrType::Double);
        }
        JvmInsn::Ineg | JvmInsn::I2b | JvmInsn::I2c | JvmInsn::I2s => {
            pop_n(stack, 1)?;
            stack.push(IrType::Int);
        }
        JvmInsn::Lneg => {
            pop_n(stack, 1)?;
            stack.push(IrType::Long);
        }
        JvmInsn::Fneg => {
            pop_n(stack, 1)?;
            stack.push(IrType::Float);
        }
        JvmInsn::Dneg => {
            pop_n(stack, 1)?;
            stack.push(IrType::Double);
        }
        JvmInsn::Iinc { index, .. } => {
            set_local(*index, IrType::Int, locals, handler_union);
        }
        JvmInsn::I2l | JvmInsn::F2l | JvmInsn::D2l => {
            pop_n(stack, 1)?;
            stack.push(IrType::Long);
        }
        JvmInsn::I2f | JvmInsn::L2f | JvmInsn::D2f => {
            pop_n(stack, 1)?;
            stack.push(IrType::Float);
        }
        JvmInsn::I2d | JvmInsn::L2d | JvmInsn::F2d => {
            pop_n(stack, 1)?;
            stack.push(IrType::Double);
        }
        JvmInsn::L2i | JvmInsn::F2i | JvmInsn::D2i => {
            pop_n(stack, 1)?;
            stack.push(IrType::Int);
        }
        JvmInsn::Lcmp | JvmInsn::Fcmpl | JvmInsn::Fcmpg | JvmInsn::Dcmpl | JvmInsn::Dcmpg => {
            pop_n(stack, 2)?;
            stack.push(IrType::Int);
        }
        JvmInsn::Ifeq(_)
        | JvmInsn::Ifne(_)
        | JvmInsn::Iflt(_)
        | JvmInsn::Ifge(_)
        | JvmInsn::Ifgt(_)
        | JvmInsn::Ifle(_)
        | JvmInsn::IfNull(_)
        | JvmInsn::IfNonNull(_)
        | JvmInsn::TableSwitch { .. }
        | JvmInsn::LookupSwitch { .. } => pop_n(stack, 1)?,

        JvmInsn::IfIcmpeq(_)
        | JvmInsn::IfIcmpne(_)
        | JvmInsn::IfIcmplt(_)
        | JvmInsn::IfIcmpge(_)
        | JvmInsn::IfIcmpgt(_)
        | JvmInsn::IfIcmple(_)
        | JvmInsn::IfAcmpeq(_)
        | JvmInsn::IfAcmpne(_) => pop_n(stack, 2)?,

        JvmInsn::Goto(_) | JvmInsn::Return => {}
        JvmInsn::Ireturn | JvmInsn::Lreturn | JvmInsn::Freturn | JvmInsn::Dreturn | JvmInsn::Areturn | JvmInsn::AThrow => {
            pop_n(stack, 1)?;
        }
        JvmInsn::GetStatic(mr) => {
            stack.push(IrType::from_descriptor(&mr.descriptor).unwrap());
        }
        JvmInsn::PutStatic(_) => pop_n(stack, 1)?,
        JvmInsn::GetField(mr) => {
            pop_n(stack, 1)?;
            stack.push(IrType::from_descriptor(&mr.descriptor).unwrap());
        }
        JvmInsn::PutField(_) => pop_n(stack, 2)?,
        JvmInsn::InvokeVirtual(mr)
        | JvmInsn::InvokeSpecial(mr)
        | JvmInsn::InvokeStatic(mr)
        | JvmInsn::InvokeInterface(mr) => {
            let has_recv = !matches!(insn, JvmInsn::InvokeStatic(_));
            let (params, ret) = parse_method_descriptor(&mr.descriptor).unwrap();
            pop_n(stack, params.len() + usize::from(has_recv))?;
            if let Some(rty) = IrType::from_descriptor(ret) {
                stack.push(rty);
            }
        }
        JvmInsn::InvokeDynamic(indy) => {
            let (params, ret) = parse_method_descriptor(&indy.descriptor).unwrap();
            pop_n(stack, params.len())?;
            if let Some(rty) = IrType::from_descriptor(ret) {
                stack.push(rty);
            }
        }
        JvmInsn::New(cls) => stack.push(IrType::Ref(class_internal_to_descriptor(cls))),
        JvmInsn::NewArray(pat) => {
            pop_n(stack, 1)?;
            stack.push(IrType::Ref(pat.descriptor().to_owned()));
        }
        JvmInsn::ANewArray(cls) => {
            pop_n(stack, 1)?;
            let desc = format!("[{}", class_internal_to_descriptor(cls));
            stack.push(IrType::Ref(desc));
        }
        JvmInsn::ArrayLength => {
            pop_n(stack, 1)?;
            stack.push(IrType::Int);
        }
        JvmInsn::CheckCast(cls) => {
            pop_n(stack, 1)?;
            stack.push(IrType::Ref(class_internal_to_descriptor(cls)));
        }
        JvmInsn::InstanceOf(_) => {
            pop_n(stack, 1)?;
            stack.push(IrType::Int);
        }
        JvmInsn::MonitorEnter | JvmInsn::MonitorExit => pop_n(stack, 1)?,
        JvmInsn::MultiANewArray {
            descriptor,
            dimensions,
        } => {
            pop_n(stack, *dimensions as usize)?;
            stack.push(IrType::Ref(class_internal_to_descriptor(descriptor)));
        }
        JvmInsn::Jsr(_) | JvmInsn::Ret(_) => bail!("legacy JSR/RET unsupported"),
    }
    Ok(())
}

fn compute_local_liveness(blocks: &[JvmBlock], max_locals: usize) -> (Vec<Vec<bool>>, Vec<Vec<bool>>) {
    let n = blocks.len();
    let mut use_before_def = vec![vec![false; max_locals]; n];
    let mut def = vec![vec![false; max_locals]; n];
    // True when `b_idx` always writes slot `s` before any throwing JVM instruction in `b_idx`.
    let mut def_before_throw = vec![vec![false; max_locals]; n];

    for (b_idx, blk) in blocks.iter().enumerate() {
        let mut seen_throw = false;
        for (_, insn) in &blk.insns {
            match insn {
                JvmInsn::Iload(i)
                | JvmInsn::Lload(i)
                | JvmInsn::Fload(i)
                | JvmInsn::Dload(i)
                | JvmInsn::Aload(i) => {
                    let s = *i as usize;
                    if s < max_locals && !def[b_idx][s] {
                        use_before_def[b_idx][s] = true;
                    }
                }
                JvmInsn::Istore(i)
                | JvmInsn::Lstore(i)
                | JvmInsn::Fstore(i)
                | JvmInsn::Dstore(i)
                | JvmInsn::Astore(i) => {
                    let s = *i as usize;
                    if s < max_locals {
                        if !seen_throw && !def[b_idx][s] {
                            def_before_throw[b_idx][s] = true;
                        }
                        def[b_idx][s] = true;
                    }
                }
                JvmInsn::Iinc { index, .. } => {
                    let s = *index as usize;
                    if s < max_locals {
                        if !def[b_idx][s] {
                            use_before_def[b_idx][s] = true;
                        }
                        if !seen_throw && !def[b_idx][s] {
                            def_before_throw[b_idx][s] = true;
                        }
                        def[b_idx][s] = true;
                    }
                }
                _ => {}
            }
            if insn_can_throw(insn) {
                seen_throw = true;
            }
        }
    }

    let mut live_in = vec![vec![false; max_locals]; n];
    let mut live_out = vec![vec![false; max_locals]; n];
    loop {
        let mut changed = false;
        for b_idx in (0..n).rev() {
            let mut normal_live_out = vec![false; max_locals];
            for &succ in &blocks[b_idx].normal_succs {
                for s in 0..max_locals {
                    if live_in[succ][s] {
                        normal_live_out[s] = true;
                        if !live_out[b_idx][s] {
                            live_out[b_idx][s] = true;
                            changed = true;
                        }
                    }
                }
            }
            let mut catch_live_in = vec![false; max_locals];
            for &(h, _) in &blocks[b_idx].catch_handlers {
                for s in 0..max_locals {
                    if live_in[h][s] {
                        if !live_out[b_idx][s] {
                            live_out[b_idx][s] = true;
                            changed = true;
                        }
                        // A throw before the first store in `b_idx` exposes entry local `s` to `h`.
                        if !def_before_throw[b_idx][s] {
                            catch_live_in[s] = true;
                        }
                    }
                }
            }
            for s in 0..max_locals {
                let new_in = use_before_def[b_idx][s]
                    || catch_live_in[s]
                    || (normal_live_out[s] && !def[b_idx][s]);
                if new_in != live_in[b_idx][s] {
                    live_in[b_idx][s] = new_in;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    (live_in, live_out)
}

fn emit_parallel_copies(
    copies: Vec<(ValueId, ValueId, IrType)>,
    line: Option<u32>,
    value_types: &mut Vec<IrType>,
    out: &mut Vec<Stmt>,
) {
    let mut pending: Vec<(ValueId, ValueId, IrType)> = Vec::new();
    let mut seen_dsts: FxHashSet<ValueId> = FxHashSet::default();
    for (dst, src, ty) in copies {
        if dst != src && seen_dsts.insert(dst) {
            pending.push((dst, src, ty));
        }
    }

    while !pending.is_empty() {
        let ready_idx = pending.iter().position(|(dst, _, _)| {
            !pending.iter().any(|(_, other_src, _)| other_src == dst)
        });

        if let Some(idx) = ready_idx {
            let (dst, src, ty) = pending.remove(idx);
            out.push(Stmt {
                line,
                insn: IrInsn::Copy {
                    dst,
                    src,
                    kind: ty.reg_kind(),
                },
            });
        } else {
            // Remaining moves form disjoint cycles; break one cycle via a fresh temporary.
            let cycle_dst = pending[0].0;
            let tmp_ty = value_types[cycle_dst.0 as usize].clone();
            let tmp_id = ValueId(value_types.len() as u32);
            value_types.push(tmp_ty.clone());
            out.push(Stmt {
                line,
                insn: IrInsn::Copy {
                    dst: tmp_id,
                    src: cycle_dst,
                    kind: tmp_ty.reg_kind(),
                },
            });
            for (_, src, _) in &mut pending {
                if *src == cycle_dst {
                    *src = tmp_id;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn snapshot_aliased_value(
    target_id: ValueId,
    stack: &mut [TypedVal],
    locals: &mut [Option<TypedVal>],
    pending_srcs: Option<&mut [(ValueId, ValueId, IrType)]>,
    line: Option<u32>,
    value_types: &mut Vec<IrType>,
    insns: &mut Vec<Stmt>,
) {
    let aliased_in_stack = stack.iter().any(|tv| tv.id == target_id);
    let aliased_in_locals = locals
        .iter()
        .any(|opt| opt.as_ref().is_some_and(|tv| tv.id == target_id));
    if !aliased_in_stack && !aliased_in_locals {
        return;
    }
    let ty = value_types[target_id.0 as usize].clone();
    let tmp_id = ValueId(value_types.len() as u32);
    value_types.push(ty.clone());
    insns.push(Stmt {
        line,
        insn: IrInsn::Copy {
            dst: tmp_id,
            src: target_id,
            kind: ty.reg_kind(),
        },
    });
    for tv in stack.iter_mut() {
        if tv.id == target_id {
            tv.id = tmp_id;
        }
    }
    for opt in locals.iter_mut() {
        if let Some(tv) = opt
            && tv.id == target_id
        {
            tv.id = tmp_id;
        }
    }
    if let Some(copies) = pending_srcs {
        for (_, src, _) in copies.iter_mut() {
            if *src == target_id {
                *src = tmp_id;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_handler_home_sync_all(
    active_catch_bbs: &[usize],
    handler_home: &[Vec<Option<TypedVal>>],
    stack: &mut [TypedVal],
    locals: &mut [Option<TypedVal>],
    block_live_in: &[bool],
    line: Option<u32>,
    value_types: &mut Vec<IrType>,
    insns: &mut Vec<Stmt>,
) {
    let mut seen_homes: FxHashSet<ValueId> = FxHashSet::default();
    let mut pending: Vec<(ValueId, ValueId, IrType)> = Vec::new();
    for &h_bb in active_catch_bbs {
        for (slot, home_opt) in handler_home[h_bb].iter().enumerate() {
            if !block_live_in.get(slot).copied().unwrap_or(false) {
                continue;
            }
            if let Some(home_tv) = home_opt
                && let Some(Some(cur_tv)) = locals.get(slot)
                && cur_tv.id != home_tv.id
                && cur_tv.ty.reg_kind() == home_tv.ty.reg_kind()
                && seen_homes.insert(home_tv.id)
            {
                pending.push((home_tv.id, cur_tv.id, home_tv.ty.clone()));
            }
        }
    }
    if pending.is_empty() {
        return;
    }
    let home_ids: Vec<ValueId> = pending.iter().map(|(dst, _, _)| *dst).collect();
    for home_id in home_ids {
        snapshot_aliased_value(
            home_id,
            stack,
            locals,
            Some(&mut pending),
            line,
            value_types,
            insns,
        );
    }
    emit_parallel_copies(pending, line, value_types, insns);
}

#[allow(clippy::too_many_arguments)]
fn emit_handler_home_sync_slot(
    slot: usize,
    written: &TypedVal,
    active_catch_bbs: &[usize],
    handler_home: &[Vec<Option<TypedVal>>],
    stack: &mut [TypedVal],
    locals: &mut [Option<TypedVal>],
    line: Option<u32>,
    value_types: &mut Vec<IrType>,
    insns: &mut Vec<Stmt>,
) {
    let mut seen_homes: FxHashSet<ValueId> = FxHashSet::default();
    for &h_bb in active_catch_bbs {
        if let Some(Some(home_tv)) = handler_home[h_bb].get(slot)
            && home_tv.id != written.id
            && home_tv.ty.reg_kind() == written.ty.reg_kind()
            && seen_homes.insert(home_tv.id)
        {
            snapshot_aliased_value(
                home_tv.id,
                stack,
                locals,
                None,
                line,
                value_types,
                insns,
            );
            insns.push(Stmt {
                line,
                insn: IrInsn::Copy {
                    dst: home_tv.id,
                    src: written.id,
                    kind: home_tv.ty.reg_kind(),
                },
            });
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_jvm_insn(
    skel: &ClassSkeleton,
    _pc: u32,
    jinsn: &JvmInsn,
    line: Option<u32>,
    _is_last: bool,
    normal_succs: &[usize],
    raw_to_reach: &[usize],
    pc_to_raw_block: &FxHashMap<u32, usize>,
    stack: &mut Vec<TypedVal>,
    locals: &mut Vec<Option<TypedVal>>,
    active_catch_bbs: &[usize],
    handler_home: &[Vec<Option<TypedVal>>],
    value_types: &mut Vec<IrType>,
    insns: &mut Vec<Stmt>,
) -> Result<Option<Terminator>> {
    let alloc = |ty: IrType, vtypes: &mut Vec<IrType>| -> TypedVal {
        let id = ValueId(vtypes.len() as u32);
        vtypes.push(ty.clone());
        TypedVal { id, ty }
    };
    let resolve_bb = |target_pc: u32| -> BlockId {
        let raw = pc_to_raw_block[&target_pc];
        BlockId(raw_to_reach[raw] as u32)
    };
    let fallthrough_bb =
        |succs: &[usize]| -> BlockId { BlockId(*succs.get(1).unwrap_or(&succs[0]) as u32) };

    match jinsn {
        JvmInsn::Nop => {}
        JvmInsn::AconstNull => {
            let tv = alloc(IrType::Null, value_types);
            insns.push(Stmt {
                line,
                insn: IrInsn::ConstNull { dst: tv.id },
            });
            stack.push(tv);
        }
        JvmInsn::Iconst(v) => {
            let tv = alloc(IrType::Int, value_types);
            insns.push(Stmt {
                line,
                insn: IrInsn::ConstInt { dst: tv.id, value: *v },
            });
            stack.push(tv);
        }
        JvmInsn::Lconst(v) => {
            let tv = alloc(IrType::Long, value_types);
            insns.push(Stmt {
                line,
                insn: IrInsn::ConstLong { dst: tv.id, value: *v },
            });
            stack.push(tv);
        }
        JvmInsn::Fconst(bits) => {
            let tv = alloc(IrType::Float, value_types);
            insns.push(Stmt {
                line,
                insn: IrInsn::ConstFloat {
                    dst: tv.id,
                    bits: *bits,
                },
            });
            stack.push(tv);
        }
        JvmInsn::Dconst(bits) => {
            let tv = alloc(IrType::Double, value_types);
            insns.push(Stmt {
                line,
                insn: IrInsn::ConstDouble {
                    dst: tv.id,
                    bits: *bits,
                },
            });
            stack.push(tv);
        }
        JvmInsn::Ldc(cv) | JvmInsn::Ldc2(cv) => match cv {
            ConstValue::Int(v) => {
                let tv = alloc(IrType::Int, value_types);
                insns.push(Stmt {
                    line,
                    insn: IrInsn::ConstInt { dst: tv.id, value: *v },
                });
                stack.push(tv);
            }
            ConstValue::Float(bits) => {
                let tv = alloc(IrType::Float, value_types);
                insns.push(Stmt {
                    line,
                    insn: IrInsn::ConstFloat {
                        dst: tv.id,
                        bits: *bits,
                    },
                });
                stack.push(tv);
            }
            ConstValue::Long(v) => {
                let tv = alloc(IrType::Long, value_types);
                insns.push(Stmt {
                    line,
                    insn: IrInsn::ConstLong { dst: tv.id, value: *v },
                });
                stack.push(tv);
            }
            ConstValue::Double(bits) => {
                let tv = alloc(IrType::Double, value_types);
                insns.push(Stmt {
                    line,
                    insn: IrInsn::ConstDouble {
                        dst: tv.id,
                        bits: *bits,
                    },
                });
                stack.push(tv);
            }
            ConstValue::String(s) => {
                let tv = alloc(IrType::Ref("Ljava/lang/String;".to_owned()), value_types);
                insns.push(Stmt {
                    line,
                    insn: IrInsn::ConstString {
                        dst: tv.id,
                        value: s.clone(),
                    },
                });
                stack.push(tv);
            }
            ConstValue::Class(cls) => {
                let tv = alloc(IrType::Ref("Ljava/lang/Class;".to_owned()), value_types);
                insns.push(Stmt {
                    line,
                    insn: IrInsn::ConstClass {
                        dst: tv.id,
                        descriptor: class_internal_to_descriptor(cls),
                    },
                });
                stack.push(tv);
            }
            ConstValue::MethodType(desc) => {
                let tv = alloc(
                    IrType::Ref("Ljava/lang/invoke/MethodType;".to_owned()),
                    value_types,
                );
                insns.push(Stmt {
                    line,
                    insn: IrInsn::ConstMethodType {
                        dst: tv.id,
                        descriptor: desc.clone(),
                    },
                });
                stack.push(tv);
            }
            ConstValue::MethodHandle(mh) => {
                let tv = alloc(
                    IrType::Ref("Ljava/lang/invoke/MethodHandle;".to_owned()),
                    value_types,
                );
                insns.push(Stmt {
                    line,
                    insn: IrInsn::ConstMethodHandle {
                        dst: tv.id,
                        handle: mh.clone(),
                    },
                });
                stack.push(tv);
            }
            other => bail!("unsupported ldc constant in M1: {other:?}"),
        },
        JvmInsn::Iload(idx)
        | JvmInsn::Lload(idx)
        | JvmInsn::Fload(idx)
        | JvmInsn::Dload(idx)
        | JvmInsn::Aload(idx) => {
            let tv = locals
                .get(*idx as usize)
                .and_then(|o| o.clone())
                .ok_or_else(|| anyhow::anyhow!("read of uninitialized local slot {idx}"))?;
            stack.push(tv);
        }
        JvmInsn::Istore(idx)
        | JvmInsn::Lstore(idx)
        | JvmInsn::Fstore(idx)
        | JvmInsn::Dstore(idx)
        | JvmInsn::Astore(idx) => {
            let tv = pop_one(stack)?;
            let slot = *idx as usize;
            if slot >= locals.len() {
                locals.resize(slot + 1, None);
            }
            locals[slot] = Some(tv.clone());
            emit_handler_home_sync_slot(
                slot,
                &tv,
                active_catch_bbs,
                handler_home,
                stack,
                locals,
                line,
                value_types,
                insns,
            );
        }
        JvmInsn::Iaload
        | JvmInsn::Laload
        | JvmInsn::Faload
        | JvmInsn::Daload
        | JvmInsn::Aaload
        | JvmInsn::Baload
        | JvmInsn::Caload
        | JvmInsn::Saload => {
            let index = pop_one(stack)?;
            let array = pop_one(stack)?;
            let (elem_kind, dst_ty) = match jinsn {
                JvmInsn::Iaload => (ArrayElemKind::Int, IrType::Int),
                JvmInsn::Laload => (ArrayElemKind::Long, IrType::Long),
                JvmInsn::Faload => (ArrayElemKind::Float, IrType::Float),
                JvmInsn::Daload => (ArrayElemKind::Double, IrType::Double),
                JvmInsn::Caload => (ArrayElemKind::Char, IrType::Int),
                JvmInsn::Saload => (ArrayElemKind::Short, IrType::Int),
                JvmInsn::Baload => {
                    let kind = match &array.ty {
                        IrType::Ref(d) if d == "[Z" => ArrayElemKind::Boolean,
                        _ => ArrayElemKind::Byte,
                    };
                    (kind, IrType::Int)
                }
                JvmInsn::Aaload => {
                    let elem_ty = match &array.ty {
                        IrType::Ref(d) if d.starts_with('[') => {
                            IrType::from_descriptor(&d[1..]).unwrap_or(IrType::Ref("Ljava/lang/Object;".to_owned()))
                        }
                        _ => IrType::Ref("Ljava/lang/Object;".to_owned()),
                    };
                    (ArrayElemKind::Object, elem_ty)
                }
                _ => unreachable!(),
            };
            let dst = alloc(dst_ty, value_types);
            insns.push(Stmt {
                line,
                insn: IrInsn::ArrayGet {
                    dst: dst.id,
                    array: array.id,
                    index: index.id,
                    elem_kind,
                },
            });
            stack.push(dst);
        }
        JvmInsn::Iastore
        | JvmInsn::Lastore
        | JvmInsn::Fastore
        | JvmInsn::Dastore
        | JvmInsn::Aastore
        | JvmInsn::Bastore
        | JvmInsn::Castore
        | JvmInsn::Sastore => {
            let value = pop_one(stack)?;
            let index = pop_one(stack)?;
            let array = pop_one(stack)?;
            let elem_kind = match jinsn {
                JvmInsn::Iastore => ArrayElemKind::Int,
                JvmInsn::Lastore => ArrayElemKind::Long,
                JvmInsn::Fastore => ArrayElemKind::Float,
                JvmInsn::Dastore => ArrayElemKind::Double,
                JvmInsn::Castore => ArrayElemKind::Char,
                JvmInsn::Sastore => ArrayElemKind::Short,
                JvmInsn::Aastore => ArrayElemKind::Object,
                JvmInsn::Bastore => match &array.ty {
                    IrType::Ref(d) if d == "[Z" => ArrayElemKind::Boolean,
                    _ => ArrayElemKind::Byte,
                },
                _ => unreachable!(),
            };
            insns.push(Stmt {
                line,
                insn: IrInsn::ArrayPut {
                    src: value.id,
                    array: array.id,
                    index: index.id,
                    elem_kind,
                },
            });
        }
        JvmInsn::Pop => {
            pop_one(stack)?;
        }
        JvmInsn::Pop2 => {
            let v = pop_one(stack)?;
            if !v.ty.is_wide() {
                pop_one(stack)?;
            }
        }
        JvmInsn::Dup => {
            let v = pop_one(stack)?;
            stack.push(v.clone());
            stack.push(v);
        }
        JvmInsn::DupX1 => {
            let v1 = pop_one(stack)?;
            let v2 = pop_one(stack)?;
            stack.push(v1.clone());
            stack.push(v2);
            stack.push(v1);
        }
        JvmInsn::DupX2 => {
            let v1 = pop_one(stack)?;
            let v2 = pop_one(stack)?;
            if v2.ty.is_wide() {
                stack.push(v1.clone());
                stack.push(v2);
                stack.push(v1);
            } else {
                let v3 = pop_one(stack)?;
                stack.push(v1.clone());
                stack.push(v3);
                stack.push(v2);
                stack.push(v1);
            }
        }
        JvmInsn::Dup2 => {
            let v1 = pop_one(stack)?;
            if v1.ty.is_wide() {
                stack.push(v1.clone());
                stack.push(v1);
            } else {
                let v2 = pop_one(stack)?;
                stack.push(v2.clone());
                stack.push(v1.clone());
                stack.push(v2);
                stack.push(v1);
            }
        }
        JvmInsn::Dup2X1 => {
            let v1 = pop_one(stack)?;
            if v1.ty.is_wide() {
                let v2 = pop_one(stack)?;
                stack.push(v1.clone());
                stack.push(v2);
                stack.push(v1);
            } else {
                let v2 = pop_one(stack)?;
                let v3 = pop_one(stack)?;
                stack.push(v2.clone());
                stack.push(v1.clone());
                stack.push(v3);
                stack.push(v2);
                stack.push(v1);
            }
        }
        JvmInsn::Dup2X2 => {
            let v1 = pop_one(stack)?;
            if v1.ty.is_wide() {
                let v2 = pop_one(stack)?;
                if v2.ty.is_wide() {
                    stack.push(v1.clone());
                    stack.push(v2);
                    stack.push(v1);
                } else {
                    let v3 = pop_one(stack)?;
                    stack.push(v1.clone());
                    stack.push(v3);
                    stack.push(v2);
                    stack.push(v1);
                }
            } else {
                let v2 = pop_one(stack)?;
                let v3 = pop_one(stack)?;
                if v3.ty.is_wide() {
                    stack.push(v2.clone());
                    stack.push(v1.clone());
                    stack.push(v3);
                    stack.push(v2);
                    stack.push(v1);
                } else {
                    let v4 = pop_one(stack)?;
                    stack.push(v2.clone());
                    stack.push(v1.clone());
                    stack.push(v4);
                    stack.push(v3);
                    stack.push(v2);
                    stack.push(v1);
                }
            }
        }
        JvmInsn::Swap => {
            let v1 = pop_one(stack)?;
            let v2 = pop_one(stack)?;
            stack.push(v1);
            stack.push(v2);
        }

        // Binary arithmetic/logic ops
        JvmInsn::Iadd | JvmInsn::Ladd | JvmInsn::Fadd | JvmInsn::Dadd => emit_bin(BinOp::Add, prim_of(jinsn), stack, value_types, line, insns)?,
        JvmInsn::Isub | JvmInsn::Lsub | JvmInsn::Fsub | JvmInsn::Dsub => emit_bin(BinOp::Sub, prim_of(jinsn), stack, value_types, line, insns)?,
        JvmInsn::Imul | JvmInsn::Lmul | JvmInsn::Fmul | JvmInsn::Dmul => emit_bin(BinOp::Mul, prim_of(jinsn), stack, value_types, line, insns)?,
        JvmInsn::Idiv | JvmInsn::Ldiv | JvmInsn::Fdiv | JvmInsn::Ddiv => emit_bin(BinOp::Div, prim_of(jinsn), stack, value_types, line, insns)?,
        JvmInsn::Irem | JvmInsn::Lrem | JvmInsn::Frem | JvmInsn::Drem => emit_bin(BinOp::Rem, prim_of(jinsn), stack, value_types, line, insns)?,
        JvmInsn::Iand | JvmInsn::Land => emit_bin(BinOp::And, prim_of(jinsn), stack, value_types, line, insns)?,
        JvmInsn::Ior | JvmInsn::Lor => emit_bin(BinOp::Or, prim_of(jinsn), stack, value_types, line, insns)?,
        JvmInsn::Ixor | JvmInsn::Lxor => emit_bin(BinOp::Xor, prim_of(jinsn), stack, value_types, line, insns)?,
        JvmInsn::Ishl | JvmInsn::Lshl => emit_bin(BinOp::Shl, prim_of(jinsn), stack, value_types, line, insns)?,
        JvmInsn::Ishr | JvmInsn::Lshr => emit_bin(BinOp::Shr, prim_of(jinsn), stack, value_types, line, insns)?,
        JvmInsn::Iushr | JvmInsn::Lushr => emit_bin(BinOp::Ushr, prim_of(jinsn), stack, value_types, line, insns)?,

        // Unary & conversion ops
        JvmInsn::Ineg => emit_un(UnOp::NegInt, IrType::Int, stack, value_types, line, insns)?,
        JvmInsn::Lneg => emit_un(UnOp::NegLong, IrType::Long, stack, value_types, line, insns)?,
        JvmInsn::Fneg => emit_un(UnOp::NegFloat, IrType::Float, stack, value_types, line, insns)?,
        JvmInsn::Dneg => emit_un(UnOp::NegDouble, IrType::Double, stack, value_types, line, insns)?,
        JvmInsn::I2l => emit_un(UnOp::IntToLong, IrType::Long, stack, value_types, line, insns)?,
        JvmInsn::I2f => emit_un(UnOp::IntToFloat, IrType::Float, stack, value_types, line, insns)?,
        JvmInsn::I2d => emit_un(UnOp::IntToDouble, IrType::Double, stack, value_types, line, insns)?,
        JvmInsn::L2i => emit_un(UnOp::LongToInt, IrType::Int, stack, value_types, line, insns)?,
        JvmInsn::L2f => emit_un(UnOp::LongToFloat, IrType::Float, stack, value_types, line, insns)?,
        JvmInsn::L2d => emit_un(UnOp::LongToDouble, IrType::Double, stack, value_types, line, insns)?,
        JvmInsn::F2i => emit_un(UnOp::FloatToInt, IrType::Int, stack, value_types, line, insns)?,
        JvmInsn::F2l => emit_un(UnOp::FloatToLong, IrType::Long, stack, value_types, line, insns)?,
        JvmInsn::F2d => emit_un(UnOp::FloatToDouble, IrType::Double, stack, value_types, line, insns)?,
        JvmInsn::D2i => emit_un(UnOp::DoubleToInt, IrType::Int, stack, value_types, line, insns)?,
        JvmInsn::D2l => emit_un(UnOp::DoubleToLong, IrType::Long, stack, value_types, line, insns)?,
        JvmInsn::D2f => emit_un(UnOp::DoubleToFloat, IrType::Float, stack, value_types, line, insns)?,
        JvmInsn::I2b => emit_un(UnOp::IntToByte, IrType::Int, stack, value_types, line, insns)?,
        JvmInsn::I2c => emit_un(UnOp::IntToChar, IrType::Int, stack, value_types, line, insns)?,
        JvmInsn::I2s => emit_un(UnOp::IntToShort, IrType::Int, stack, value_types, line, insns)?,

        JvmInsn::Iinc { index, delta } => {
            let slot = *index as usize;
            let cur = locals
                .get(slot)
                .and_then(|o| o.clone())
                .ok_or_else(|| anyhow::anyhow!("iinc on uninitialized slot {slot}"))?;
            let cnst = alloc(IrType::Int, value_types);
            insns.push(Stmt {
                line,
                insn: IrInsn::ConstInt {
                    dst: cnst.id,
                    value: *delta as i32,
                },
            });
            let dst = alloc(IrType::Int, value_types);
            insns.push(Stmt {
                line,
                insn: IrInsn::Binary {
                    dst: dst.id,
                    op: BinOp::Add,
                    kind: PrimKind::Int,
                    lhs: cur.id,
                    rhs: cnst.id,
                },
            });
            locals[slot] = Some(dst.clone());
            emit_handler_home_sync_slot(
                slot,
                &dst,
                active_catch_bbs,
                handler_home,
                stack,
                locals,
                line,
                value_types,
                insns,
            );
        }
        JvmInsn::Lcmp => {
            let rhs = pop_one(stack)?;
            let lhs = pop_one(stack)?;
            let dst = alloc(IrType::Int, value_types);
            insns.push(Stmt {
                line,
                insn: IrInsn::CmpLong {
                    dst: dst.id,
                    lhs: lhs.id,
                    rhs: rhs.id,
                },
            });
            stack.push(dst);
        }
        JvmInsn::Fcmpl | JvmInsn::Fcmpg => {
            let rhs = pop_one(stack)?;
            let lhs = pop_one(stack)?;
            let dst = alloc(IrType::Int, value_types);
            insns.push(Stmt {
                line,
                insn: IrInsn::CmpFloat {
                    dst: dst.id,
                    gt_bias: matches!(jinsn, JvmInsn::Fcmpg),
                    lhs: lhs.id,
                    rhs: rhs.id,
                },
            });
            stack.push(dst);
        }
        JvmInsn::Dcmpl | JvmInsn::Dcmpg => {
            let rhs = pop_one(stack)?;
            let lhs = pop_one(stack)?;
            let dst = alloc(IrType::Int, value_types);
            insns.push(Stmt {
                line,
                insn: IrInsn::CmpDouble {
                    dst: dst.id,
                    gt_bias: matches!(jinsn, JvmInsn::Dcmpg),
                    lhs: lhs.id,
                    rhs: rhs.id,
                },
            });
            stack.push(dst);
        }

        // Terminators
        JvmInsn::Ifeq(t)
        | JvmInsn::Ifne(t)
        | JvmInsn::Iflt(t)
        | JvmInsn::Ifge(t)
        | JvmInsn::Ifgt(t)
        | JvmInsn::Ifle(t)
        | JvmInsn::IfNull(t)
        | JvmInsn::IfNonNull(t) => {
            let val = pop_one(stack)?;
            let (cond, is_ref) = match jinsn {
                JvmInsn::Ifeq(_) => (CmpCond::Eq, val.ty.is_ref()),
                JvmInsn::Ifne(_) => (CmpCond::Ne, val.ty.is_ref()),
                JvmInsn::Iflt(_) => (CmpCond::Lt, false),
                JvmInsn::Ifge(_) => (CmpCond::Ge, false),
                JvmInsn::Ifgt(_) => (CmpCond::Gt, false),
                JvmInsn::Ifle(_) => (CmpCond::Le, false),
                JvmInsn::IfNull(_) => (CmpCond::Eq, true),
                JvmInsn::IfNonNull(_) => (CmpCond::Ne, true),
                _ => unreachable!(),
            };
            return Ok(Some(Terminator::IfZero {
                cond,
                value: val.id,
                is_ref,
                true_bb: resolve_bb(*t),
                false_bb: fallthrough_bb(normal_succs),
                line,
            }));
        }
        JvmInsn::IfIcmpeq(t)
        | JvmInsn::IfIcmpne(t)
        | JvmInsn::IfIcmplt(t)
        | JvmInsn::IfIcmpge(t)
        | JvmInsn::IfIcmpgt(t)
        | JvmInsn::IfIcmple(t)
        | JvmInsn::IfAcmpeq(t)
        | JvmInsn::IfAcmpne(t) => {
            let rhs = pop_one(stack)?;
            let lhs = pop_one(stack)?;
            let (cond, is_ref) = match jinsn {
                JvmInsn::IfIcmpeq(_) => (CmpCond::Eq, false),
                JvmInsn::IfIcmpne(_) => (CmpCond::Ne, false),
                JvmInsn::IfIcmplt(_) => (CmpCond::Lt, false),
                JvmInsn::IfIcmpge(_) => (CmpCond::Ge, false),
                JvmInsn::IfIcmpgt(_) => (CmpCond::Gt, false),
                JvmInsn::IfIcmple(_) => (CmpCond::Le, false),
                JvmInsn::IfAcmpeq(_) => (CmpCond::Eq, true),
                JvmInsn::IfAcmpne(_) => (CmpCond::Ne, true),
                _ => unreachable!(),
            };
            return Ok(Some(Terminator::IfCmp {
                cond,
                lhs: lhs.id,
                rhs: rhs.id,
                is_ref,
                true_bb: resolve_bb(*t),
                false_bb: fallthrough_bb(normal_succs),
                line,
            }));
        }
        JvmInsn::Goto(t) => return Ok(Some(Terminator::Goto(resolve_bb(*t)))),
        JvmInsn::TableSwitch {
            default_pc,
            low,
            targets,
        } => {
            let val = pop_one(stack)?;
            let cases = targets
                .iter()
                .enumerate()
                .map(|(off, &tpc)| (*low + off as i32, resolve_bb(tpc)))
                .collect();
            return Ok(Some(Terminator::Switch {
                value: val.id,
                cases,
                default_bb: resolve_bb(*default_pc),
                line,
            }));
        }
        JvmInsn::LookupSwitch { default_pc, pairs } => {
            let val = pop_one(stack)?;
            let cases = pairs
                .iter()
                .map(|&(k, tpc)| (k, resolve_bb(tpc)))
                .collect();
            return Ok(Some(Terminator::Switch {
                value: val.id,
                cases,
                default_bb: resolve_bb(*default_pc),
                line,
            }));
        }
        JvmInsn::Ireturn | JvmInsn::Lreturn | JvmInsn::Freturn | JvmInsn::Dreturn | JvmInsn::Areturn => {
            let v = pop_one(stack)?;
            return Ok(Some(Terminator::Return(Some(v.id), line)));
        }
        JvmInsn::Return => return Ok(Some(Terminator::Return(None, line))),
        JvmInsn::AThrow => {
            let v = pop_one(stack)?;
            return Ok(Some(Terminator::Throw(v.id, line)));
        }

        // Fields & Methods
        JvmInsn::GetStatic(mr) => {
            let ty = IrType::from_descriptor(&mr.descriptor).unwrap();
            let dst = alloc(ty.clone(), value_types);
            insns.push(Stmt {
                line,
                insn: IrInsn::GetStatic {
                    dst: dst.id,
                    owner: mr.owner.clone(),
                    name: mr.name.clone(),
                    descriptor: mr.descriptor.clone(),
                    kind: ty.reg_kind(),
                },
            });
            stack.push(dst);
        }
        JvmInsn::PutStatic(mr) => {
            let val = pop_one(stack)?;
            let ty = IrType::from_descriptor(&mr.descriptor).unwrap();
            insns.push(Stmt {
                line,
                insn: IrInsn::PutStatic {
                    src: val.id,
                    owner: mr.owner.clone(),
                    name: mr.name.clone(),
                    descriptor: mr.descriptor.clone(),
                    kind: ty.reg_kind(),
                },
            });
        }
        JvmInsn::GetField(mr) => {
            let obj = pop_one(stack)?;
            let ty = IrType::from_descriptor(&mr.descriptor).unwrap();
            let dst = alloc(ty.clone(), value_types);
            insns.push(Stmt {
                line,
                insn: IrInsn::GetField {
                    dst: dst.id,
                    object: obj.id,
                    owner: mr.owner.clone(),
                    name: mr.name.clone(),
                    descriptor: mr.descriptor.clone(),
                    kind: ty.reg_kind(),
                },
            });
            stack.push(dst);
        }
        JvmInsn::PutField(mr) => {
            let val = pop_one(stack)?;
            let obj = pop_one(stack)?;
            let ty = IrType::from_descriptor(&mr.descriptor).unwrap();
            insns.push(Stmt {
                line,
                insn: IrInsn::PutField {
                    src: val.id,
                    object: obj.id,
                    owner: mr.owner.clone(),
                    name: mr.name.clone(),
                    descriptor: mr.descriptor.clone(),
                    kind: ty.reg_kind(),
                },
            });
        }
        JvmInsn::InvokeVirtual(mr)
        | JvmInsn::InvokeSpecial(mr)
        | JvmInsn::InvokeStatic(mr)
        | JvmInsn::InvokeInterface(mr) => {
            let has_recv = !matches!(jinsn, JvmInsn::InvokeStatic(_));
            let (params, ret) = parse_method_descriptor(&mr.descriptor).unwrap();
            let total_args = params.len() + usize::from(has_recv);
            let popped = pop_slice(stack, total_args)?;
            let args: Vec<ValueId> = popped.into_iter().map(|t| t.id).collect();
            let kind = match jinsn {
                JvmInsn::InvokeStatic(_) => DexInvokeKind::Static,
                JvmInsn::InvokeInterface(_) => DexInvokeKind::Interface,
                JvmInsn::InvokeVirtual(_) => {
                    if crate::ir::polymorphic_erased_descriptor(&mr.owner, &mr.name).is_some() {
                        DexInvokeKind::Polymorphic
                    } else {
                        DexInvokeKind::Virtual
                    }
                }
                JvmInsn::InvokeSpecial(_) => {
                    if mr.name == "<init>"
                        || (mr.owner == skel.this_class
                            && skel.methods.iter().any(|m| {
                                m.name == mr.name
                                    && m.descriptor == mr.descriptor
                                    && (m.access_flags & 0x0002) != 0
                            }))
                    {
                        DexInvokeKind::Direct
                    } else {
                        DexInvokeKind::Super
                    }
                }
                _ => unreachable!(),
            };
            let dst_tv = IrType::from_descriptor(ret).map(|ty| alloc(ty, value_types));
            insns.push(Stmt {
                line,
                insn: IrInsn::Invoke {
                    dst: dst_tv.as_ref().map(|d| d.id),
                    kind,
                    owner: mr.owner.clone(),
                    name: mr.name.clone(),
                    descriptor: mr.descriptor.clone(),
                    args,
                },
            });
            if let Some(d) = dst_tv {
                stack.push(d);
            }
        }
        JvmInsn::InvokeDynamic(indy) => {
            let bsm = skel
                .bootstrap_methods
                .get(indy.bsm_index as usize)
                .ok_or_else(|| anyhow::anyhow!("missing BootstrapMethod #{}", indy.bsm_index))?
                .clone();
            let (params, ret) = parse_method_descriptor(&indy.descriptor).unwrap();
            let popped = pop_slice(stack, params.len())?;
            let args: Vec<ValueId> = popped.into_iter().map(|t| t.id).collect();
            let dst_tv = IrType::from_descriptor(ret).map(|ty| alloc(ty, value_types));
            insns.push(Stmt {
                line,
                insn: IrInsn::InvokeDynamic {
                    dst: dst_tv.as_ref().map(|d| d.id),
                    bsm,
                    name: indy.name.clone(),
                    descriptor: indy.descriptor.clone(),
                    args,
                },
            });
            if let Some(d) = dst_tv {
                stack.push(d);
            }
        }
        JvmInsn::New(cls) => {
            let desc = class_internal_to_descriptor(cls);
            let dst = alloc(IrType::Ref(desc.clone()), value_types);
            insns.push(Stmt {
                line,
                insn: IrInsn::NewInstance {
                    dst: dst.id,
                    class_desc: desc,
                },
            });
            stack.push(dst);
        }
        JvmInsn::NewArray(pat) => {
            let len = pop_one(stack)?;
            let desc = pat.descriptor().to_owned();
            let dst = alloc(IrType::Ref(desc.clone()), value_types);
            insns.push(Stmt {
                line,
                insn: IrInsn::NewArray {
                    dst: dst.id,
                    len: len.id,
                    array_desc: desc,
                },
            });
            stack.push(dst);
        }
        JvmInsn::ANewArray(cls) => {
            let len = pop_one(stack)?;
            let desc = format!("[{}", class_internal_to_descriptor(cls));
            let dst = alloc(IrType::Ref(desc.clone()), value_types);
            insns.push(Stmt {
                line,
                insn: IrInsn::NewArray {
                    dst: dst.id,
                    len: len.id,
                    array_desc: desc,
                },
            });
            stack.push(dst);
        }
        JvmInsn::ArrayLength => {
            let arr = pop_one(stack)?;
            let dst = alloc(IrType::Int, value_types);
            insns.push(Stmt {
                line,
                insn: IrInsn::ArrayLength {
                    dst: dst.id,
                    array: arr.id,
                },
            });
            stack.push(dst);
        }
        JvmInsn::CheckCast(cls) => {
            let top = pop_one(stack)?;
            let desc = class_internal_to_descriptor(cls);
            let dst = alloc(IrType::Ref(desc.clone()), value_types);
            insns.push(Stmt {
                line,
                insn: IrInsn::CheckCast {
                    dst: dst.id,
                    value: top.id,
                    type_desc: desc,
                },
            });
            stack.push(dst);
        }
        JvmInsn::InstanceOf(cls) => {
            let val = pop_one(stack)?;
            let desc = class_internal_to_descriptor(cls);
            let dst = alloc(IrType::Int, value_types);
            insns.push(Stmt {
                line,
                insn: IrInsn::InstanceOf {
                    dst: dst.id,
                    value: val.id,
                    type_desc: desc,
                },
            });
            stack.push(dst);
        }
        JvmInsn::MonitorEnter => {
            let obj = pop_one(stack)?;
            insns.push(Stmt {
                line,
                insn: IrInsn::MonitorEnter { object: obj.id },
            });
        }
        JvmInsn::MonitorExit => {
            let obj = pop_one(stack)?;
            insns.push(Stmt {
                line,
                insn: IrInsn::MonitorExit { object: obj.id },
            });
        }
        JvmInsn::MultiANewArray {
            descriptor,
            dimensions,
        } => {
            let dims = pop_slice(stack, *dimensions as usize)?;
            let full_desc = class_internal_to_descriptor(descriptor);
            let dst = lower_multianewarray(
                &full_desc,
                &dims,
                line,
                value_types,
                insns,
            );
            stack.push(dst);
        }
        JvmInsn::Jsr(_) | JvmInsn::Ret(_) => bail!("legacy JSR/RET unsupported"),
    }

    Ok(None)
}

fn lower_multianewarray(
    array_desc: &str,
    dims: &[TypedVal],
    line: Option<u32>,
    value_types: &mut Vec<IrType>,
    insns: &mut Vec<Stmt>,
) -> TypedVal {
    let alloc = |ty: IrType, vtypes: &mut Vec<IrType>| -> TypedVal {
        let id = ValueId(vtypes.len() as u32);
        vtypes.push(ty.clone());
        TypedVal { id, ty }
    };

    // Build `int[dims.len()]` holding each dimension.
    let len_val = alloc(IrType::Int, value_types);
    insns.push(Stmt {
        line,
        insn: IrInsn::ConstInt {
            dst: len_val.id,
            value: dims.len() as i32,
        },
    });
    let dims_arr = alloc(IrType::Ref("[I".to_owned()), value_types);
    insns.push(Stmt {
        line,
        insn: IrInsn::NewArray {
            dst: dims_arr.id,
            len: len_val.id,
            array_desc: "[I".to_owned(),
        },
    });
    for (idx, dim_tv) in dims.iter().enumerate() {
        let idx_val = alloc(IrType::Int, value_types);
        insns.push(Stmt {
            line,
            insn: IrInsn::ConstInt {
                dst: idx_val.id,
                value: idx as i32,
            },
        });
        insns.push(Stmt {
            line,
            insn: IrInsn::ArrayPut {
                src: dim_tv.id,
                array: dims_arr.id,
                index: idx_val.id,
                elem_kind: ArrayElemKind::Int,
            },
        });
    }

    // Component type after stripping `dims.len()` leading `[`s.
    let component_desc = array_desc
        .strip_prefix(&"[".repeat(dims.len()))
        .unwrap_or("Ljava/lang/Object;");
    let comp_class = alloc(IrType::Ref("Ljava/lang/Class;".to_owned()), value_types);
    if let Some(wrapper) = primitive_wrapper_internal(component_desc) {
        insns.push(Stmt {
            line,
            insn: IrInsn::GetStatic {
                dst: comp_class.id,
                owner: wrapper.to_owned(),
                name: "TYPE".to_owned(),
                descriptor: "Ljava/lang/Class;".to_owned(),
                kind: RegKind::Ref,
            },
        });
    } else {
        insns.push(Stmt {
            line,
            insn: IrInsn::ConstClass {
                dst: comp_class.id,
                descriptor: component_desc.to_owned(),
            },
        });
    }

    let raw_obj = alloc(IrType::Ref("Ljava/lang/Object;".to_owned()), value_types);
    insns.push(Stmt {
        line,
        insn: IrInsn::Invoke {
            dst: Some(raw_obj.id),
            kind: DexInvokeKind::Static,
            owner: "java/lang/reflect/Array".to_owned(),
            name: "newInstance".to_owned(),
            descriptor: "(Ljava/lang/Class;[I)Ljava/lang/Object;".to_owned(),
            args: vec![comp_class.id, dims_arr.id],
        },
    });
    let typed_arr = alloc(IrType::Ref(array_desc.to_owned()), value_types);
    insns.push(Stmt {
        line,
        insn: IrInsn::CheckCast {
            dst: typed_arr.id,
            value: raw_obj.id,
            type_desc: array_desc.to_owned(),
        },
    });
    typed_arr
}

fn primitive_wrapper_internal(desc: &str) -> Option<&'static str> {
    Some(match desc {
        "Z" => "java/lang/Boolean",
        "B" => "java/lang/Byte",
        "C" => "java/lang/Character",
        "S" => "java/lang/Short",
        "I" => "java/lang/Integer",
        "J" => "java/lang/Long",
        "F" => "java/lang/Float",
        "D" => "java/lang/Double",
        _ => return None,
    })
}

fn prim_of(insn: &JvmInsn) -> PrimKind {
    match insn {
        JvmInsn::Iadd
        | JvmInsn::Isub
        | JvmInsn::Imul
        | JvmInsn::Idiv
        | JvmInsn::Irem
        | JvmInsn::Iand
        | JvmInsn::Ior
        | JvmInsn::Ixor
        | JvmInsn::Ishl
        | JvmInsn::Ishr
        | JvmInsn::Iushr => PrimKind::Int,
        JvmInsn::Ladd
        | JvmInsn::Lsub
        | JvmInsn::Lmul
        | JvmInsn::Ldiv
        | JvmInsn::Lrem
        | JvmInsn::Land
        | JvmInsn::Lor
        | JvmInsn::Lxor
        | JvmInsn::Lshl
        | JvmInsn::Lshr
        | JvmInsn::Lushr => PrimKind::Long,
        JvmInsn::Fadd | JvmInsn::Fsub | JvmInsn::Fmul | JvmInsn::Fdiv | JvmInsn::Frem => {
            PrimKind::Float
        }
        JvmInsn::Dadd | JvmInsn::Dsub | JvmInsn::Dmul | JvmInsn::Ddiv | JvmInsn::Drem => {
            PrimKind::Double
        }
        _ => unreachable!(),
    }
}

fn emit_bin(
    op: BinOp,
    kind: PrimKind,
    stack: &mut Vec<TypedVal>,
    value_types: &mut Vec<IrType>,
    line: Option<u32>,
    insns: &mut Vec<Stmt>,
) -> Result<()> {
    let rhs = pop_one(stack)?;
    let lhs = pop_one(stack)?;
    let ty = match kind {
        PrimKind::Int => IrType::Int,
        PrimKind::Long => IrType::Long,
        PrimKind::Float => IrType::Float,
        PrimKind::Double => IrType::Double,
    };
    let id = ValueId(value_types.len() as u32);
    value_types.push(ty.clone());
    insns.push(Stmt {
        line,
        insn: IrInsn::Binary {
            dst: id,
            op,
            kind,
            lhs: lhs.id,
            rhs: rhs.id,
        },
    });
    stack.push(TypedVal { id, ty });
    Ok(())
}

fn emit_un(
    op: UnOp,
    dst_ty: IrType,
    stack: &mut Vec<TypedVal>,
    value_types: &mut Vec<IrType>,
    line: Option<u32>,
    insns: &mut Vec<Stmt>,
) -> Result<()> {
    let src = pop_one(stack)?;
    let id = ValueId(value_types.len() as u32);
    value_types.push(dst_ty.clone());
    insns.push(Stmt {
        line,
        insn: IrInsn::Unary {
            dst: id,
            op,
            src: src.id,
        },
    });
    stack.push(TypedVal { id, ty: dst_ty });
    Ok(())
}

fn build_merge_copies(
    src_stack: &[TypedVal],
    src_locals: &[Option<TypedVal>],
    dst_stack: &[TypedVal],
    dst_locals: &[Option<TypedVal>],
    value_types: &mut Vec<IrType>,
) -> Vec<Stmt> {
    let mut copies = Vec::new();
    for (s, d) in src_stack.iter().zip(dst_stack.iter()) {
        if s.id != d.id {
            copies.push((d.id, s.id, d.ty.clone()));
        }
    }
    for (s_opt, d_opt) in src_locals.iter().zip(dst_locals.iter()) {
        if let (Some(s), Some(d)) = (s_opt, d_opt)
            && s.id != d.id
        {
            copies.push((d.id, s.id, d.ty.clone()));
        }
    }
    let mut stmts = Vec::with_capacity(copies.len());
    emit_parallel_copies(copies, None, value_types, &mut stmts);
    stmts
}

fn remap_terminator(term: &mut Terminator, map: &FxHashMap<usize, BlockId>) {
    let patch = |bb: &mut BlockId| {
        if let Some(&new_bb) = map.get(&(bb.0 as usize)) {
            *bb = new_bb;
        }
    };
    match term {
        Terminator::Return(_, _) | Terminator::Throw(_, _) => {}
        Terminator::Goto(bb) => patch(bb),
        Terminator::IfZero {
            true_bb, false_bb, ..
        }
        | Terminator::IfCmp {
            true_bb, false_bb, ..
        } => {
            patch(true_bb);
            patch(false_bb);
        }
        Terminator::Switch {
            cases, default_bb, ..
        } => {
            for (_, bb) in cases.iter_mut() {
                patch(bb);
            }
            patch(default_bb);
        }
    }
}

fn wrap_synchronized_method(
    blocks: &mut Vec<BasicBlock>,
    value_types: &mut Vec<IrType>,
    this_class: &str,
    is_static: bool,
) {
    let param_end = blocks[0]
        .insns
        .iter()
        .take_while(|s| matches!(s.insn, IrInsn::Param { .. }))
        .count();
    let mut entry_insns: Vec<Stmt> = blocks[0].insns.drain(..param_end).collect();

    let lock_obj = if !is_static {
        entry_insns
            .iter()
            .find_map(|s| match s.insn {
                IrInsn::Param {
                    dst,
                    slot_offset: 0,
                    ..
                } => Some(dst),
                _ => None,
            })
            .expect("instance synchronized method missing receiver Param")
    } else {
        let id = ValueId(value_types.len() as u32);
        value_types.push(IrType::Ref("Ljava/lang/Class;".to_owned()));
        entry_insns.push(Stmt {
            line: None,
            insn: IrInsn::ConstClass {
                dst: id,
                descriptor: class_internal_to_descriptor(this_class),
            },
        });
        id
    };

    entry_insns.push(Stmt {
        line: None,
        insn: IrInsn::MonitorEnter { object: lock_obj },
    });

    let shift_map: FxHashMap<usize, BlockId> = (0..blocks.len())
        .map(|k| (k, BlockId((k + 1) as u32)))
        .collect();
    for blk in blocks.iter_mut() {
        blk.id = BlockId(blk.id.0 + 1);
        remap_terminator(&mut blk.terminator, &shift_map);
        for ch in &mut blk.catch_handlers {
            ch.target_bb = BlockId(ch.target_bb.0 + 1);
        }
    }

    blocks.insert(
        0,
        BasicBlock {
            id: BlockId(0),
            insns: entry_insns,
            terminator: Terminator::Goto(BlockId(1)),
            catch_handlers: Vec::new(),
        },
    );

    let orig_end = blocks.len();
    let sync_catch_bb_id = BlockId(orig_end as u32);
    let mut needs_sync_catch = false;
    for blk in &mut blocks[1..orig_end] {
        let may_throw = blk.insns.iter().any(|s| crate::opt::insn_may_throw(&s.insn))
            || matches!(blk.terminator, Terminator::Throw(..));
        if may_throw && !blk.catch_handlers.iter().any(|ch| ch.catch_type.is_none()) {
            blk.catch_handlers.push(CatchHandler {
                catch_type: None,
                target_bb: sync_catch_bb_id,
            });
            needs_sync_catch = true;
        }
    }

    if needs_sync_catch {
        let exc_id = ValueId(value_types.len() as u32);
        let exc_ty = IrType::Ref("Ljava/lang/Throwable;".to_owned());
        value_types.push(exc_ty.clone());
        blocks.push(BasicBlock {
            id: sync_catch_bb_id,
            insns: vec![
                Stmt {
                    line: None,
                    insn: IrInsn::MoveException {
                        dst: exc_id,
                        ty: exc_ty,
                    },
                },
                Stmt {
                    line: None,
                    insn: IrInsn::MonitorExit { object: lock_obj },
                },
            ],
            terminator: Terminator::Throw(exc_id, None),
            catch_handlers: Vec::new(),
        });
    }

    for idx in 1..orig_end {
        if let Terminator::Return(ret_opt, line) = blocks[idx].terminator {
            if blocks[idx].catch_handlers.is_empty() {
                blocks[idx].insns.push(Stmt {
                    line,
                    insn: IrInsn::MonitorExit { object: lock_obj },
                });
            } else {
                let exit_id = BlockId(blocks.len() as u32);
                blocks[idx].terminator = Terminator::Goto(exit_id);
                blocks.push(BasicBlock {
                    id: exit_id,
                    insns: vec![Stmt {
                        line,
                        insn: IrInsn::MonitorExit { object: lock_obj },
                    }],
                    terminator: Terminator::Return(ret_opt, line),
                    catch_handlers: Vec::new(),
                });
            }
        }
    }
}

fn line_at_pc(table: &[r8x_classfile::LineNumberEntry], pc: u32) -> Option<u32> {
    let mut best: Option<(u32, u32)> = None;
    for entry in table {
        if entry.start_pc <= pc {
            match best {
                None => best = Some((entry.start_pc, entry.line_number)),
                Some((best_pc, _)) if entry.start_pc >= best_pc => {
                    best = Some((entry.start_pc, entry.line_number));
                }
                _ => {}
            }
        }
    }
    best.map(|(_, line)| line)
}

fn pop_one<T>(stack: &mut Vec<T>) -> Result<T> {
    stack
        .pop()
        .ok_or_else(|| anyhow::anyhow!("JVM operand stack underflow"))
}

fn pop_n<T>(stack: &mut Vec<T>, count: usize) -> Result<()> {
    if stack.len() < count {
        bail!(
            "JVM operand stack underflow: needed {count}, had {}",
            stack.len()
        );
    }
    stack.truncate(stack.len() - count);
    Ok(())
}

fn pop_slice<T>(stack: &mut Vec<T>, count: usize) -> Result<Vec<T>> {
    if stack.len() < count {
        bail!(
            "JVM operand stack underflow: needed {count}, had {}",
            stack.len()
        );
    }
    Ok(stack.split_off(stack.len() - count))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shake::ShakenClass;
    use r8x_classfile::{ClasspathRole, parse_class_skeleton};

    #[test]
    fn ifzero_keeps_distinct_true_and_fallthrough_blocks() {
        // Minimal class A { public static int m(int x) { return x == 0 ? 2 : 1; } }
        let mut cf = Vec::new();
        cf.extend_from_slice(&[0xCA, 0xFE, 0xBA, 0xBE, 0x00, 0x00, 0x00, 0x41]); // magic + v65
        cf.extend_from_slice(&6u16.to_be_bytes()); // constant_pool_count = 6
        // #1 Utf8 "A"
        cf.push(1);
        cf.extend_from_slice(&1u16.to_be_bytes());
        cf.push(b'A');
        // #2 Class #1
        cf.push(7);
        cf.extend_from_slice(&1u16.to_be_bytes());
        // #3 Utf8 "m"
        cf.push(1);
        cf.extend_from_slice(&1u16.to_be_bytes());
        cf.push(b'm');
        // #4 Utf8 "(I)I"
        cf.push(1);
        cf.extend_from_slice(&4u16.to_be_bytes());
        cf.extend_from_slice(b"(I)I");
        // #5 Utf8 "Code"
        cf.push(1);
        cf.extend_from_slice(&4u16.to_be_bytes());
        cf.extend_from_slice(b"Code");
        cf.extend_from_slice(&0x0021u16.to_be_bytes()); // access_flags
        cf.extend_from_slice(&2u16.to_be_bytes()); // this_class
        cf.extend_from_slice(&0u16.to_be_bytes()); // super_class
        cf.extend_from_slice(&0u16.to_be_bytes()); // interfaces_count
        cf.extend_from_slice(&0u16.to_be_bytes()); // fields_count
        cf.extend_from_slice(&1u16.to_be_bytes()); // methods_count
        // method: PUBLIC | STATIC, name #3, desc #4, 1 attr (#5 Code)
        cf.extend_from_slice(&0x0009u16.to_be_bytes());
        cf.extend_from_slice(&3u16.to_be_bytes());
        cf.extend_from_slice(&4u16.to_be_bytes());
        cf.extend_from_slice(&1u16.to_be_bytes());
        cf.extend_from_slice(&5u16.to_be_bytes()); // Code name_idx
        cf.extend_from_slice(&20u32.to_be_bytes()); // attr len
        cf.extend_from_slice(&2u16.to_be_bytes()); // max_stack
        cf.extend_from_slice(&1u16.to_be_bytes()); // max_locals
        cf.extend_from_slice(&8u32.to_be_bytes()); // code_length
        // 0: iload_0; 1: ifeq +5 -> 6; 4: iconst_1; 5: ireturn; 6: iconst_2; 7: ireturn
        cf.extend_from_slice(&[0x1a, 0x99, 0x00, 0x05, 0x04, 0xac, 0x05, 0xac]);
        cf.extend_from_slice(&0u16.to_be_bytes()); // exception_table_length
        cf.extend_from_slice(&0u16.to_be_bytes()); // code_attrs_count
        cf.extend_from_slice(&0u16.to_be_bytes()); // class_attrs_count

        let skel = parse_class_skeleton(&cf).unwrap();
        let loaded = [LoadedSkeleton {
            role: ClasspathRole::Program,
            skeleton: &skel,
        }];
        let shaken = ShakenSet {
            classes: vec![ShakenClass {
                class_idx: 0,
                keep_flags: KeepFlags::REACHABLE,
                keep_fields: Vec::new(),
                keep_methods: vec![(0, KeepFlags::REACHABLE)],
            }],
            ..Default::default()
        };
        let prog = lower_shaken_program(&loaded, &[&cf], &shaken).unwrap();
        let m = &prog.classes[0].methods[0];
        let Terminator::IfZero {
            true_bb, false_bb, ..
        } = m.blocks[0].terminator
        else {
            panic!("expected IfZero terminator, got {:?}", m.blocks[0].terminator);
        };
        assert_ne!(true_bb, false_bb);

        let ret_const = |bb: BlockId| -> i32 {
            m.blocks[bb.0 as usize]
                .insns
                .iter()
                .find_map(|s| match s.insn {
                    IrInsn::ConstInt { value, .. } => Some(value),
                    _ => None,
                })
                .expect("expected ConstInt")
        };
        assert_eq!(ret_const(true_bb), 2);
        assert_eq!(ret_const(false_bb), 1);
    }

    #[test]
    fn try_block_throwing_before_local_overwrite_keeps_handler_local_live_across_merge() {
        let mut live_blk = JvmBlock {
            start_pc: 10,
            insns: vec![
                (10, JvmInsn::ArrayLength),
                (13, JvmInsn::Iconst(1)),
                (14, JvmInsn::Istore(0)),
            ],
            normal_succs: vec![2],
            catch_handlers: vec![(1, None)],
            has_throwing_insn: true,
        };
        let catch_blk = JvmBlock {
            start_pc: 20,
            insns: vec![
                (20, JvmInsn::Astore(1)),
                (21, JvmInsn::Iload(0)),
                (22, JvmInsn::Ireturn),
            ],
            normal_succs: Vec::new(),
            catch_handlers: Vec::new(),
            has_throwing_insn: false,
        };
        let ret_blk = JvmBlock {
            start_pc: 30,
            insns: vec![(30, JvmInsn::Iload(0)), (31, JvmInsn::Ireturn)],
            normal_succs: Vec::new(),
            catch_handlers: Vec::new(),
            has_throwing_insn: false,
        };
        live_blk.has_throwing_insn = true;
        let (live_in, _) = compute_local_liveness(&[live_blk, catch_blk, ret_blk], 2);
        assert!(
            live_in[0][0],
            "local 0 read by catch handler must remain live-in before throwing insn even when overwritten later in block 0"
        );

        let overwritten_first = JvmBlock {
            start_pc: 10,
            insns: vec![
                (10, JvmInsn::Iconst(1)),
                (11, JvmInsn::Istore(0)),
                (12, JvmInsn::ArrayLength),
            ],
            normal_succs: vec![2],
            catch_handlers: vec![(1, None)],
            has_throwing_insn: true,
        };
        let catch_blk2 = JvmBlock {
            start_pc: 20,
            insns: vec![
                (20, JvmInsn::Astore(1)),
                (21, JvmInsn::Iload(0)),
                (22, JvmInsn::Ireturn),
            ],
            normal_succs: Vec::new(),
            catch_handlers: Vec::new(),
            has_throwing_insn: false,
        };
        let ret_blk2 = JvmBlock {
            start_pc: 30,
            insns: vec![(30, JvmInsn::Iload(0)), (31, JvmInsn::Ireturn)],
            normal_succs: Vec::new(),
            catch_handlers: Vec::new(),
            has_throwing_insn: false,
        };
        let (live_in2, _) = compute_local_liveness(&[overwritten_first, catch_blk2, ret_blk2], 2);
        assert!(
            !live_in2[0][0],
            "local 0 overwritten before any throwing insn does not need entry value for catch handler"
        );
    }

    #[test]
    fn emit_parallel_copies_resolves_chains_cycles_and_broadcasts() {
        let exec = |init: &[i32], ops: &[(ValueId, ValueId, IrType)]| -> Vec<i32> {
            let mut vtypes = vec![IrType::Int; init.len()];
            let mut stmts = Vec::new();
            emit_parallel_copies(ops.to_vec(), None, &mut vtypes, &mut stmts);
            let mut regs = init.to_vec();
            regs.resize(vtypes.len(), 0);
            for s in stmts {
                let IrInsn::Copy { dst, src, .. } = s.insn else {
                    panic!("expected Copy, got {:?}", s.insn);
                };
                regs[dst.0 as usize] = regs[src.0 as usize];
            }
            regs[..init.len()].to_vec()
        };

        // 1. Chain like NodeChain.findRootChain: (v1 <- v4, v3 <- v1)
        let mut vtypes = vec![IrType::Int; 5];
        let mut stmts = Vec::new();
        emit_parallel_copies(
            vec![
                (ValueId(1), ValueId(4), IrType::Int),
                (ValueId(3), ValueId(1), IrType::Int),
            ],
            None,
            &mut vtypes,
            &mut stmts,
        );
        assert_eq!(stmts.len(), 2);
        assert!(matches!(
            stmts[0].insn,
            IrInsn::Copy {
                dst: ValueId(3),
                src: ValueId(1),
                ..
            }
        ));
        assert!(matches!(
            stmts[1].insn,
            IrInsn::Copy {
                dst: ValueId(1),
                src: ValueId(4),
                ..
            }
        ));

        // 2. 2-cycle swap (v0 <-> v1) + 3-cycle + fan-out broadcast.
        let got_swap = exec(
            &[10, 20],
            &[
                (ValueId(0), ValueId(1), IrType::Int),
                (ValueId(1), ValueId(0), IrType::Int),
            ],
        );
        assert_eq!(got_swap, vec![20, 10]);

        let got_complex = exec(
            &[100, 200, 300, 400, 500],
            &[
                (ValueId(0), ValueId(1), IrType::Int),
                (ValueId(1), ValueId(2), IrType::Int),
                (ValueId(2), ValueId(0), IrType::Int),
                (ValueId(3), ValueId(0), IrType::Int),
                (ValueId(4), ValueId(3), IrType::Int),
            ],
        );
        assert_eq!(got_complex, vec![200, 300, 100, 100, 400]);
    }

    #[test]
    fn find_root_chain_loop_preserves_lagging_root_before_advancing_current() {
        // Class A { A p; static A m(A x) { A current = x, root = x; while (current != null) { root = current; current = current.p; } return root; } }
        let mut cf = Vec::new();
        cf.extend_from_slice(&[0xCA, 0xFE, 0xBA, 0xBE, 0x00, 0x00, 0x00, 0x41]);
        cf.extend_from_slice(&10u16.to_be_bytes()); // constant_pool_count = 10
        let push_utf8 = |buf: &mut Vec<u8>, s: &[u8]| {
            buf.push(1);
            buf.extend_from_slice(&(s.len() as u16).to_be_bytes());
            buf.extend_from_slice(s);
        };
        push_utf8(&mut cf, b"A"); // #1
        cf.push(7);
        cf.extend_from_slice(&1u16.to_be_bytes()); // #2 Class A
        push_utf8(&mut cf, b"m"); // #3
        push_utf8(&mut cf, b"(LA;)LA;"); // #4
        push_utf8(&mut cf, b"Code"); // #5
        push_utf8(&mut cf, b"p"); // #6
        push_utf8(&mut cf, b"LA;"); // #7
        cf.push(12);
        cf.extend_from_slice(&6u16.to_be_bytes());
        cf.extend_from_slice(&7u16.to_be_bytes()); // #8 NameAndType p:LA;
        cf.push(9);
        cf.extend_from_slice(&2u16.to_be_bytes());
        cf.extend_from_slice(&8u16.to_be_bytes()); // #9 Fieldref A.p:LA;

        cf.extend_from_slice(&0x0021u16.to_be_bytes());
        cf.extend_from_slice(&2u16.to_be_bytes()); // this
        cf.extend_from_slice(&0u16.to_be_bytes()); // super
        cf.extend_from_slice(&0u16.to_be_bytes()); // ifaces
        cf.extend_from_slice(&0u16.to_be_bytes()); // fields
        cf.extend_from_slice(&1u16.to_be_bytes()); // methods

        cf.extend_from_slice(&0x0009u16.to_be_bytes()); // PUBLIC | STATIC
        cf.extend_from_slice(&3u16.to_be_bytes());
        cf.extend_from_slice(&4u16.to_be_bytes());
        cf.extend_from_slice(&1u16.to_be_bytes());
        cf.extend_from_slice(&5u16.to_be_bytes()); // Code
        cf.extend_from_slice(&32u32.to_be_bytes()); // 12 + 20
        cf.extend_from_slice(&2u16.to_be_bytes()); // max_stack
        cf.extend_from_slice(&3u16.to_be_bytes()); // max_locals
        cf.extend_from_slice(&20u32.to_be_bytes()); // code_length
        cf.extend_from_slice(&[
            0x2a, // 0: aload_0
            0x59, // 1: dup
            0x4d, // 2: astore_2 (root)
            0x4c, // 3: astore_1 (current)
            0x2b, // 4: aload_1
            0xc6, 0x00, 0x0d, // 5: ifnull -> 18
            0x2b, // 8: aload_1
            0x4d, // 9: astore_2 (root = current)
            0x2b, // 10: aload_1
            0xb4, 0x00, 0x09, // 11: getfield A.p
            0x4c, // 14: astore_1 (current = current.p)
            0xa7, 0xff, 0xf5, // 15: goto -> 4
            0x2c, // 18: aload_2
            0xb0, // 19: areturn
        ]);
        cf.extend_from_slice(&0u16.to_be_bytes()); // exception_table
        cf.extend_from_slice(&0u16.to_be_bytes()); // code_attrs
        cf.extend_from_slice(&0u16.to_be_bytes()); // class_attrs

        let skel = parse_class_skeleton(&cf).unwrap();
        let loaded = [LoadedSkeleton {
            role: ClasspathRole::Program,
            skeleton: &skel,
        }];
        let shaken = ShakenSet {
            classes: vec![ShakenClass {
                class_idx: 0,
                keep_flags: KeepFlags::REACHABLE,
                keep_fields: Vec::new(),
                keep_methods: vec![(0, KeepFlags::REACHABLE)],
            }],
            ..Default::default()
        };
        let prog = lower_shaken_program(&loaded, &[&cf], &shaken).unwrap();
        let m = &prog.classes[0].methods[0];
        let loop_body = m
            .blocks
            .iter()
            .find(|b| b.insns.iter().any(|s| matches!(s.insn, IrInsn::GetField { .. })))
            .expect("expected loop body with GetField");
        let getfield_dst = loop_body
            .insns
            .iter()
            .find_map(|s| match s.insn {
                IrInsn::GetField { dst, .. } => Some(dst),
                _ => None,
            })
            .unwrap();
        let copies: Vec<(ValueId, ValueId)> = loop_body
            .insns
            .iter()
            .filter_map(|s| match s.insn {
                IrInsn::Copy { dst, src, .. } => Some((dst, src)),
                _ => None,
            })
            .collect();
        assert_eq!(copies.len(), 2, "expected 2 merge copies, got {copies:?}");
        // First copy must snapshot old `current` (`src`) into `root`, BEFORE `current` is overwritten by `getfield_dst`.
        assert_eq!(
            copies[0].1, copies[1].0,
            "first copy must read old current ({:?}) before second copy overwrites it: {copies:?}",
            copies[1].0
        );
        assert_eq!(copies[1].1, getfield_dst);
    }

    #[test]
    fn pc_0_loop_backedge_does_not_reexecute_params() {
        let mut cf = Vec::new();
        cf.extend_from_slice(&[0xCA, 0xFE, 0xBA, 0xBE, 0x00, 0x00, 0x00, 0x41]);
        cf.extend_from_slice(&6u16.to_be_bytes());
        let push_utf8 = |buf: &mut Vec<u8>, s: &[u8]| {
            buf.push(1);
            buf.extend_from_slice(&(s.len() as u16).to_be_bytes());
            buf.extend_from_slice(s);
        };
        push_utf8(&mut cf, b"A"); // #1
        cf.push(7);
        cf.extend_from_slice(&1u16.to_be_bytes()); // #2
        push_utf8(&mut cf, b"m"); // #3
        push_utf8(&mut cf, b"(I)I"); // #4
        push_utf8(&mut cf, b"Code"); // #5
        cf.extend_from_slice(&0x0021u16.to_be_bytes());
        cf.extend_from_slice(&2u16.to_be_bytes());
        cf.extend_from_slice(&0u16.to_be_bytes());
        cf.extend_from_slice(&0u16.to_be_bytes());
        cf.extend_from_slice(&0u16.to_be_bytes());
        cf.extend_from_slice(&1u16.to_be_bytes());
        cf.extend_from_slice(&0x0009u16.to_be_bytes());
        cf.extend_from_slice(&3u16.to_be_bytes());
        cf.extend_from_slice(&4u16.to_be_bytes());
        cf.extend_from_slice(&1u16.to_be_bytes());
        cf.extend_from_slice(&5u16.to_be_bytes());
        cf.extend_from_slice(&24u32.to_be_bytes()); // 12 + 12
        cf.extend_from_slice(&1u16.to_be_bytes());
        cf.extend_from_slice(&1u16.to_be_bytes());
        cf.extend_from_slice(&12u32.to_be_bytes());
        cf.extend_from_slice(&[
            0x1a, // 0: iload_0
            0x9e, 0x00, 0x09, // 1: ifle -> 10
            0x84, 0x00, 0xff, // 4: iinc 0, -1
            0xa7, 0xff, 0xf9, // 7: goto -> 0
            0x1a, // 10: iload_0
            0xac, // 11: ireturn
        ]);
        cf.extend_from_slice(&0u16.to_be_bytes());
        cf.extend_from_slice(&0u16.to_be_bytes());
        cf.extend_from_slice(&0u16.to_be_bytes());

        let skel = parse_class_skeleton(&cf).unwrap();
        let loaded = [LoadedSkeleton {
            role: ClasspathRole::Program,
            skeleton: &skel,
        }];
        let shaken = ShakenSet {
            classes: vec![ShakenClass {
                class_idx: 0,
                keep_flags: KeepFlags::REACHABLE,
                keep_fields: Vec::new(),
                keep_methods: vec![(0, KeepFlags::REACHABLE)],
            }],
            ..Default::default()
        };
        let prog = lower_shaken_program(&loaded, &[&cf], &shaken).unwrap();
        let m = &prog.classes[0].methods[0];
        assert!(matches!(m.blocks[0].terminator, Terminator::Goto(BlockId(1))));
        for blk in &m.blocks {
            assert!(
                !blk.terminator.successors().contains(&BlockId(0)),
                "synthetic entry BlockId(0) must never be a branch target: {:?}",
                blk
            );
        }
    }

    #[test]
    fn handler_home_sync_snapshots_aliased_stack_and_locals() {
        let mut value_types = vec![IrType::Int, IrType::Int, IrType::Int];
        let home0 = TypedVal {
            id: ValueId(0),
            ty: IrType::Int,
        };
        let written = TypedVal {
            id: ValueId(1),
            ty: IrType::Int,
        };
        let mut stack = vec![home0.clone()];
        let mut locals = vec![Some(written.clone()), Some(home0.clone())];
        let handler_home = vec![vec![Some(home0), None]];
        let mut insns = Vec::new();
        emit_handler_home_sync_slot(
            0,
            &written,
            &[0],
            &handler_home,
            &mut stack,
            &mut locals,
            None,
            &mut value_types,
            &mut insns,
        );
        assert_eq!(insns.len(), 2);
        let tmp_id = match insns[0].insn {
            IrInsn::Copy {
                dst,
                src: ValueId(0),
                ..
            } => dst,
            ref other => panic!("expected snapshot copy first, got {other:?}"),
        };
        assert_eq!(stack[0].id, tmp_id);
        assert_eq!(locals[1].as_ref().unwrap().id, tmp_id);
        assert!(matches!(
            insns[1].insn,
            IrInsn::Copy {
                dst: ValueId(0),
                src: ValueId(1),
                ..
            }
        ));
    }

    #[test]
    fn synchronized_instance_and_static_methods_emit_monitor_entry_exit_and_catch() {
        // Instance synchronized: 0: aload_0; 1: invokevirtual S.notifyAll; 4: iconst_1; 5: ireturn
        // Static synchronized: 0: iload_0; 1: iconst_1; 2: iadd; 3: ireturn
        let build = |is_static: bool| -> IrMethod {
            let mut cf = Vec::new();
            cf.extend_from_slice(&[0xCA, 0xFE, 0xBA, 0xBE, 0x00, 0x00, 0x00, 0x41]);
            let push_utf8 = |buf: &mut Vec<u8>, s: &[u8]| {
                buf.push(1);
                buf.extend_from_slice(&(s.len() as u16).to_be_bytes());
                buf.extend_from_slice(s);
            };
            if is_static {
                cf.extend_from_slice(&6u16.to_be_bytes());
                push_utf8(&mut cf, b"S"); // #1
                cf.push(7);
                cf.extend_from_slice(&1u16.to_be_bytes()); // #2
                push_utf8(&mut cf, b"f"); // #3
                push_utf8(&mut cf, b"(I)I"); // #4
                push_utf8(&mut cf, b"Code"); // #5
            } else {
                cf.extend_from_slice(&10u16.to_be_bytes());
                push_utf8(&mut cf, b"S"); // #1
                cf.push(7);
                cf.extend_from_slice(&1u16.to_be_bytes()); // #2
                push_utf8(&mut cf, b"f"); // #3
                push_utf8(&mut cf, b"()I"); // #4
                push_utf8(&mut cf, b"Code"); // #5
                push_utf8(&mut cf, b"notifyAll"); // #6
                push_utf8(&mut cf, b"()V"); // #7
                cf.push(12);
                cf.extend_from_slice(&6u16.to_be_bytes());
                cf.extend_from_slice(&7u16.to_be_bytes()); // #8
                cf.push(10);
                cf.extend_from_slice(&2u16.to_be_bytes());
                cf.extend_from_slice(&8u16.to_be_bytes()); // #9 Methodref S.notifyAll
            }
            cf.extend_from_slice(&0x0021u16.to_be_bytes());
            cf.extend_from_slice(&2u16.to_be_bytes());
            cf.extend_from_slice(&0u16.to_be_bytes());
            cf.extend_from_slice(&0u16.to_be_bytes());
            cf.extend_from_slice(&0u16.to_be_bytes());
            cf.extend_from_slice(&1u16.to_be_bytes());
            let acc: u16 = if is_static { 0x0029 } else { 0x0021 };
            cf.extend_from_slice(&acc.to_be_bytes());
            cf.extend_from_slice(&3u16.to_be_bytes());
            cf.extend_from_slice(&4u16.to_be_bytes());
            cf.extend_from_slice(&1u16.to_be_bytes());
            cf.extend_from_slice(&5u16.to_be_bytes());
            let code: &[u8] = if is_static {
                &[0x1a, 0x04, 0x60, 0xac]
            } else {
                &[0x2a, 0xb6, 0x00, 0x09, 0x04, 0xac]
            };
            cf.extend_from_slice(&((12 + code.len()) as u32).to_be_bytes());
            cf.extend_from_slice(&2u16.to_be_bytes());
            cf.extend_from_slice(&1u16.to_be_bytes());
            cf.extend_from_slice(&(code.len() as u32).to_be_bytes());
            cf.extend_from_slice(code);
            cf.extend_from_slice(&0u16.to_be_bytes());
            cf.extend_from_slice(&0u16.to_be_bytes());
            cf.extend_from_slice(&0u16.to_be_bytes());

            let skel = parse_class_skeleton(&cf).unwrap();
            let loaded = [LoadedSkeleton {
                role: ClasspathRole::Program,
                skeleton: &skel,
            }];
            let shaken = ShakenSet {
                classes: vec![ShakenClass {
                    class_idx: 0,
                    keep_flags: KeepFlags::REACHABLE,
                    keep_fields: Vec::new(),
                    keep_methods: vec![(0, KeepFlags::REACHABLE)],
                }],
                ..Default::default()
            };
            lower_shaken_program(&loaded, &[&cf], &shaken)
                .unwrap()
                .classes[0]
                .methods[0]
                .clone()
        };

        let inst_m = build(false);
        assert!(inst_m.blocks[0].catch_handlers.is_empty());
        let enter_obj = inst_m.blocks[0]
            .insns
            .iter()
            .find_map(|s| match s.insn {
                IrInsn::MonitorEnter { object } => Some(object),
                _ => None,
            })
            .expect("instance synchronized must emit MonitorEnter in block 0");
        let sync_catch = inst_m
            .blocks
            .iter()
            .find(|b| matches!(b.terminator, Terminator::Throw(..)))
            .expect("throwing body must synthesize catch-all MonitorExit block");
        assert!(sync_catch.catch_handlers.is_empty());
        assert!(matches!(
            &sync_catch.insns[..],
            [
                Stmt {
                    insn: IrInsn::MoveException { .. },
                    ..
                },
                Stmt {
                    insn: IrInsn::MonitorExit { object },
                    ..
                }
            ] if *object == enter_obj
        ));
        let ret_blk = inst_m
            .blocks
            .iter()
            .find(|b| matches!(b.terminator, Terminator::Return(..)))
            .expect("expected return block");
        assert!(ret_blk.catch_handlers.is_empty());
        assert!(
            ret_blk
                .insns
                .iter()
                .any(|s| matches!(s.insn, IrInsn::MonitorExit { object } if object == enter_obj))
        );

        let stat_m = build(true);
        assert!(stat_m.blocks[0].catch_handlers.is_empty());
        let cls_dst = stat_m.blocks[0]
            .insns
            .iter()
            .find_map(|s| match &s.insn {
                IrInsn::ConstClass { dst, descriptor } if descriptor == "LS;" => Some(*dst),
                _ => None,
            })
            .expect("static synchronized must load ConstClass");
        assert!(
            stat_m.blocks[0]
                .insns
                .iter()
                .any(|s| matches!(s.insn, IrInsn::MonitorEnter { object } if object == cls_dst))
        );
        let stat_ret = stat_m
            .blocks
            .iter()
            .find(|b| matches!(b.terminator, Terminator::Return(..)))
            .unwrap();
        assert!(
            stat_ret
                .insns
                .iter()
                .any(|s| matches!(s.insn, IrInsn::MonitorExit { object } if object == cls_dst))
        );
    }

    #[test]
    fn idf_avoids_redundant_merge_copies_across_unmodified_diamonds() {
        // public static int f(int a, int b, int c, int d):
        //   int x = 5;           // local 4
        //   if (a != 0) x = 1;   // modified in true arm only -> phi at join1 only
        //   if (b != 0) c = c;   // second diamond where c (2) is self-stored only or skipped (let's branch nop)
        //   if (b == 0) goto after2 else goto arm2 -> join2 (only x is NOT modified in diamond2)
        //   return a + b + c + d + x;
        let mut cf = Vec::new();
        cf.extend_from_slice(&[0xCA, 0xFE, 0xBA, 0xBE, 0x00, 0x00, 0x00, 0x41]);
        let push_utf8 = |buf: &mut Vec<u8>, s: &[u8]| {
            buf.push(1);
            buf.extend_from_slice(&(s.len() as u16).to_be_bytes());
            buf.extend_from_slice(s);
        };
        cf.extend_from_slice(&6u16.to_be_bytes());
        push_utf8(&mut cf, b"D"); // #1
        cf.push(7);
        cf.extend_from_slice(&1u16.to_be_bytes()); // #2
        push_utf8(&mut cf, b"f"); // #3
        push_utf8(&mut cf, b"(IIII)I"); // #4
        push_utf8(&mut cf, b"Code"); // #5

        cf.extend_from_slice(&0x0021u16.to_be_bytes());
        cf.extend_from_slice(&2u16.to_be_bytes());
        cf.extend_from_slice(&0u16.to_be_bytes());
        cf.extend_from_slice(&0u16.to_be_bytes());
        cf.extend_from_slice(&0u16.to_be_bytes());
        cf.extend_from_slice(&1u16.to_be_bytes());
        cf.extend_from_slice(&0x0009u16.to_be_bytes());
        cf.extend_from_slice(&3u16.to_be_bytes());
        cf.extend_from_slice(&4u16.to_be_bytes());
        cf.extend_from_slice(&1u16.to_be_bytes());
        cf.extend_from_slice(&5u16.to_be_bytes());

        // Bytecode:
        //  0: iconst_5 (08)
        //  1: istore 4 (36 04)
        //  3: iload_0 (1a)
        //  4: ifeq -> 12 (+8)   (offset 8 = 12 - 4)
        //  7: iconst_1 (04)
        //  8: istore 4 (36 04)
        // 10: goto -> 13 (+3)
        // 13 (wait: make ifeq target 13 (+9), at 12? Let's place nop at 12!):
        // Let's recompute cleanly:
        //  0: iconst_5        (0x08)
        //  1: istore 4        (0x36, 0x04)
        //  3: iload_0         (0x1a)
        //  4: ifeq -> 13      (0x99, 0x00, 0x09)
        //  7: iconst_1        (0x04)
        //  8: istore 4        (0x36, 0x04)
        // 10: goto -> 14      (0xa7, 0x00, 0x04)
        // 13: nop             (0x00)
        // 14: iload_1         (0x1b)   <-- join1
        // 15: ifeq -> 22      (0x99, 0x00, 0x07)
        // 18: nop             (0x00)
        // 19: goto -> 23      (0xa7, 0x00, 0x04)
        // 22: nop             (0x00)
        // 23: iload_0         (0x1a)   <-- join2
        // 24: iload_1         (0x1b)
        // 25: iadd            (0x60)
        // 26: iload_2         (0x1c)
        // 27: iadd            (0x60)
        // 28: iload_3         (0x1d)
        // 29: iadd            (0x60)
        // 30: iload 4         (0x15, 0x04)
        // 32: iadd            (0x60)
        // 33: ireturn         (0xac)
        let code: &[u8] = &[
            0x08,
            0x36, 0x04,
            0x1a,
            0x99, 0x00, 0x09,
            0x04,
            0x36, 0x04,
            0xa7, 0x00, 0x04,
            0x00,
            0x1b,
            0x99, 0x00, 0x07,
            0x00,
            0xa7, 0x00, 0x04,
            0x00,
            0x1a, 0x1b, 0x60, 0x1c, 0x60, 0x1d, 0x60, 0x15, 0x04, 0x60, 0xac,
        ];
        cf.extend_from_slice(&((12 + code.len()) as u32).to_be_bytes());
        cf.extend_from_slice(&2u16.to_be_bytes()); // max_stack
        cf.extend_from_slice(&5u16.to_be_bytes()); // max_locals
        cf.extend_from_slice(&(code.len() as u32).to_be_bytes());
        cf.extend_from_slice(code);
        cf.extend_from_slice(&0u16.to_be_bytes());
        cf.extend_from_slice(&0u16.to_be_bytes());
        cf.extend_from_slice(&0u16.to_be_bytes());

        let skel = parse_class_skeleton(&cf).unwrap();
        let loaded = [LoadedSkeleton {
            role: ClasspathRole::Program,
            skeleton: &skel,
        }];
        let shaken = ShakenSet {
            classes: vec![ShakenClass {
                class_idx: 0,
                keep_flags: KeepFlags::REACHABLE,
                keep_fields: Vec::new(),
                keep_methods: vec![(0, KeepFlags::REACHABLE)],
            }],
            ..Default::default()
        };
        let prog = lower_shaken_program(&loaded, &[&cf], &shaken).unwrap();
        let m = &prog.classes[0].methods[0];
        let copy_count: usize = m
            .blocks
            .iter()
            .flat_map(|b| b.insns.iter())
            .filter(|s| matches!(s.insn, IrInsn::Copy { .. }))
            .count();
        // Without IDF, join1 copied 5 locals and join2 copied 5 locals = 10 Copies!
        // With Minimal-SSA IDF, ONLY slot 4 (`x`) merges at join1 (2 edge Copies) and 0 Copies at join2!
        assert_eq!(copy_count, 2, "expected only 2 merge Copies for modified local 4, got {copy_count}: {:#?}", m.blocks);
        // Critical-edge trampoline count is 0 since normal predecessors are non-critical edges.
        assert_eq!(m.blocks.len(), 7);
    }

    #[test]
    fn line_at_pc_handles_unsorted_and_duplicate_entries() {
        let table = vec![
            r8x_classfile::LineNumberEntry { start_pc: 10, line_number: 300 },
            r8x_classfile::LineNumberEntry { start_pc: 0, line_number: 100 },
            r8x_classfile::LineNumberEntry { start_pc: 5, line_number: 222 },
            r8x_classfile::LineNumberEntry { start_pc: 5, line_number: 225 },
        ];
        assert_eq!(line_at_pc(&table, 0), Some(100));
        assert_eq!(line_at_pc(&table, 4), Some(100));
        assert_eq!(line_at_pc(&table, 5), Some(225));
        assert_eq!(line_at_pc(&table, 9), Some(225));
        assert_eq!(line_at_pc(&table, 12), Some(300));
    }
}
