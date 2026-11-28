//! Dalvik instruction emitter, iterative branch relaxation, switch payloads, and try/catch ranges.

use crate::regalloc::{RegAllocResult, move_opcode_base};
use anyhow::{Result, bail};
use r8x_ir::ir::{BinOp, UnOp};
use r8x_ir::opt::{count_value_defs, count_value_uses, insn_def, visit_insn_uses};
use r8x_ir::{
    ArrayElemKind, BlockId, CmpCond, DexInvokeKind, IrInsn, IrMethod, IrType, PrimKind, RegKind,
    Terminator, ValueId,
};
use rustc_hash::FxHashMap;

/// Symbol table lookup callbacks provided by `writer.rs` while encoding one `code_item`.
pub trait DexIndexResolver {
    fn intern_string(&mut self, s: &str) -> u32;
    fn intern_type(&mut self, desc: &str) -> u16;
    fn intern_proto(&mut self, desc: &str) -> u16;
    fn intern_field(&mut self, owner_internal: &str, name: &str, desc: &str) -> u16;
    fn intern_method(&mut self, owner_internal: &str, name: &str, desc: &str) -> u16;
    fn intern_method_handle(&mut self, mh: &r8x_ir::MethodHandleRef) -> u16;
}

/// Encoded try/catch range emitted alongside `insns`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodedTry {
    pub start_addr: u32,
    pub insn_count: u16,
    pub handlers: Vec<(Option<u16>, u32)>, // (type_idx or None for catch-all, handler_pc)
}

/// Finalized Dalvik bytecode + debug + try/catch data for one method body.
#[derive(Clone, Debug)]
pub struct EncodedMethodCode {
    pub registers_size: u16,
    pub ins_size: u16,
    pub outs_size: u16,
    pub insns: Vec<u16>,
    pub tries: Vec<EncodedTry>,
    pub debug_entries: Vec<(u32, u32)>,
}

#[derive(Clone)]
enum BlockTerm {
    Fixed,
    FixedRet(u16),
    Goto {
        target: BlockId,
        width: GotoWidth,
    },
    IfZero {
        cond: CmpCond,
        reg: u16,
        target: BlockId,
        fallthrough: BlockId,
        long_branch: bool,
        fall_width: GotoWidth,
    },
    IfCmp {
        cond: CmpCond,
        lhs_reg: u16,
        rhs_reg: u16,
        target: BlockId,
        fallthrough: BlockId,
        long_branch: bool,
        fall_width: GotoWidth,
    },
    Switch {
        reg: u16,
        is_packed: bool,
        default_bb: BlockId,
        payload_idx: usize,
        fall_width: GotoWidth,
    },
}

#[derive(Clone, Copy)]
struct FusedBinLit {
    opcode: u16,
    is_lit8: bool,
    dst: ValueId,
    src: ValueId,
    imm: i16,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GotoWidth {
    Short1, // 1 unit (i8)
    Med2,   // 2 units (i16)
    Long3,  // 3 units (i32)
}

impl GotoWidth {
    fn units(self) -> usize {
        match self {
            Self::Short1 => 1,
            Self::Med2 => 2,
            Self::Long3 => 3,
        }
    }
}

#[inline]
fn goto_width_for_delta(delta: isize) -> GotoWidth {
    if delta != 0 && i8::try_from(delta).is_ok() {
        GotoWidth::Short1
    } else if i16::try_from(delta).is_ok() {
        GotoWidth::Med2
    } else {
        GotoWidth::Long3
    }
}

struct LoweredBlock {
    id: BlockId,
    body_units: Vec<u16>,
    term_prefix_units: Vec<u16>,
    term: BlockTerm,
    /// `(local_unit_offset, line)` within `body_units`.
    line_marks: Vec<(u32, u32)>,
    has_throwing_insn: bool,
    catch_handlers: Vec<(Option<u16>, BlockId)>,
    /// Instruction-aligned local offsets where a >65,535-unit protected block must split `try_item`s.
    try_split_offsets: Vec<u32>,
}

struct SwitchPayloadPlan {
    owner_bb: BlockId,
    is_packed: bool,
    cases: Vec<(i32, BlockId)>,
    default_bb: BlockId,
}

struct FillArrayDataPayloadPlan {
    elem_width: u16,
    count: u32,
    raw_bytes: Vec<u8>,
}

impl FillArrayDataPayloadPlan {
    fn unit_len(&self) -> usize {
        self.raw_bytes.len().div_ceil(2) + 4
    }
}

struct FillArrayDataPatch {
    bb_id: BlockId,
    insn_local_off: usize,
    payload_idx: usize,
}

enum ArrayLiteralOp {
    SkipOnly,
    /// Emit `filled-new-array {vC..vG}, type@BBBB` + `move-result-object arr` instead of `stmt`.
    FilledNewArray {
        elem_regs: [u16; 5],
        count: u16,
        dst_reg: u16,
        array_desc: String,
        line: Option<u32>,
    },
    /// Emit `NewArray` normally, immediately followed by `fill-array-data vAA, +off`.
    FillArrayData {
        arr_reg: u16,
        elem_width: u16,
        count: u32,
        raw_bytes: Vec<u8>,
    },
}

/// Compile one `IrMethod` into finalized Dalvik code units, try items, and line numbers.
pub fn encode_method_code(
    method: &IrMethod,
    alloc: &RegAllocResult,
    resolver: &mut impl DexIndexResolver,
) -> Result<EncodedMethodCode> {
    let n_blocks = method.blocks.len();
    let rpo_len = alloc.rpo_blocks.len();
    let mut rpo_next: Vec<Option<BlockId>> = vec![None; n_blocks];
    for i in 0..rpo_len.saturating_sub(1) {
        rpo_next[alloc.rpo_blocks[i].0 as usize] = Some(alloc.rpo_blocks[i + 1]);
    }

    let val_def_count = count_value_defs(method);
    let val_use_count = count_value_uses(method);

    let mut lowered_blocks: Vec<LoweredBlock> = Vec::with_capacity(rpo_len);
    let mut payloads: Vec<SwitchPayloadPlan> = Vec::new();
    let mut fill_array_payloads: Vec<FillArrayDataPayloadPlan> = Vec::new();
    let mut fill_array_patches: Vec<FillArrayDataPatch> = Vec::new();
    let mut last_recorded_line: Option<u32> = None;

    for &bb_id in &alloc.rpo_blocks {
        let blk = &method.blocks[bb_id.0 as usize];
        let mut units = Vec::new();
        let mut line_marks: Vec<(u32, u32)> = Vec::new();
        let mut has_throwing_insn = false;
        let mut try_split_offsets: Vec<u32> = Vec::new();
        let mut last_try_split: usize = 0;
        let has_catches = !blk.catch_handlers.is_empty();

        let (skip_const, fused_bin, carry_line) =
            plan_block_const_binop_fusion(&blk.insns, &val_def_count, &val_use_count, alloc);
        let (skip_invoke_const, direct_arg_consts) = plan_block_invoke_const_direct(
            blk,
            method,
            alloc,
            &val_def_count,
            &val_use_count,
            &skip_const,
        );
        let array_ops = plan_block_array_literals(
            blk,
            method,
            alloc,
            &val_def_count,
            &val_use_count,
            &skip_const,
            &skip_invoke_const,
        );

        for (stmt_idx, stmt) in blk.insns.iter().enumerate() {
            if skip_const[stmt_idx] || skip_invoke_const[stmt_idx] {
                continue;
            }
            if matches!(array_ops.get(&stmt_idx), Some(ArrayLiteralOp::SkipOnly)) {
                continue;
            }
            let override_line = match array_ops.get(&stmt_idx) {
                Some(ArrayLiteralOp::FilledNewArray { line, .. }) => *line,
                _ => None,
            };
            let eff_line = override_line.or(stmt.line).or(carry_line[stmt_idx]);
            if let Some(ln) = eff_line
                && last_recorded_line != Some(ln)
            {
                let off = units.len() as u32;
                if let Some(last) = line_marks.last_mut()
                    && last.0 == off
                {
                    last.1 = ln;
                } else {
                    line_marks.push((off, ln));
                }
                last_recorded_line = Some(ln);
            }
            let stmt_start = units.len();
            if insn_throws(&stmt.insn) {
                has_throwing_insn = true;
            }
            if let Some(op) = array_ops.get(&stmt_idx) {
                match op {
                    ArrayLiteralOp::SkipOnly => unreachable!(),
                    ArrayLiteralOp::FilledNewArray {
                        elem_regs,
                        count,
                        dst_reg,
                        array_desc,
                        ..
                    } => {
                        has_throwing_insn = true;
                        let t_idx = resolver.intern_type(array_desc);
                        let c = elem_regs[0];
                        let d = elem_regs[1];
                        let e = elem_regs[2];
                        let f = elem_regs[3];
                        let g = elem_regs[4];
                        units.push(0x0024 | (g << 8) | (*count << 12));
                        units.push(t_idx);
                        units.push(c | (d << 4) | (e << 8) | (f << 12));
                        let d8 = dst_u8(*dst_reg, 0);
                        units.push(0x000c | (d8 << 8));
                        finish_u8_dst(*dst_reg, d8, RegKind::Ref, &mut units);
                        if has_catches
                            && units.len() - last_try_split > usize::from(u16::MAX)
                            && stmt_start > last_try_split
                        {
                            try_split_offsets.push(stmt_start as u32);
                            last_try_split = stmt_start;
                        }
                        continue;
                    }
                    ArrayLiteralOp::FillArrayData {
                        arr_reg,
                        elem_width,
                        count,
                        raw_bytes,
                    } => {
                        emit_insn(
                            &stmt.insn,
                            stmt_idx,
                            &direct_arg_consts,
                            method,
                            alloc,
                            resolver,
                            &mut units,
                        )?;
                        let r8 = ensure_u8_src(*arr_reg, RegKind::Ref, 0, &mut units);
                        let insn_local_off = units.len();
                        units.push(0x0026 | (r8 << 8));
                        units.push(0);
                        units.push(0);
                        let payload_idx = fill_array_payloads.len();
                        fill_array_payloads.push(FillArrayDataPayloadPlan {
                            elem_width: *elem_width,
                            count: *count,
                            raw_bytes: raw_bytes.clone(),
                        });
                        fill_array_patches.push(FillArrayDataPatch {
                            bb_id,
                            insn_local_off,
                            payload_idx,
                        });
                        if has_catches
                            && units.len() - last_try_split > usize::from(u16::MAX)
                            && stmt_start > last_try_split
                        {
                            try_split_offsets.push(stmt_start as u32);
                            last_try_split = stmt_start;
                        }
                        continue;
                    }
                }
            }
            if let Some(fused) = fused_bin[stmt_idx] {
                emit_fused_bin_lit(fused, alloc, &mut units);
            } else {
                emit_insn(
                    &stmt.insn,
                    stmt_idx,
                    &direct_arg_consts,
                    method,
                    alloc,
                    resolver,
                    &mut units,
                )?;
            }
            if has_catches
                && units.len() - last_try_split > usize::from(u16::MAX)
                && stmt_start > last_try_split
            {
                try_split_offsets.push(stmt_start as u32);
                last_try_split = stmt_start;
            }
        }

        if let Some(ln) = term_line(&blk.terminator)
            && last_recorded_line != Some(ln)
        {
            let off = units.len() as u32;
            if let Some(last) = line_marks.last_mut()
                && last.0 == off
            {
                last.1 = ln;
            } else {
                line_marks.push((off, ln));
            }
            last_recorded_line = Some(ln);
        }
        if matches!(blk.terminator, Terminator::Throw(_, _)) {
            has_throwing_insn = true;
        }

        let pre_term_len = units.len();
        let mut term_prefix = Vec::new();
        let next_in_rpo = rpo_next[bb_id.0 as usize];
        let term = match &blk.terminator {
            Terminator::Return(val_opt, _) => {
                match val_opt {
                    None => units.push(0x000e), // return-void
                    Some(v) => {
                        let reg = alloc.val_to_reg[v.0 as usize];
                        let kind = method.value_types[v.0 as usize].reg_kind();
                        let op = match kind {
                            RegKind::Prim32 => 0x0f,
                            RegKind::Wide64 => 0x10,
                            RegKind::Ref => 0x11,
                        };
                        emit_return_reg(op, reg, kind, &mut units);
                    }
                }
                BlockTerm::Fixed
            }
            Terminator::Throw(v, _) => {
                let reg = alloc.val_to_reg[v.0 as usize];
                let r8 = ensure_u8_src(reg, RegKind::Ref, 0, &mut units);
                units.push(0x0027 | (r8 << 8));
                BlockTerm::Fixed
            }
            Terminator::Goto(target) => BlockTerm::Goto {
                target: *target,
                width: GotoWidth::Short1,
            },
            Terminator::IfZero {
                cond,
                value,
                true_bb,
                false_bb,
                ..
            } => {
                let raw_reg = alloc.val_to_reg[value.0 as usize];
                let kind = method.value_types[value.0 as usize].reg_kind();
                let r8 = ensure_u8_src(raw_reg, kind, 0, &mut term_prefix);
                let (eff_cond, target, fallthrough) =
                    if next_in_rpo == Some(*true_bb) && next_in_rpo != Some(*false_bb) {
                        (cond.invert(), *false_bb, *true_bb)
                    } else {
                        (*cond, *true_bb, *false_bb)
                    };
                BlockTerm::IfZero {
                    cond: eff_cond,
                    reg: r8,
                    target,
                    fallthrough,
                    long_branch: false,
                    fall_width: GotoWidth::Short1,
                }
            }
            Terminator::IfCmp {
                cond,
                lhs,
                rhs,
                true_bb,
                false_bb,
                ..
            } => {
                let lhs_raw = alloc.val_to_reg[lhs.0 as usize];
                let rhs_raw = alloc.val_to_reg[rhs.0 as usize];
                let l_kind = method.value_types[lhs.0 as usize].reg_kind();
                let r_kind = method.value_types[rhs.0 as usize].reg_kind();
                let l4 = ensure_u4_src(lhs_raw, l_kind, 0, &mut term_prefix);
                let r4 = ensure_u4_src(rhs_raw, r_kind, 1, &mut term_prefix);
                let (eff_cond, target, fallthrough) =
                    if next_in_rpo == Some(*true_bb) && next_in_rpo != Some(*false_bb) {
                        (cond.invert(), *false_bb, *true_bb)
                    } else {
                        (*cond, *true_bb, *false_bb)
                    };
                BlockTerm::IfCmp {
                    cond: eff_cond,
                    lhs_reg: l4,
                    rhs_reg: r4,
                    target,
                    fallthrough,
                    long_branch: false,
                    fall_width: GotoWidth::Short1,
                }
            }
            Terminator::Switch {
                value,
                cases,
                default_bb,
                ..
            } => {
                let raw_reg = alloc.val_to_reg[value.0 as usize];
                let r8 = ensure_u8_src(raw_reg, RegKind::Prim32, 0, &mut term_prefix);
                let mut sorted_cases = cases.clone();
                sorted_cases.sort_by_key(|(k, _)| *k);
                sorted_cases.dedup_by_key(|(k, _)| *k);
                let is_packed = should_use_packed_switch(&sorted_cases);
                let p_idx = payloads.len();
                payloads.push(SwitchPayloadPlan {
                    owner_bb: bb_id,
                    is_packed,
                    cases: sorted_cases.clone(),
                    default_bb: *default_bb,
                });
                BlockTerm::Switch {
                    reg: r8,
                    is_packed,
                    default_bb: *default_bb,
                    payload_idx: p_idx,
                    fall_width: GotoWidth::Short1,
                }
            }
        };

        let catch_handlers = blk
            .catch_handlers
            .iter()
            .map(|ch| {
                let tidx = ch
                    .catch_type
                    .as_deref()
                    .map(|internal| {
                        resolver.intern_type(&r8x_ir::ir::class_internal_to_descriptor(internal))
                    });
                (tidx, ch.target_bb)
            })
            .collect();

        if has_catches
            && (units.len() + term_prefix.len()) - last_try_split > usize::from(u16::MAX)
            && pre_term_len > last_try_split
        {
            try_split_offsets.push(pre_term_len as u32);
        }

        lowered_blocks.push(LoweredBlock {
            id: bb_id,
            body_units: units,
            term_prefix_units: term_prefix,
            term,
            line_marks,
            has_throwing_insn,
            catch_handlers,
            try_split_offsets,
        });
    }

    collapse_trivial_gotos_and_fold_returns(
        &mut lowered_blocks,
        &mut payloads,
        &mut rpo_next,
        n_blocks,
    );

    // Emit optional parameter-promotion entry moves before block 0.
    let mut prologue_units: Vec<u16> = Vec::new();
    for &(dst, src, kind) in &alloc.param_entry_moves {
        emit_move(dst, src, kind, &mut prologue_units);
    }

    // Iterative branch relaxation.
    let mut bb_offset = vec![0usize; n_blocks];
    let mut bb_end_offset = vec![0usize; n_blocks];
    loop {
        let mut cursor = prologue_units.len();
        for (idx, lb) in lowered_blocks.iter().enumerate() {
            bb_offset[lb.id.0 as usize] = cursor;
            cursor += lb.body_units.len() + lb.term_prefix_units.len();
            let fallthrough_next = lowered_blocks.get(idx + 1).map(|n| n.id);
            cursor += term_units_len(&lb.term, fallthrough_next);
            bb_end_offset[lb.id.0 as usize] = cursor;
        }

        let mut changed = false;
        let n_lb = lowered_blocks.len();
        for idx in 0..n_lb {
            let fallthrough_next = rpo_next[lowered_blocks[idx].id.0 as usize];
            let lb = &mut lowered_blocks[idx];
            let term_pc =
                bb_offset[lb.id.0 as usize] + lb.body_units.len() + lb.term_prefix_units.len();
            match &mut lb.term {
                BlockTerm::Fixed | BlockTerm::FixedRet(_) => {}
                BlockTerm::Goto { target, width } => {
                    if fallthrough_next != Some(*target) {
                        let delta = (bb_offset[target.0 as usize] as isize) - (term_pc as isize);
                        let needed = goto_width_for_delta(delta);
                        if needed.units() > width.units() {
                            *width = needed;
                            changed = true;
                        }
                    }
                }
                BlockTerm::IfZero {
                    target,
                    fallthrough,
                    long_branch,
                    fall_width,
                    ..
                }
                | BlockTerm::IfCmp {
                    target,
                    fallthrough,
                    long_branch,
                    fall_width,
                    ..
                } => {
                    let _ = idx;
                    if !*long_branch {
                        let delta = (bb_offset[target.0 as usize] as isize) - (term_pc as isize);
                        if i16::try_from(delta).is_err() {
                            *long_branch = true;
                            changed = true;
                        }
                    }
                    if fallthrough_next != Some(*fallthrough) {
                        let f_pc = term_pc + if *long_branch { 5 } else { 2 };
                        let f_delta =
                            (bb_offset[fallthrough.0 as usize] as isize) - (f_pc as isize);
                        let needed_fall = goto_width_for_delta(f_delta);
                        if needed_fall.units() > fall_width.units() {
                            *fall_width = needed_fall;
                            changed = true;
                        }
                    }
                }
                BlockTerm::Switch {
                    default_bb,
                    fall_width,
                    ..
                } => {
                    if fallthrough_next != Some(*default_bb) {
                        let f_pc = term_pc + 3;
                        let f_delta =
                            (bb_offset[default_bb.0 as usize] as isize) - (f_pc as isize);
                        let needed_fall = goto_width_for_delta(f_delta);
                        if needed_fall.units() > fall_width.units() {
                            *fall_width = needed_fall;
                            changed = true;
                        }
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    // Materialize final code units + switch payloads + fill-array-data payloads.
    let total_code_units_before_payloads = lowered_blocks
        .last()
        .map_or(prologue_units.len(), |lb| bb_end_offset[lb.id.0 as usize]);
    let mut final_insns = Vec::with_capacity(total_code_units_before_payloads + 32);
    final_insns.extend_from_slice(&prologue_units);

    // Reserve switch and fill-array-data payload positions (each 4-byte aligned, even code-unit offset).
    let mut payload_offsets = vec![0usize; payloads.len()];
    let mut fill_payload_offsets = vec![0usize; fill_array_payloads.len()];
    let mut payload_cursor = total_code_units_before_payloads;
    for (idx, p) in payloads.iter().enumerate() {
        if payload_cursor % 2 == 1 {
            payload_cursor += 1;
        }
        payload_offsets[idx] = payload_cursor;
        payload_cursor += switch_payload_unit_len(p.is_packed, &p.cases);
    }
    for (idx, fp) in fill_array_payloads.iter().enumerate() {
        if payload_cursor % 2 == 1 {
            payload_cursor += 1;
        }
        fill_payload_offsets[idx] = payload_cursor;
        payload_cursor += fp.unit_len();
    }

    for (idx, lb) in lowered_blocks.iter().enumerate() {
        final_insns.extend_from_slice(&lb.body_units);
        final_insns.extend_from_slice(&lb.term_prefix_units);
        let term_pc = final_insns.len();
        let next_rpo = lowered_blocks.get(idx + 1).map(|n| n.id);

        match &lb.term {
            BlockTerm::Fixed => {}
            BlockTerm::FixedRet(ret_u) => final_insns.push(*ret_u),
            BlockTerm::Goto { target, width } => {
                if next_rpo != Some(*target) {
                    let delta = (bb_offset[target.0 as usize] as isize) - (term_pc as isize);
                    emit_goto(delta, *width, &mut final_insns);
                }
            }
            BlockTerm::IfZero {
                cond,
                reg,
                target,
                fallthrough,
                long_branch,
                fall_width,
            } => {
                emit_if_zero(
                    *cond,
                    *reg,
                    term_pc,
                    bb_offset[target.0 as usize],
                    bb_offset[fallthrough.0 as usize],
                    next_rpo == Some(*fallthrough),
                    *long_branch,
                    *fall_width,
                    &mut final_insns,
                );
            }
            BlockTerm::IfCmp {
                cond,
                lhs_reg,
                rhs_reg,
                target,
                fallthrough,
                long_branch,
                fall_width,
            } => {
                emit_if_cmp(
                    *cond,
                    *lhs_reg,
                    *rhs_reg,
                    term_pc,
                    bb_offset[target.0 as usize],
                    bb_offset[fallthrough.0 as usize],
                    next_rpo == Some(*fallthrough),
                    *long_branch,
                    *fall_width,
                    &mut final_insns,
                );
            }
            BlockTerm::Switch {
                reg,
                is_packed,
                default_bb,
                payload_idx,
                fall_width,
            } => {
                let op = if *is_packed { 0x002b } else { 0x002c };
                let p_off = (payload_offsets[*payload_idx] as i32) - (term_pc as i32);
                final_insns.push(op | (*reg << 8));
                final_insns.push((p_off as u32 & 0xffff) as u16);
                final_insns.push(((p_off as u32 >> 16) & 0xffff) as u16);

                let after_switch_pc = final_insns.len();
                if next_rpo != Some(*default_bb) {
                    let delta =
                        (bb_offset[default_bb.0 as usize] as isize) - (after_switch_pc as isize);
                    emit_goto(delta, *fall_width, &mut final_insns);
                }
            }
        }
    }

    if !payloads.is_empty() && final_insns.len() % 2 == 1 {
        final_insns.push(0x0000); // nop alignment for 4-byte switch payloads
    }

    for p in &payloads {
        let switch_pc = bb_offset[p.owner_bb.0 as usize]
            + lowered_blocks
                .iter()
                .find(|lb| lb.id == p.owner_bb)
                .map_or(0, |lb| lb.body_units.len() + lb.term_prefix_units.len());
        if p.is_packed {
            let first_key = p.cases[0].0;
            let last_key = p.cases.last().unwrap().0;
            let size = usize::try_from((last_key as i64) - (first_key as i64) + 1)?;
            final_insns.push(0x0100);
            final_insns.push(size as u16);
            final_insns.push((first_key as u32 & 0xffff) as u16);
            final_insns.push(((first_key as u32 >> 16) & 0xffff) as u16);

            let case_map: FxHashMap<i32, BlockId> = p.cases.iter().copied().collect();
            for offset in 0..size {
                let key = first_key + offset as i32;
                let target_bb = case_map.get(&key).copied().unwrap_or(p.default_bb);
                let rel = (bb_offset[target_bb.0 as usize] as i32) - (switch_pc as i32);
                final_insns.push((rel as u32 & 0xffff) as u16);
                final_insns.push(((rel as u32 >> 16) & 0xffff) as u16);
            }
        } else {
            final_insns.push(0x0200);
            final_insns.push(p.cases.len() as u16);
            for &(key, _) in &p.cases {
                final_insns.push((key as u32 & 0xffff) as u16);
                final_insns.push(((key as u32 >> 16) & 0xffff) as u16);
            }
            for &(_, target_bb) in &p.cases {
                let rel = (bb_offset[target_bb.0 as usize] as i32) - (switch_pc as i32);
                final_insns.push((rel as u32 & 0xffff) as u16);
                final_insns.push(((rel as u32 >> 16) & 0xffff) as u16);
            }
        }
    }

    for (idx, fp) in fill_array_payloads.iter().enumerate() {
        if final_insns.len() % 2 == 1 {
            final_insns.push(0x0000);
        }
        debug_assert_eq!(final_insns.len(), fill_payload_offsets[idx]);
        final_insns.push(0x0300);
        final_insns.push(fp.elem_width);
        final_insns.push((fp.count & 0xffff) as u16);
        final_insns.push(((fp.count >> 16) & 0xffff) as u16);
        for chunk in fp.raw_bytes.chunks(2) {
            let lo = u16::from(chunk[0]);
            let hi = u16::from(*chunk.get(1).unwrap_or(&0));
            final_insns.push(lo | (hi << 8));
        }
    }
    for patch in &fill_array_patches {
        let insn_pc = bb_offset[patch.bb_id.0 as usize] + patch.insn_local_off;
        let rel = (fill_payload_offsets[patch.payload_idx] as i32) - (insn_pc as i32);
        final_insns[insn_pc + 1] = (rel as u32 & 0xffff) as u16;
        final_insns[insn_pc + 2] = ((rel as u32 >> 16) & 0xffff) as u16;
    }

    // Collect line numbers & merge adjacent identical try items.
    let mut debug_entries = Vec::new();
    let mut tries: Vec<EncodedTry> = Vec::new();
    for lb in &lowered_blocks {
        let base = bb_offset[lb.id.0 as usize] as u32;
        for &(local_off, line) in &lb.line_marks {
            debug_entries.push((base + local_off, line));
        }

        if lb.has_throwing_insn && !lb.catch_handlers.is_empty() {
            let total_len = (lb.body_units.len() + lb.term_prefix_units.len()) as u32;
            if total_len > 0 {
                let handlers: Vec<(Option<u16>, u32)> = lb
                    .catch_handlers
                    .iter()
                    .map(|&(tidx, h_bb)| (tidx, bb_offset[h_bb.0 as usize] as u32))
                    .collect();
                let mut seg_start = 0u32;
                let mut push_seg = |s_start: u32, s_end: u32| {
                    let mut cur = s_start;
                    while cur < s_end {
                        let chunk = (s_end - cur).min(u32::from(u16::MAX)) as u16;
                        let start_addr = base + cur;
                        if let Some(prev) = tries.last_mut()
                            && prev.start_addr + u32::from(prev.insn_count) == start_addr
                            && prev.handlers == handlers
                            && let Some(merged) = prev.insn_count.checked_add(chunk)
                        {
                            prev.insn_count = merged;
                        } else {
                            tries.push(EncodedTry {
                                start_addr,
                                insn_count: chunk,
                                handlers: handlers.clone(),
                            });
                        }
                        cur += u32::from(chunk);
                    }
                };
                for &split in &lb.try_split_offsets {
                    if split > seg_start && split < total_len {
                        push_seg(seg_start, split);
                        seg_start = split;
                    }
                }
                push_seg(seg_start, total_len);
            }
        }
    }

    Ok(EncodedMethodCode {
        registers_size: alloc.registers_size,
        ins_size: alloc.ins_size,
        outs_size: alloc.outs_size,
        insns: final_insns,
        tries,
        debug_entries,
    })
}

fn term_units_len(term: &BlockTerm, fallthrough_next: Option<BlockId>) -> usize {
    match term {
        BlockTerm::Fixed => 0,
        BlockTerm::FixedRet(_) => 1,
        BlockTerm::Goto { target, width } => {
            if fallthrough_next == Some(*target) {
                0
            } else {
                width.units()
            }
        }
        BlockTerm::IfZero {
            fallthrough,
            long_branch,
            fall_width,
            ..
        }
        | BlockTerm::IfCmp {
            fallthrough,
            long_branch,
            fall_width,
            ..
        } => {
            let fall_units = if fallthrough_next == Some(*fallthrough) {
                0
            } else {
                fall_width.units()
            };
            if *long_branch {
                2 + 3 + fall_units
            } else {
                2 + fall_units
            }
        }
        BlockTerm::Switch {
            default_bb,
            fall_width,
            ..
        } => {
            let fall_units = if fallthrough_next == Some(*default_bb) {
                0
            } else {
                fall_width.units()
            };
            3 + fall_units
        }
    }
}

fn collapse_trivial_gotos_and_fold_returns(
    lowered_blocks: &mut Vec<LoweredBlock>,
    payloads: &mut [SwitchPayloadPlan],
    rpo_next: &mut Vec<Option<BlockId>>,
    n_blocks: usize,
) {
    if lowered_blocks.is_empty() {
        return;
    }

    // Step 1: Resolve chains of empty non-entry Goto blocks (including multi-block trivial cycles).
    let mut trivial_next: Vec<Option<BlockId>> = vec![None; n_blocks];
    for (idx, lb) in lowered_blocks.iter().enumerate() {
        if idx > 0
            && lb.body_units.is_empty()
            && lb.term_prefix_units.is_empty()
            && let BlockTerm::Goto { target, .. } = lb.term
            && target != lb.id
        {
            trivial_next[lb.id.0 as usize] = Some(target);
        }
    }

    if trivial_next.iter().any(Option::is_some) {
        let resolve_target = |start: BlockId| -> BlockId {
            let mut cur = start;
            for _ in 0..n_blocks {
                if let Some(next) = trivial_next.get(cur.0 as usize).copied().flatten() {
                    cur = next;
                } else {
                    return cur;
                }
            }
            let mut min_id = cur;
            let mut walk = trivial_next
                .get(cur.0 as usize)
                .copied()
                .flatten()
                .unwrap_or(cur);
            while walk != cur {
                if walk.0 < min_id.0 {
                    min_id = walk;
                }
                walk = trivial_next
                    .get(walk.0 as usize)
                    .copied()
                    .flatten()
                    .unwrap_or(walk);
            }
            min_id
        };

        for lb in lowered_blocks.iter_mut() {
            match &mut lb.term {
                BlockTerm::Fixed | BlockTerm::FixedRet(_) => {}
                BlockTerm::Goto { target, .. } => {
                    *target = resolve_target(*target);
                }
                BlockTerm::IfZero {
                    target,
                    fallthrough,
                    ..
                }
                | BlockTerm::IfCmp {
                    target,
                    fallthrough,
                    ..
                } => {
                    *target = resolve_target(*target);
                    *fallthrough = resolve_target(*fallthrough);
                    if *target == *fallthrough {
                        lb.term_prefix_units.clear();
                        lb.term = BlockTerm::Goto {
                            target: *target,
                            width: GotoWidth::Short1,
                        };
                    }
                }
                BlockTerm::Switch { default_bb, .. } => {
                    *default_bb = resolve_target(*default_bb);
                }
            }
            for (_, h_bb) in &mut lb.catch_handlers {
                *h_bb = resolve_target(*h_bb);
            }
        }
        for p in payloads.iter_mut() {
            p.default_bb = resolve_target(p.default_bb);
            for (_, tgt) in &mut p.cases {
                *tgt = resolve_target(*tgt);
            }
        }

        let mut idx = 0usize;
        lowered_blocks.retain(|lb| {
            let keep = idx == 0 || resolve_target(lb.id) == lb.id;
            idx += 1;
            keep
        });
    }

    // Step 2: Fold non-fallthrough `Goto -> 1-unit return*` directly and drop unreferenced return blocks.
    let mut ret_block_unit: Vec<Option<(u16, Option<u32>)>> = vec![None; n_blocks];
    for lb in lowered_blocks.iter() {
        if matches!(lb.term, BlockTerm::Fixed)
            && lb.term_prefix_units.is_empty()
            && lb.body_units.len() == 1
            && (0x0e..=0x11).contains(&(lb.body_units[0] & 0xff))
            && !lb.has_throwing_insn
        {
            ret_block_unit[lb.id.0 as usize] =
                Some((lb.body_units[0], lb.line_marks.first().map(|&(_, ln)| ln)));
        }
    }

    let n_lb = lowered_blocks.len();
    let mut any_ret_folded = false;
    for idx in 0..n_lb {
        let next_id = lowered_blocks.get(idx + 1).map(|n| n.id);
        let BlockTerm::Goto { target, .. } = lowered_blocks[idx].term else {
            continue;
        };
        if next_id == Some(target) {
            continue;
        }
        if let Some((ret_u, ret_line)) = ret_block_unit[target.0 as usize] {
            let base_off = (lowered_blocks[idx].body_units.len()
                + lowered_blocks[idx].term_prefix_units.len()) as u32;
            if let Some(ln) = ret_line
                && lowered_blocks[idx].line_marks.last().map(|x| x.1) != Some(ln)
            {
                lowered_blocks[idx].line_marks.push((base_off, ln));
            }
            lowered_blocks[idx].term = BlockTerm::FixedRet(ret_u);
            any_ret_folded = true;
        }
    }

    if any_ret_folded {
        let mut referenced = vec![false; n_blocks];
        for lb in lowered_blocks.iter() {
            match lb.term {
                BlockTerm::Fixed | BlockTerm::FixedRet(_) => {}
                BlockTerm::Goto { target, .. } => {
                    referenced[target.0 as usize] = true;
                }
                BlockTerm::IfZero {
                    target,
                    fallthrough,
                    ..
                }
                | BlockTerm::IfCmp {
                    target,
                    fallthrough,
                    ..
                } => {
                    referenced[target.0 as usize] = true;
                    referenced[fallthrough.0 as usize] = true;
                }
                BlockTerm::Switch { default_bb, .. } => {
                    referenced[default_bb.0 as usize] = true;
                }
            }
            for &(_, h_bb) in &lb.catch_handlers {
                referenced[h_bb.0 as usize] = true;
            }
        }
        for p in payloads.iter() {
            referenced[p.default_bb.0 as usize] = true;
            for &(_, tgt) in &p.cases {
                referenced[tgt.0 as usize] = true;
            }
        }

        let mut idx = 0usize;
        lowered_blocks.retain(|lb| {
            let keep = idx == 0
                || ret_block_unit[lb.id.0 as usize].is_none()
                || referenced[lb.id.0 as usize];
            idx += 1;
            keep
        });
    }

    // Rebuild `rpo_next` for the compacted layout and flip any If* whose `target` became fallthrough.
    rpo_next.fill(None);
    for i in 0..lowered_blocks.len().saturating_sub(1) {
        rpo_next[lowered_blocks[i].id.0 as usize] = Some(lowered_blocks[i + 1].id);
    }
    for lb in lowered_blocks.iter_mut() {
        let next = rpo_next[lb.id.0 as usize];
        match &mut lb.term {
            BlockTerm::IfZero {
                cond,
                target,
                fallthrough,
                ..
            }
            | BlockTerm::IfCmp {
                cond,
                target,
                fallthrough,
                ..
            } => {
                if next == Some(*target) && next != Some(*fallthrough) {
                    *cond = cond.invert();
                    std::mem::swap(target, fallthrough);
                }
            }
            _ => {}
        }
    }
}

fn should_use_packed_switch(sorted_cases: &[(i32, BlockId)]) -> bool {
    if sorted_cases.is_empty() {
        return false;
    }
    let first = sorted_cases[0].0 as i64;
    let last = sorted_cases.last().unwrap().0 as i64;
    let span = last - first + 1;
    span > 0 && span <= 4096 && span <= (sorted_cases.len() as i64) * 2 + 2
}

fn switch_payload_unit_len(is_packed: bool, cases: &[(i32, BlockId)]) -> usize {
    if is_packed {
        let first = cases[0].0 as i64;
        let last = cases.last().unwrap().0 as i64;
        let size = (last - first + 1) as usize;
        4 + size * 2
    } else {
        2 + cases.len() * 4
    }
}

fn emit_goto(delta: isize, width: GotoWidth, out: &mut Vec<u16>) {
    match width {
        GotoWidth::Short1 => {
            let b = (delta as i8) as u8;
            out.push(0x0028 | ((b as u16) << 8));
        }
        GotoWidth::Med2 => {
            out.push(0x0029);
            out.push((delta as i16) as u16);
        }
        GotoWidth::Long3 => {
            let d = delta as i32;
            out.push(0x002a);
            out.push((d as u32 & 0xffff) as u16);
            out.push(((d as u32 >> 16) & 0xffff) as u16);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_if_zero(
    cond: CmpCond,
    reg: u16,
    term_pc: usize,
    true_off: usize,
    false_off: usize,
    fallthrough_is_false: bool,
    long_branch: bool,
    fall_width: GotoWidth,
    out: &mut Vec<u16>,
) {
    let op_for = |c: CmpCond| -> u16 {
        match c {
            CmpCond::Eq => 0x38,
            CmpCond::Ne => 0x39,
            CmpCond::Lt => 0x3a,
            CmpCond::Ge => 0x3b,
            CmpCond::Gt => 0x3c,
            CmpCond::Le => 0x3d,
        }
    };
    if !long_branch {
        let delta = (true_off as isize) - (term_pc as isize);
        out.push(op_for(cond) | (reg << 8));
        out.push((delta as i16) as u16);
        if !fallthrough_is_false {
            let f_pc = out.len();
            let f_delta = (false_off as isize) - (f_pc as isize);
            emit_goto(f_delta, fall_width, out);
        }
    } else {
        // if-!cond +5 (skip 2 units of if + 3 units of goto/32)
        out.push(op_for(cond.invert()) | (reg << 8));
        out.push(5);
        let g_pc = out.len();
        let g_delta = (true_off as isize) - (g_pc as isize);
        emit_goto(g_delta, GotoWidth::Long3, out);
        if !fallthrough_is_false {
            let f_pc = out.len();
            let f_delta = (false_off as isize) - (f_pc as isize);
            emit_goto(f_delta, fall_width, out);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_if_cmp(
    cond: CmpCond,
    lhs_reg: u16,
    rhs_reg: u16,
    term_pc: usize,
    true_off: usize,
    false_off: usize,
    fallthrough_is_false: bool,
    long_branch: bool,
    fall_width: GotoWidth,
    out: &mut Vec<u16>,
) {
    let op_for = |c: CmpCond| -> u16 {
        match c {
            CmpCond::Eq => 0x32,
            CmpCond::Ne => 0x33,
            CmpCond::Lt => 0x34,
            CmpCond::Ge => 0x35,
            CmpCond::Gt => 0x36,
            CmpCond::Le => 0x37,
        }
    };
    if !long_branch {
        let delta = (true_off as isize) - (term_pc as isize);
        out.push(op_for(cond) | (lhs_reg << 8) | (rhs_reg << 12));
        out.push((delta as i16) as u16);
        if !fallthrough_is_false {
            let f_pc = out.len();
            let f_delta = (false_off as isize) - (f_pc as isize);
            emit_goto(f_delta, fall_width, out);
        }
    } else {
        out.push(op_for(cond.invert()) | (lhs_reg << 8) | (rhs_reg << 12));
        out.push(5);
        let g_pc = out.len();
        let g_delta = (true_off as isize) - (g_pc as isize);
        emit_goto(g_delta, GotoWidth::Long3, out);
        if !fallthrough_is_false {
            let f_pc = out.len();
            let f_delta = (false_off as isize) - (f_pc as isize);
            emit_goto(f_delta, fall_width, out);
        }
    }
}

fn emit_insn(
    insn: &IrInsn,
    stmt_idx: usize,
    direct_arg_consts: &FxHashMap<(usize, usize), IrInsn>,
    method: &IrMethod,
    alloc: &RegAllocResult,
    resolver: &mut impl DexIndexResolver,
    out: &mut Vec<u16>,
) -> Result<()> {
    let r = |v: r8x_ir::ValueId| alloc.val_to_reg[v.0 as usize];
    match insn {
        IrInsn::Param { .. } => {}
        IrInsn::MoveException { dst, .. } => {
            let d = r(*dst);
            let target = dst_u8(d, 0);
            out.push(0x000d | (target << 8));
            finish_u8_dst(d, target, RegKind::Ref, out);
        }
        IrInsn::Copy { dst, src, kind } => {
            emit_move(r(*dst), r(*src), *kind, out);
        }
        IrInsn::ConstInt { dst, value } => {
            let d = r(*dst);
            let target = dst_u8(d, 0);
            emit_const32(target, *value as u32, out);
            finish_u8_dst(d, target, RegKind::Prim32, out);
        }
        IrInsn::ConstFloat { dst, bits } => {
            let d = r(*dst);
            let target = dst_u8(d, 0);
            emit_const32(target, *bits, out);
            finish_u8_dst(d, target, RegKind::Prim32, out);
        }
        IrInsn::ConstLong { dst, value } => {
            let d = r(*dst);
            let target = dst_u8(d, 0);
            emit_const64(target, *value as u64, out);
            finish_u8_dst(d, target, RegKind::Wide64, out);
        }
        IrInsn::ConstDouble { dst, bits } => {
            let d = r(*dst);
            let target = dst_u8(d, 0);
            emit_const64(target, *bits, out);
            finish_u8_dst(d, target, RegKind::Wide64, out);
        }
        IrInsn::ConstNull { dst } => {
            let d = r(*dst);
            let target = dst_u8(d, 0);
            emit_const32(target, 0, out);
            finish_u8_dst(d, target, RegKind::Ref, out);
        }
        IrInsn::ConstString { dst, value } => {
            let s_idx = resolver.intern_string(value);
            let d = r(*dst);
            let target = dst_u8(d, 0);
            if s_idx <= 0xffff {
                out.push(0x001a | (target << 8));
                out.push(s_idx as u16);
            } else {
                out.push(0x001b | (target << 8));
                out.push((s_idx & 0xffff) as u16);
                out.push(((s_idx >> 16) & 0xffff) as u16);
            }
            finish_u8_dst(d, target, RegKind::Ref, out);
        }
        IrInsn::ConstClass { dst, descriptor } => {
            let t_idx = resolver.intern_type(descriptor);
            let d = r(*dst);
            let target = dst_u8(d, 0);
            out.push(0x001c | (target << 8));
            out.push(t_idx);
            finish_u8_dst(d, target, RegKind::Ref, out);
        }
        IrInsn::ConstMethodType { dst, descriptor } => {
            let p_idx = resolver.intern_proto(descriptor);
            let d = r(*dst);
            let target = dst_u8(d, 0);
            out.push(0x00ff | (target << 8));
            out.push(p_idx);
            finish_u8_dst(d, target, RegKind::Ref, out);
        }
        IrInsn::ConstMethodHandle { dst, handle } => {
            let mh_idx = resolver.intern_method_handle(handle);
            let d = r(*dst);
            let target = dst_u8(d, 0);
            out.push(0x00fe | (target << 8));
            out.push(mh_idx);
            finish_u8_dst(d, target, RegKind::Ref, out);
        }
        IrInsn::Unary { dst, op, src } => {
            let (opcode, dst_kind, src_kind) = match op {
                UnOp::NegInt => (0x7b, RegKind::Prim32, RegKind::Prim32),
                UnOp::NegLong => (0x7d, RegKind::Wide64, RegKind::Wide64),
                UnOp::NegFloat => (0x7f, RegKind::Prim32, RegKind::Prim32),
                UnOp::NegDouble => (0x80, RegKind::Wide64, RegKind::Wide64),
                UnOp::IntToLong => (0x81, RegKind::Wide64, RegKind::Prim32),
                UnOp::IntToFloat => (0x82, RegKind::Prim32, RegKind::Prim32),
                UnOp::IntToDouble => (0x83, RegKind::Wide64, RegKind::Prim32),
                UnOp::LongToInt => (0x84, RegKind::Prim32, RegKind::Wide64),
                UnOp::LongToFloat => (0x85, RegKind::Prim32, RegKind::Wide64),
                UnOp::LongToDouble => (0x86, RegKind::Wide64, RegKind::Wide64),
                UnOp::FloatToInt => (0x87, RegKind::Prim32, RegKind::Prim32),
                UnOp::FloatToLong => (0x88, RegKind::Wide64, RegKind::Prim32),
                UnOp::FloatToDouble => (0x89, RegKind::Wide64, RegKind::Prim32),
                UnOp::DoubleToInt => (0x8a, RegKind::Prim32, RegKind::Wide64),
                UnOp::DoubleToLong => (0x8b, RegKind::Wide64, RegKind::Wide64),
                UnOp::DoubleToFloat => (0x8c, RegKind::Prim32, RegKind::Wide64),
                UnOp::IntToByte => (0x8d, RegKind::Prim32, RegKind::Prim32),
                UnOp::IntToChar => (0x8e, RegKind::Prim32, RegKind::Prim32),
                UnOp::IntToShort => (0x8f, RegKind::Prim32, RegKind::Prim32),
            };
            let s4 = ensure_u4_src(r(*src), src_kind, 2, out);
            let d_raw = r(*dst);
            let d4 = if d_raw < 16 { d_raw } else { 0 };
            out.push(opcode | (d4 << 8) | (s4 << 12));
            if d_raw >= 16 {
                emit_move(d_raw, d4, dst_kind, out);
            }
        }
        IrInsn::Binary {
            dst,
            op,
            kind,
            lhs,
            rhs,
        } => {
            let reg_kind = match kind {
                PrimKind::Long | PrimKind::Double => RegKind::Wide64,
                PrimKind::Int | PrimKind::Float => RegKind::Prim32,
            };
            let rhs_kind =
                if *kind == PrimKind::Long && matches!(op, BinOp::Shl | BinOp::Shr | BinOp::Ushr) {
                    RegKind::Prim32
                } else {
                    reg_kind
                };
            let opcode = binary_opcode(*op, *kind)?;
            let d_raw = r(*dst);
            let l_raw = r(*lhs);
            let r_raw = r(*rhs);
            let commutative = matches!(
                op,
                BinOp::Add | BinOp::Mul | BinOp::And | BinOp::Or | BinOp::Xor
            );
            if d_raw < 16 && l_raw < 16 && r_raw < 16 {
                if d_raw == l_raw {
                    out.push((opcode + 0x20) | (d_raw << 8) | (r_raw << 12));
                    return Ok(());
                } else if commutative && d_raw == r_raw {
                    out.push((opcode + 0x20) | (d_raw << 8) | (l_raw << 12));
                    return Ok(());
                }
            }
            let l8 = ensure_u8_src(l_raw, reg_kind, 0, out);
            let r8 = ensure_u8_src(r_raw, rhs_kind, 2, out);
            let d8 = dst_u8(d_raw, 0);
            out.push(opcode | (d8 << 8));
            out.push(l8 | (r8 << 8));
            finish_u8_dst(d_raw, d8, reg_kind, out);
        }
        IrInsn::CmpLong { dst, lhs, rhs } => {
            let l8 = ensure_u8_src(r(*lhs), RegKind::Wide64, 0, out);
            let r8 = ensure_u8_src(r(*rhs), RegKind::Wide64, 2, out);
            let d_raw = r(*dst);
            let d8 = dst_u8(d_raw, 0);
            out.push(0x0031 | (d8 << 8));
            out.push(l8 | (r8 << 8));
            finish_u8_dst(d_raw, d8, RegKind::Prim32, out);
        }
        IrInsn::CmpFloat {
            dst,
            gt_bias,
            lhs,
            rhs,
        } => {
            let op = if *gt_bias { 0x002e } else { 0x002d };
            let l8 = ensure_u8_src(r(*lhs), RegKind::Prim32, 0, out);
            let r8 = ensure_u8_src(r(*rhs), RegKind::Prim32, 1, out);
            let d_raw = r(*dst);
            let d8 = dst_u8(d_raw, 0);
            out.push(op | (d8 << 8));
            out.push(l8 | (r8 << 8));
            finish_u8_dst(d_raw, d8, RegKind::Prim32, out);
        }
        IrInsn::CmpDouble {
            dst,
            gt_bias,
            lhs,
            rhs,
        } => {
            let op = if *gt_bias { 0x0030 } else { 0x002f };
            let l8 = ensure_u8_src(r(*lhs), RegKind::Wide64, 0, out);
            let r8 = ensure_u8_src(r(*rhs), RegKind::Wide64, 2, out);
            let d_raw = r(*dst);
            let d8 = dst_u8(d_raw, 0);
            out.push(op | (d8 << 8));
            out.push(l8 | (r8 << 8));
            finish_u8_dst(d_raw, d8, RegKind::Prim32, out);
        }
        IrInsn::GetStatic {
            dst,
            owner,
            name,
            descriptor,
            kind,
        } => {
            let f_idx = resolver.intern_field(owner, name, descriptor);
            let op = field_op_offset(0x60, descriptor);
            let d_raw = r(*dst);
            let d8 = dst_u8(d_raw, 0);
            out.push(op | (d8 << 8));
            out.push(f_idx);
            finish_u8_dst(d_raw, d8, *kind, out);
        }
        IrInsn::PutStatic {
            src,
            owner,
            name,
            descriptor,
            kind,
        } => {
            let f_idx = resolver.intern_field(owner, name, descriptor);
            let op = field_op_offset(0x67, descriptor);
            let s8 = ensure_u8_src(r(*src), *kind, 0, out);
            out.push(op | (s8 << 8));
            out.push(f_idx);
        }
        IrInsn::GetField {
            dst,
            object,
            owner,
            name,
            descriptor,
            kind,
        } => {
            let f_idx = resolver.intern_field(owner, name, descriptor);
            let op = field_op_offset(0x52, descriptor);
            let obj4 = ensure_u4_src(r(*object), RegKind::Ref, 2, out);
            let d_raw = r(*dst);
            let d4 = if d_raw < 16 { d_raw } else { 0 };
            out.push(op | (d4 << 8) | (obj4 << 12));
            out.push(f_idx);
            if d_raw >= 16 {
                emit_move(d_raw, d4, *kind, out);
            }
        }
        IrInsn::PutField {
            src,
            object,
            owner,
            name,
            descriptor,
            kind,
        } => {
            let f_idx = resolver.intern_field(owner, name, descriptor);
            let op = field_op_offset(0x59, descriptor);
            let s4 = ensure_u4_src(r(*src), *kind, 0, out);
            let obj4 = ensure_u4_src(r(*object), RegKind::Ref, 2, out);
            out.push(op | (s4 << 8) | (obj4 << 12));
            out.push(f_idx);
        }
        IrInsn::ArrayGet {
            dst,
            array,
            index,
            elem_kind,
        } => {
            let op = array_op_offset(0x44, *elem_kind);
            let kind = elem_kind.ir_type().reg_kind();
            let arr8 = ensure_u8_src(r(*array), RegKind::Ref, 0, out);
            let idx8 = ensure_u8_src(r(*index), RegKind::Prim32, 1, out);
            let d_raw = r(*dst);
            let d8 = dst_u8(d_raw, 0);
            out.push(op | (d8 << 8));
            out.push(arr8 | (idx8 << 8));
            finish_u8_dst(d_raw, d8, kind, out);
        }
        IrInsn::ArrayPut {
            src,
            array,
            index,
            elem_kind,
        } => {
            let op = array_op_offset(0x4b, *elem_kind);
            let kind = elem_kind.ir_type().reg_kind();
            let s8 = ensure_u8_src(r(*src), kind, 0, out);
            let arr8 = ensure_u8_src(r(*array), RegKind::Ref, 2, out);
            let idx8 = ensure_u8_src(r(*index), RegKind::Prim32, 3, out);
            out.push(op | (s8 << 8));
            out.push(arr8 | (idx8 << 8));
        }
        IrInsn::ArrayLength { dst, array } => {
            let arr4 = ensure_u4_src(r(*array), RegKind::Ref, 1, out);
            let d_raw = r(*dst);
            let d4 = if d_raw < 16 { d_raw } else { 0 };
            out.push(0x0021 | (d4 << 8) | (arr4 << 12));
            if d_raw >= 16 {
                emit_move(d_raw, d4, RegKind::Prim32, out);
            }
        }
        IrInsn::NewInstance { dst, class_desc } => {
            let t_idx = resolver.intern_type(class_desc);
            let d_raw = r(*dst);
            let d8 = dst_u8(d_raw, 0);
            out.push(0x0022 | (d8 << 8));
            out.push(t_idx);
            finish_u8_dst(d_raw, d8, RegKind::Ref, out);
        }
        IrInsn::NewArray {
            dst,
            len,
            array_desc,
        } => {
            let t_idx = resolver.intern_type(array_desc);
            let len4 = ensure_u4_src(r(*len), RegKind::Prim32, 2, out);
            let d_raw = r(*dst);
            let d4 = if d_raw < 16 { d_raw } else { 0 };
            out.push(0x0023 | (d4 << 8) | (len4 << 12));
            out.push(t_idx);
            if d_raw >= 16 {
                emit_move(d_raw, d4, RegKind::Ref, out);
            }
        }
        IrInsn::CheckCast {
            dst,
            value,
            type_desc,
        } => {
            let t_idx = resolver.intern_type(type_desc);
            let d_raw = r(*dst);
            let s_raw = r(*value);
            let target8 = if d_raw < 256 { d_raw } else { 0 };
            if target8 != s_raw {
                emit_move(target8, s_raw, RegKind::Ref, out);
            }
            out.push(0x001f | (target8 << 8));
            out.push(t_idx);
            if d_raw >= 256 {
                emit_move(d_raw, target8, RegKind::Ref, out);
            }
        }
        IrInsn::InstanceOf {
            dst,
            value,
            type_desc,
        } => {
            let t_idx = resolver.intern_type(type_desc);
            let v4 = ensure_u4_src(r(*value), RegKind::Ref, 2, out);
            let d_raw = r(*dst);
            let d4 = if d_raw < 16 { d_raw } else { 0 };
            out.push(0x0020 | (d4 << 8) | (v4 << 12));
            out.push(t_idx);
            if d_raw >= 16 {
                emit_move(d_raw, d4, RegKind::Prim32, out);
            }
        }
        IrInsn::MonitorEnter { object } => {
            let o8 = ensure_u8_src(r(*object), RegKind::Ref, 0, out);
            out.push(0x001d | (o8 << 8));
        }
        IrInsn::MonitorExit { object } => {
            let o8 = ensure_u8_src(r(*object), RegKind::Ref, 0, out);
            out.push(0x001e | (o8 << 8));
        }
        IrInsn::Invoke {
            dst,
            kind,
            owner,
            name,
            descriptor,
            args,
        } => {
            let (m_idx, poly_proto, op_35c, op_3rc) = if *kind == DexInvokeKind::Polymorphic {
                let erased = r8x_ir::polymorphic_erased_descriptor(owner, name)
                    .unwrap_or(descriptor.as_str());
                let mid = resolver.intern_method(owner, name, erased);
                let pid = resolver.intern_proto(descriptor);
                (mid, Some(pid), 0x00fa, 0x00fb)
            } else {
                let mid = resolver.intern_method(owner, name, descriptor);
                let op35 = match kind {
                    DexInvokeKind::Virtual => 0x6e,
                    DexInvokeKind::Super => 0x6f,
                    DexInvokeKind::Direct => 0x70,
                    DexInvokeKind::Static => 0x71,
                    DexInvokeKind::Interface => 0x72,
                    DexInvokeKind::Polymorphic => unreachable!(),
                };
                (mid, None, op35, op35 + 6)
            };

            match plan_invoke_staging(args, method, alloc) {
                InvokeStagingPlan::Direct35c { slot_regs, count } => {
                    let c = slot_regs[0];
                    let d = slot_regs[1];
                    let e = slot_regs[2];
                    let f = slot_regs[3];
                    let g = slot_regs[4];
                    out.push(op_35c | (g << 8) | (count << 12));
                    out.push(m_idx);
                    out.push(c | (d << 4) | (e << 8) | (f << 12));
                    if let Some(p_idx) = poly_proto {
                        out.push(p_idx);
                    }
                }
                InvokeStagingPlan::PartialScratch35c {
                    moves,
                    slot_regs,
                    count,
                } => {
                    for &(arg_pos, orig_reg, low_reg, r_kind) in &moves {
                        if let Some(const_insn) = direct_arg_consts.get(&(stmt_idx, arg_pos)) {
                            emit_const_into_u8(const_insn, low_reg, resolver, out);
                        } else {
                            emit_move(low_reg, orig_reg, r_kind, out);
                        }
                    }
                    out.push(op_35c | (slot_regs[4] << 8) | (count << 12));
                    out.push(m_idx);
                    out.push(
                        slot_regs[0]
                            | (slot_regs[1] << 4)
                            | (slot_regs[2] << 8)
                            | (slot_regs[3] << 12),
                    );
                    if let Some(p_idx) = poly_proto {
                        out.push(p_idx);
                    }
                }
                InvokeStagingPlan::ContiguousRange { first_reg, count } => {
                    out.push(op_3rc | (count << 8));
                    out.push(m_idx);
                    out.push(first_reg);
                    if let Some(p_idx) = poly_proto {
                        out.push(p_idx);
                    }
                }
                InvokeStagingPlan::StagedRange { stage_ops, count } => {
                    for &(arg_pos, stage_reg, src_reg, r_kind) in &stage_ops {
                        if let Some(const_insn) = direct_arg_consts.get(&(stmt_idx, arg_pos)) {
                            emit_const_into_u8(const_insn, stage_reg, resolver, out);
                        } else {
                            emit_move(stage_reg, src_reg, r_kind, out);
                        }
                    }
                    out.push(op_3rc | (count << 8));
                    out.push(m_idx);
                    out.push(alloc.range_base);
                    if let Some(p_idx) = poly_proto {
                        out.push(p_idx);
                    }
                }
            }

            if let Some(d_val) = dst {
                let d_raw = r(*d_val);
                let r_kind = method.value_types[d_val.0 as usize].reg_kind();
                let mv_op = match r_kind {
                    RegKind::Prim32 => 0x0a,
                    RegKind::Wide64 => 0x0b,
                    RegKind::Ref => 0x0c,
                };
                let d8 = dst_u8(d_raw, 0);
                out.push(mv_op | (d8 << 8));
                finish_u8_dst(d_raw, d8, r_kind, out);
            }
        }
        IrInsn::InvokeDynamic { .. } => {
            bail!("InvokeDynamic reached DEX codegen without desugaring");
        }
    }
    Ok(())
}

fn insn_throws(insn: &IrInsn) -> bool {
    matches!(
        insn,
        IrInsn::Binary {
            op: BinOp::Div | BinOp::Rem,
            kind: PrimKind::Int | PrimKind::Long,
            ..
        } | IrInsn::GetStatic { .. }
            | IrInsn::PutStatic { .. }
            | IrInsn::GetField { .. }
            | IrInsn::PutField { .. }
            | IrInsn::ArrayGet { .. }
            | IrInsn::ArrayPut { .. }
            | IrInsn::ArrayLength { .. }
            | IrInsn::NewInstance { .. }
            | IrInsn::NewArray { .. }
            | IrInsn::ConstClass { .. }
            | IrInsn::ConstMethodType { .. }
            | IrInsn::ConstMethodHandle { .. }
            | IrInsn::CheckCast { .. }
            | IrInsn::InstanceOf { .. }
            | IrInsn::MonitorEnter { .. }
            | IrInsn::MonitorExit { .. }
            | IrInsn::Invoke { .. }
    )
}

fn term_line(term: &Terminator) -> Option<u32> {
    match term {
        Terminator::Return(_, l)
        | Terminator::Throw(_, l)
        | Terminator::IfZero { line: l, .. }
        | Terminator::IfCmp { line: l, .. }
        | Terminator::Switch { line: l, .. } => *l,
        Terminator::Goto(_) => None,
    }
}

fn field_op_offset(base: u16, desc: &str) -> u16 {
    match desc.as_bytes().first() {
        Some(b'Z') => base + 3,
        Some(b'B') => base + 4,
        Some(b'C') => base + 5,
        Some(b'S') => base + 6,
        Some(b'J' | b'D') => base + 1,
        Some(b'L' | b'[') => base + 2,
        _ => base,
    }
}

fn array_op_offset(base: u16, kind: ArrayElemKind) -> u16 {
    match kind {
        ArrayElemKind::Int | ArrayElemKind::Float => base,
        ArrayElemKind::Long | ArrayElemKind::Double => base + 1,
        ArrayElemKind::Object => base + 2,
        ArrayElemKind::Boolean => base + 3,
        ArrayElemKind::Byte => base + 4,
        ArrayElemKind::Char => base + 5,
        ArrayElemKind::Short => base + 6,
    }
}

fn binary_opcode(op: BinOp, kind: PrimKind) -> Result<u16> {
    Ok(match (kind, op) {
        (PrimKind::Int, BinOp::Add) => 0x90,
        (PrimKind::Int, BinOp::Sub) => 0x91,
        (PrimKind::Int, BinOp::Mul) => 0x92,
        (PrimKind::Int, BinOp::Div) => 0x93,
        (PrimKind::Int, BinOp::Rem) => 0x94,
        (PrimKind::Int, BinOp::And) => 0x95,
        (PrimKind::Int, BinOp::Or) => 0x96,
        (PrimKind::Int, BinOp::Xor) => 0x97,
        (PrimKind::Int, BinOp::Shl) => 0x98,
        (PrimKind::Int, BinOp::Shr) => 0x99,
        (PrimKind::Int, BinOp::Ushr) => 0x9a,
        (PrimKind::Long, BinOp::Add) => 0x9b,
        (PrimKind::Long, BinOp::Sub) => 0x9c,
        (PrimKind::Long, BinOp::Mul) => 0x9d,
        (PrimKind::Long, BinOp::Div) => 0x9e,
        (PrimKind::Long, BinOp::Rem) => 0x9f,
        (PrimKind::Long, BinOp::And) => 0xa0,
        (PrimKind::Long, BinOp::Or) => 0xa1,
        (PrimKind::Long, BinOp::Xor) => 0xa2,
        (PrimKind::Long, BinOp::Shl) => 0xa3,
        (PrimKind::Long, BinOp::Shr) => 0xa4,
        (PrimKind::Long, BinOp::Ushr) => 0xa5,
        (PrimKind::Float, BinOp::Add) => 0xa6,
        (PrimKind::Float, BinOp::Sub) => 0xa7,
        (PrimKind::Float, BinOp::Mul) => 0xa8,
        (PrimKind::Float, BinOp::Div) => 0xa9,
        (PrimKind::Float, BinOp::Rem) => 0xaa,
        (PrimKind::Double, BinOp::Add) => 0xab,
        (PrimKind::Double, BinOp::Sub) => 0xac,
        (PrimKind::Double, BinOp::Mul) => 0xad,
        (PrimKind::Double, BinOp::Div) => 0xae,
        (PrimKind::Double, BinOp::Rem) => 0xaf,
        _ => bail!("unsupported binary op {op:?} on {kind:?}"),
    })
}

fn emit_move(dst: u16, src: u16, kind: RegKind, out: &mut Vec<u16>) {
    if dst == src {
        return;
    }
    let base = move_opcode_base(kind);
    if dst < 16 && src < 16 {
        out.push(base | (dst << 8) | (src << 12));
    } else if dst < 256 {
        out.push((base + 1) | (dst << 8));
        out.push(src);
    } else {
        out.push(base + 2);
        out.push(dst);
        out.push(src);
    }
}

fn ensure_u4_src(reg: u16, kind: RegKind, scratch: u16, out: &mut Vec<u16>) -> u16 {
    if reg < 16 {
        reg
    } else {
        emit_move(scratch, reg, kind, out);
        scratch
    }
}

enum InvokeStagingPlan {
    Direct35c {
        slot_regs: [u16; 5],
        count: u16,
    },
    PartialScratch35c {
        /// `(arg_pos, orig_reg, low_reg, r_kind)`
        moves: Vec<(usize, u16, u16, RegKind)>,
        slot_regs: [u16; 5],
        count: u16,
    },
    ContiguousRange {
        first_reg: u16,
        count: u16,
    },
    StagedRange {
        /// `(arg_pos, stage_reg, src_reg, r_kind)`
        stage_ops: Vec<(usize, u16, u16, RegKind)>,
        count: u16,
    },
}

fn plan_invoke_staging(
    args: &[ValueId],
    method: &IrMethod,
    alloc: &RegAllocResult,
) -> InvokeStagingPlan {
    let r = |v: ValueId| alloc.val_to_reg[v.0 as usize];
    let mut arg_regs: Vec<u16> = Vec::with_capacity(args.len() * 2);
    for &a in args {
        let reg = r(a);
        let wide = method.value_types[a.0 as usize].is_wide();
        arg_regs.push(reg);
        if wide {
            arg_regs.push(reg + 1);
        }
    }

    if arg_regs.len() <= 5 && arg_regs.iter().all(|&reg| reg < 16) {
        let mut slot_regs = [0u16; 5];
        for (i, &reg) in arg_regs.iter().enumerate() {
            slot_regs[i] = reg;
        }
        return InvokeStagingPlan::Direct35c {
            slot_regs,
            count: arg_regs.len() as u16,
        };
    }

    if !arg_regs.is_empty()
        && arg_regs.len() <= 255
        && arg_regs.windows(2).all(|w| w[1] == w[0] + 1)
    {
        return InvokeStagingPlan::ContiguousRange {
            first_reg: arg_regs[0],
            count: arg_regs.len() as u16,
        };
    }

    if arg_regs.len() <= 5 && alloc.low_scratch >= 4 {
        let mut moves: Vec<(usize, u16, u16, RegKind)> = Vec::with_capacity(5);
        let mut next_scratch = 0u16;
        let mut fits = true;
        for (arg_pos, &a) in args.iter().enumerate() {
            let reg = r(a);
            let r_kind = method.value_types[a.0 as usize].reg_kind();
            let wide = r_kind == RegKind::Wide64;
            let is_high = if wide { reg >= 15 } else { reg >= 16 };
            if is_high && !moves.iter().any(|&(_, orig, _, _)| orig == reg) {
                let span = if wide { 2 } else { 1 };
                if next_scratch + span > alloc.low_scratch {
                    fits = false;
                    break;
                }
                moves.push((arg_pos, reg, next_scratch, r_kind));
                next_scratch += span;
            }
        }
        if fits {
            let mut slot_regs = [0u16; 5];
            let mut slot_pos = 0usize;
            for &a in args {
                let reg = r(a);
                let wide = method.value_types[a.0 as usize].is_wide();
                let eff = moves
                    .iter()
                    .find(|&&(_, orig, _, _)| orig == reg)
                    .map_or(reg, |&(_, _, low, _)| low);
                slot_regs[slot_pos] = eff;
                slot_pos += 1;
                if wide {
                    slot_regs[slot_pos] = eff + 1;
                    slot_pos += 1;
                }
            }
            return InvokeStagingPlan::PartialScratch35c {
                moves,
                slot_regs,
                count: slot_pos as u16,
            };
        }
    }

    let mut stage_ops = Vec::with_capacity(args.len());
    let mut cur_slot = alloc.range_base;
    for (arg_pos, &a) in args.iter().enumerate() {
        let src_reg = r(a);
        let r_kind = method.value_types[a.0 as usize].reg_kind();
        stage_ops.push((arg_pos, cur_slot, src_reg, r_kind));
        cur_slot += if r_kind == RegKind::Wide64 { 2 } else { 1 };
    }
    InvokeStagingPlan::StagedRange {
        stage_ops,
        count: cur_slot - alloc.range_base,
    }
}

fn emit_const_into_u8(
    insn: &IrInsn,
    target8: u16,
    resolver: &mut impl DexIndexResolver,
    out: &mut Vec<u16>,
) {
    match insn {
        IrInsn::ConstInt { value, .. } => emit_const32(target8, *value as u32, out),
        IrInsn::ConstFloat { bits, .. } => emit_const32(target8, *bits, out),
        IrInsn::ConstLong { value, .. } => emit_const64(target8, *value as u64, out),
        IrInsn::ConstDouble { bits, .. } => emit_const64(target8, *bits, out),
        IrInsn::ConstNull { .. } => emit_const32(target8, 0, out),
        IrInsn::ConstString { value, .. } => {
            let s_idx = resolver.intern_string(value);
            if s_idx <= 0xffff {
                out.push(0x001a | (target8 << 8));
                out.push(s_idx as u16);
            } else {
                out.push(0x001b | (target8 << 8));
                out.push((s_idx & 0xffff) as u16);
                out.push(((s_idx >> 16) & 0xffff) as u16);
            }
        }
        IrInsn::ConstClass { descriptor, .. } => {
            let t_idx = resolver.intern_type(descriptor);
            out.push(0x001c | (target8 << 8));
            out.push(t_idx);
        }
        _ => {}
    }
}

fn plan_block_invoke_const_direct(
    blk: &r8x_ir::BasicBlock,
    method: &IrMethod,
    alloc: &RegAllocResult,
    val_def_count: &[u32],
    val_use_count: &[u32],
    skip_binop_const: &[bool],
) -> (Vec<bool>, FxHashMap<(usize, usize), IrInsn>) {
    let n = blk.insns.len();
    let mut skip_invoke_const = vec![false; n];
    let mut direct_arg_consts: FxHashMap<(usize, usize), IrInsn> = FxHashMap::default();
    if n < 2 {
        return (skip_invoke_const, direct_arg_consts);
    }

    // Track `ValueId -> (const_stmt_idx, can_throw)` for single-def/single-use constants in `blk`.
    let mut const_defs: FxHashMap<ValueId, (usize, bool)> = FxHashMap::default();
    for (si, stmt) in blk.insns.iter().enumerate() {
        if skip_binop_const[si] {
            continue;
        }
        match &stmt.insn {
            IrInsn::ConstInt { dst, .. }
            | IrInsn::ConstFloat { dst, .. }
            | IrInsn::ConstLong { dst, .. }
            | IrInsn::ConstDouble { dst, .. }
            | IrInsn::ConstNull { dst } => {
                let di = dst.0 as usize;
                if val_def_count.get(di).copied().unwrap_or(0) == 1
                    && val_use_count.get(di).copied().unwrap_or(0) == 1
                {
                    const_defs.insert(*dst, (si, false));
                }
            }
            IrInsn::ConstString { dst, .. } => {
                let di = dst.0 as usize;
                if blk.catch_handlers.is_empty()
                    && val_def_count.get(di).copied().unwrap_or(0) == 1
                    && val_use_count.get(di).copied().unwrap_or(0) == 1
                {
                    const_defs.insert(*dst, (si, false));
                }
            }
            IrInsn::ConstClass { dst, .. } => {
                let di = dst.0 as usize;
                if blk.catch_handlers.is_empty()
                    && val_def_count.get(di).copied().unwrap_or(0) == 1
                    && val_use_count.get(di).copied().unwrap_or(0) == 1
                {
                    const_defs.insert(*dst, (si, true));
                }
            }
            _ => {}
        }
    }
    if const_defs.is_empty() {
        return (skip_invoke_const, direct_arg_consts);
    }

    let is_const_copy_or_new = |insn: &IrInsn| -> bool {
        matches!(
            insn,
            IrInsn::ConstInt { .. }
                | IrInsn::ConstFloat { .. }
                | IrInsn::ConstLong { .. }
                | IrInsn::ConstDouble { .. }
                | IrInsn::ConstNull { .. }
                | IrInsn::ConstString { .. }
                | IrInsn::ConstClass { .. }
                | IrInsn::Copy { .. }
                | IrInsn::NewInstance { .. }
        )
    };

    for (inv_si, stmt) in blk.insns.iter().enumerate() {
        let IrInsn::Invoke { args, .. } = &stmt.insn else {
            continue;
        };
        if args.is_empty() {
            continue;
        }
        let staged_targets: Vec<(usize, u16, RegKind)> = match plan_invoke_staging(args, method, alloc) {
            InvokeStagingPlan::PartialScratch35c { moves, .. } => moves
                .into_iter()
                .map(|(ap, _, low_reg, rk)| (ap, low_reg, rk))
                .collect(),
            InvokeStagingPlan::StagedRange { stage_ops, .. } => stage_ops
                .into_iter()
                .map(|(ap, stage_reg, _, rk)| (ap, stage_reg, rk))
                .collect(),
            InvokeStagingPlan::Direct35c { .. } | InvokeStagingPlan::ContiguousRange { .. } => {
                continue;
            }
        };

        for (arg_pos, stage_reg, rk) in staged_targets {
            let max_stage = if rk == RegKind::Wide64 {
                stage_reg + 1
            } else {
                stage_reg
            };
            if max_stage >= 256 {
                continue;
            }
            let a = args[arg_pos];
            let Some(&(const_si, may_throw)) = const_defs.get(&a) else {
                continue;
            };
            if const_si >= inv_si || skip_invoke_const[const_si] {
                continue;
            }
            if args.iter().filter(|&&x| x == a).count() != 1 {
                continue;
            }
            if may_throw
                && !blk.insns[const_si + 1..inv_si]
                    .iter()
                    .all(|s| is_const_copy_or_new(&s.insn))
            {
                continue;
            }
            skip_invoke_const[const_si] = true;
            direct_arg_consts.insert((inv_si, arg_pos), blk.insns[const_si].insn.clone());
        }
    }

    (skip_invoke_const, direct_arg_consts)
}

#[derive(Clone, Copy)]
enum ArrayConstVal {
    Int(i32),
    Float(u32),
    Long(i64),
    Double(u64),
    Null,
    String,
}

fn stmt_reads_value(insn: &IrInsn, target: ValueId) -> bool {
    let mut found = false;
    visit_insn_uses(insn, |v| {
        if v == target {
            found = true;
        }
    });
    found
}

fn plan_block_array_literals(
    blk: &r8x_ir::BasicBlock,
    method: &IrMethod,
    alloc: &RegAllocResult,
    val_def_count: &[u32],
    val_use_count: &[u32],
    skip_const: &[bool],
    skip_invoke_const: &[bool],
) -> FxHashMap<usize, ArrayLiteralOp> {
    let n_insns = blk.insns.len();
    let mut ops: FxHashMap<usize, ArrayLiteralOp> = FxHashMap::default();
    if n_insns < 3 {
        return ops;
    }

    let mut const_defs: FxHashMap<ValueId, (usize, ArrayConstVal)> = FxHashMap::default();
    let mut def_stmt_in_blk: FxHashMap<ValueId, usize> = FxHashMap::default();
    for (si, stmt) in blk.insns.iter().enumerate() {
        if skip_const[si] || skip_invoke_const[si] {
            continue;
        }
        if let Some(d) = insn_def(&stmt.insn)
            && val_def_count.get(d.0 as usize).copied().unwrap_or(0) == 1
        {
            def_stmt_in_blk.insert(d, si);
            let cv = match &stmt.insn {
                IrInsn::ConstInt { value, .. } => Some(ArrayConstVal::Int(*value)),
                IrInsn::ConstFloat { bits, .. } => Some(ArrayConstVal::Float(*bits)),
                IrInsn::ConstLong { value, .. } => Some(ArrayConstVal::Long(*value)),
                IrInsn::ConstDouble { bits, .. } => Some(ArrayConstVal::Double(*bits)),
                IrInsn::ConstNull { .. } => Some(ArrayConstVal::Null),
                IrInsn::ConstString { .. } => Some(ArrayConstVal::String),
                _ => None,
            };
            if let Some(c) = cv {
                const_defs.insert(d, (si, c));
            }
        }
    }

    let mut array_skipped = vec![false; n_insns];
    let allow_const_string = blk.catch_handlers.is_empty();

    let mut new_si = 0usize;
    while new_si < n_insns {
        if skip_const[new_si] || skip_invoke_const[new_si] || array_skipped[new_si] {
            new_si += 1;
            continue;
        }
        let IrInsn::NewArray {
            dst: arr,
            len: len_v,
            array_desc,
        } = &blk.insns[new_si].insn
        else {
            new_si += 1;
            continue;
        };
        let Some(&(len_def_si, ArrayConstVal::Int(len_i32))) = const_defs.get(len_v) else {
            new_si += 1;
            continue;
        };
        let Ok(len_usize) = usize::try_from(len_i32) else {
            new_si += 1;
            continue;
        };
        if len_usize == 0 {
            new_si += 1;
            continue;
        }
        // If another value aliased or rewrote `arr`, require SSA single-def in-block for soundness.
        if val_def_count.get(arr.0 as usize).copied().unwrap_or(0) != 1 {
            new_si += 1;
            continue;
        }

        // Scan forward for exact `0..len_usize` sequential `ArrayPut` initializations of `*arr`.
        let mut puts: Vec<(usize, ValueId, ValueId, ArrayElemKind)> =
            Vec::with_capacity(len_usize);
        let mut scan_ok = true;
        let mut cur = new_si + 1;
        while cur < n_insns && puts.len() < len_usize {
            if skip_const[cur] || skip_invoke_const[cur] || array_skipped[cur] {
                cur += 1;
                continue;
            }
            let stmt = &blk.insns[cur];
            match &stmt.insn {
                IrInsn::ArrayPut {
                    src,
                    array,
                    index,
                    elem_kind,
                } if *array == *arr => {
                    if *src == *arr
                        || !matches!(
                            const_defs.get(index),
                            Some(&(_, ArrayConstVal::Int(idx_val))) if idx_val == puts.len() as i32
                        )
                    {
                        scan_ok = false;
                        break;
                    }
                    puts.push((cur, *index, *src, *elem_kind));
                }
                IrInsn::ConstInt { .. }
                | IrInsn::ConstFloat { .. }
                | IrInsn::ConstLong { .. }
                | IrInsn::ConstDouble { .. }
                | IrInsn::ConstNull { .. } => {}
                IrInsn::ConstString { .. } if allow_const_string => {}
                IrInsn::Copy { dst, src, .. } if *dst != *arr && *src != *arr => {}
                other if !stmt_reads_value(other, *arr) && insn_def(other) != Some(*arr) => {
                    // Any non-pure / throwing / side-effecting insn breaks array-literal folding.
                    scan_ok = false;
                    break;
                }
                _ => {
                    scan_ok = false;
                    break;
                }
            }
            cur += 1;
        }

        if !scan_ok || puts.len() != len_usize {
            new_si += 1;
            continue;
        }
        let put_last_si = puts.last().unwrap().0;
        let arr_reg = alloc.val_to_reg[arr.0 as usize];

        // Pattern 1: `filled-new-array {vC..vG}, type@BBBB` for 1 <= len <= 5 on `[I` or `[L...;` / `[[`.
        let is_ref_array = array_desc.starts_with("[L") || array_desc.starts_with("[[");
        let supports_filled = (1..=5).contains(&len_usize) && (array_desc == "[I" || is_ref_array);
        let mut matched = false;
        if supports_filled {
            let expected_elem_kind = if array_desc == "[I" {
                ArrayElemKind::Int
            } else {
                ArrayElemKind::Object
            };
            let elem_desc = &array_desc[1..];
            let elems_sound = puts.iter().all(|&(_, _, elem, ek)| {
                if ek != expected_elem_kind {
                    return false;
                }
                let e_reg = alloc.val_to_reg[elem.0 as usize];
                if e_reg >= 16 || e_reg == arr_reg {
                    return false;
                }
                let Some(e_ty) = method.value_types.get(elem.0 as usize) else {
                    return false;
                };
                if array_desc == "[I" {
                    matches!(e_ty, IrType::Int)
                } else if elem_desc == "Ljava/lang/Object;" {
                    e_ty.reg_kind() == RegKind::Ref
                } else {
                    match e_ty {
                        IrType::Null => true,
                        IrType::Ref(actual)
                            if actual == elem_desc
                                || (elem_desc == "Ljava/lang/CharSequence;"
                                    && actual == "Ljava/lang/String;") =>
                        {
                            true
                        }
                        _ => {
                            matches!(
                                const_defs.get(&elem),
                                Some(&(_, ArrayConstVal::Null))
                            ) || ((elem_desc == "Ljava/lang/String;"
                                || elem_desc == "Ljava/lang/CharSequence;")
                                && matches!(
                                    const_defs.get(&elem),
                                    Some(&(_, ArrayConstVal::String))
                                ))
                        }
                    }
                }
            });

            if elems_sound {
                // Determine constants solely consumed by skipped `NewArray` / `ArrayPut` instructions.
                let mut consumed: FxHashMap<ValueId, u32> = FxHashMap::default();
                *consumed.entry(*len_v).or_insert(0) += 1;
                for &(_, idx_v, _, _) in &puts {
                    *consumed.entry(idx_v).or_insert(0) += 1;
                }
                let mut candidate_skip = vec![false; n_insns];
                candidate_skip[new_si] = true;
                for &(psi, _, _, _) in &puts[..len_usize - 1] {
                    candidate_skip[psi] = true;
                }
                for (cv, used_here) in consumed {
                    if let Some(&(dsi, _)) = const_defs.get(&cv)
                        && !array_skipped[dsi]
                        && val_use_count.get(cv.0 as usize).copied().unwrap_or(0) == used_here
                    {
                        candidate_skip[dsi] = true;
                    }
                }

                // Ensure no kept statement between each element's availability and `put_last_si`
                // overwrites its physical register (including scratch `0..low_scratch` on reg >= 256).
                let regs_preserved = puts.iter().all(|&(_, _, elem, _)| {
                    let e_reg = alloc.val_to_reg[elem.0 as usize];
                    let start = match def_stmt_in_blk.get(&elem).copied() {
                        Some(dsi) if dsi > put_last_si => return false,
                        Some(dsi) if dsi > new_si => dsi + 1,
                        _ => new_si + 1,
                    };
                    for k in start..put_last_si {
                        if skip_const[k]
                            || skip_invoke_const[k]
                            || array_skipped[k]
                            || candidate_skip[k]
                        {
                            continue;
                        }
                        if let Some(d) = insn_def(&blk.insns[k].insn) {
                            let d_reg = alloc.val_to_reg[d.0 as usize];
                            let d_wide = method
                                .value_types
                                .get(d.0 as usize)
                                .is_some_and(IrType::is_wide);
                            if d_reg == e_reg || (d_wide && d_reg + 1 == e_reg) {
                                return false;
                            }
                            if d_reg >= 256 && e_reg < alloc.low_scratch.max(2) {
                                return false;
                            }
                        }
                        if let IrInsn::Invoke { args, .. } = &blk.insns[k].insn {
                            match plan_invoke_staging(args, method, alloc) {
                                InvokeStagingPlan::StagedRange { count, .. }
                                    if e_reg >= alloc.range_base
                                        && e_reg < alloc.range_base + count =>
                                {
                                    return false;
                                }
                                InvokeStagingPlan::PartialScratch35c { moves, .. }
                                    if moves.iter().any(|&(_, _, low_reg, rk)| {
                                        let span = if rk == RegKind::Wide64 { 2 } else { 1 };
                                        e_reg >= low_reg && e_reg < low_reg + span
                                    }) =>
                                {
                                    return false;
                                }
                                _ => {}
                            }
                        }
                    }
                    true
                });

                if regs_preserved {
                    let mut elem_regs = [0u16; 5];
                    for (i, &(_, _, elem, _)) in puts.iter().enumerate() {
                        elem_regs[i] = alloc.val_to_reg[elem.0 as usize];
                    }
                    for (si, &is_sk) in candidate_skip.iter().enumerate() {
                        if is_sk {
                            array_skipped[si] = true;
                            ops.insert(si, ArrayLiteralOp::SkipOnly);
                        }
                    }
                    array_skipped[put_last_si] = true;
                    ops.insert(
                        put_last_si,
                        ArrayLiteralOp::FilledNewArray {
                            elem_regs,
                            count: len_usize as u16,
                            dst_reg: arr_reg,
                            array_desc: array_desc.clone(),
                            line: blk.insns[new_si].line,
                        },
                    );
                    let _ = len_def_si;
                    matched = true;
                }
            }
        }

        // Pattern 2: `fill-array-data` (`0x26`) + payload (`0x0300`) for primitive constant arrays.
        if !matched {
            let prim_spec: Option<(u16, ArrayElemKind, usize)> = match array_desc.as_str() {
                "[Z" => Some((1, ArrayElemKind::Boolean, 4)),
                "[B" => Some((1, ArrayElemKind::Byte, 4)),
                "[S" => Some((2, ArrayElemKind::Short, 4)),
                "[C" => Some((2, ArrayElemKind::Char, 4)),
                "[I" => Some((4, ArrayElemKind::Int, 4)),
                "[F" => Some((4, ArrayElemKind::Float, 4)),
                "[J" => Some((8, ArrayElemKind::Long, 3)),
                "[D" => Some((8, ArrayElemKind::Double, 3)),
                _ => None,
            };
            if let Some((elem_width, expected_kind, min_elems)) = prim_spec
                && len_usize >= min_elems
            {
                let mut raw_bytes = Vec::with_capacity(len_usize * usize::from(elem_width));
                let mut all_const = true;
                for &(_, _, elem, ek) in &puts {
                    if ek != expected_kind {
                        all_const = false;
                        break;
                    }
                    match (expected_kind, const_defs.get(&elem)) {
                        (ArrayElemKind::Boolean, Some(&(_, ArrayConstVal::Int(v)))) => {
                            raw_bytes.push((v & 1) as u8);
                        }
                        (ArrayElemKind::Byte, Some(&(_, ArrayConstVal::Int(v)))) => {
                            raw_bytes.push((v as i8) as u8);
                        }
                        (ArrayElemKind::Short, Some(&(_, ArrayConstVal::Int(v)))) => {
                            raw_bytes.extend_from_slice(&(v as i16).to_le_bytes());
                        }
                        (ArrayElemKind::Char, Some(&(_, ArrayConstVal::Int(v)))) => {
                            raw_bytes.extend_from_slice(&(v as u16).to_le_bytes());
                        }
                        (ArrayElemKind::Int, Some(&(_, ArrayConstVal::Int(v)))) => {
                            raw_bytes.extend_from_slice(&v.to_le_bytes());
                        }
                        (ArrayElemKind::Float, Some(&(_, ArrayConstVal::Float(bits)))) => {
                            raw_bytes.extend_from_slice(&bits.to_le_bytes());
                        }
                        (ArrayElemKind::Long, Some(&(_, ArrayConstVal::Long(v)))) => {
                            raw_bytes.extend_from_slice(&v.to_le_bytes());
                        }
                        (ArrayElemKind::Double, Some(&(_, ArrayConstVal::Double(bits)))) => {
                            raw_bytes.extend_from_slice(&bits.to_le_bytes());
                        }
                        _ => {
                            all_const = false;
                            break;
                        }
                    }
                }

                if all_const {
                    let mut consumed: FxHashMap<ValueId, u32> = FxHashMap::default();
                    for &(_, idx_v, val_v, _) in &puts {
                        *consumed.entry(idx_v).or_insert(0) += 1;
                        *consumed.entry(val_v).or_insert(0) += 1;
                    }
                    for &(psi, _, _, _) in &puts {
                        array_skipped[psi] = true;
                        ops.insert(psi, ArrayLiteralOp::SkipOnly);
                    }
                    for (cv, used_here) in consumed {
                        if let Some(&(dsi, _)) = const_defs.get(&cv)
                            && !array_skipped[dsi]
                            && val_use_count.get(cv.0 as usize).copied().unwrap_or(0) == used_here
                        {
                            array_skipped[dsi] = true;
                            ops.insert(dsi, ArrayLiteralOp::SkipOnly);
                        }
                    }
                    ops.insert(
                        new_si,
                        ArrayLiteralOp::FillArrayData {
                            arr_reg,
                            elem_width,
                            count: len_usize as u32,
                            raw_bytes,
                        },
                    );
                    matched = true;
                }
            }
        }

        if matched {
            new_si = put_last_si + 1;
        } else {
            new_si += 1;
        }
    }

    ops
}

fn ensure_u8_src(reg: u16, kind: RegKind, scratch: u16, out: &mut Vec<u16>) -> u16 {
    if reg < 256 {
        reg
    } else {
        emit_move(scratch, reg, kind, out);
        scratch
    }
}

fn dst_u8(dst: u16, scratch: u16) -> u16 {
    if dst < 256 { dst } else { scratch }
}

fn finish_u8_dst(dst: u16, target: u16, kind: RegKind, out: &mut Vec<u16>) {
    if dst >= 256 {
        emit_move(dst, target, kind, out);
    }
}

fn emit_return_reg(op: u16, reg: u16, kind: RegKind, out: &mut Vec<u16>) {
    let r8 = ensure_u8_src(reg, kind, 0, out);
    out.push(op | (r8 << 8));
}

fn emit_const32(reg8: u16, val: u32, out: &mut Vec<u16>) {
    let signed = val as i32;
    if reg8 < 16 && (-8..=7).contains(&signed) {
        out.push(0x0012 | (reg8 << 8) | (((signed as u16) & 0x0f) << 12));
    } else if (-32768..=32767).contains(&signed) {
        out.push(0x0013 | (reg8 << 8));
        out.push((signed as i16) as u16);
    } else if (val & 0xffff) == 0 {
        out.push(0x0015 | (reg8 << 8));
        out.push((val >> 16) as u16);
    } else {
        out.push(0x0014 | (reg8 << 8));
        out.push((val & 0xffff) as u16);
        out.push((val >> 16) as u16);
    }
}

fn emit_const64(reg8: u16, val: u64, out: &mut Vec<u16>) {
    let signed = val as i64;
    if (-32768..=32767).contains(&signed) {
        out.push(0x0016 | (reg8 << 8));
        out.push((signed as i16) as u16);
    } else if (-2_147_483_648..=2_147_483_647).contains(&signed) {
        let lo = signed as u32;
        out.push(0x0017 | (reg8 << 8));
        out.push((lo & 0xffff) as u16);
        out.push((lo >> 16) as u16);
    } else if (val & 0x0000_ffff_ffff_ffff) == 0 {
        out.push(0x0019 | (reg8 << 8));
        out.push((val >> 48) as u16);
    } else {
        out.push(0x0018 | (reg8 << 8));
        out.push((val & 0xffff) as u16);
        out.push(((val >> 16) & 0xffff) as u16);
        out.push(((val >> 32) & 0xffff) as u16);
        out.push(((val >> 48) & 0xffff) as u16);
    }
}

fn plan_block_const_binop_fusion(
    insns: &[r8x_ir::Stmt],
    val_def_count: &[u32],
    val_use_count: &[u32],
    alloc: &RegAllocResult,
) -> (Vec<bool>, Vec<Option<FusedBinLit>>, Vec<Option<u32>>) {
    let n = insns.len();
    let mut skip_const = vec![false; n];
    let mut fused_bin = vec![None; n];
    let mut carry_line = vec![None; n];
    let mut const_defs: FxHashMap<ValueId, (usize, i32)> = FxHashMap::default();

    for (idx, stmt) in insns.iter().enumerate() {
        match &stmt.insn {
            IrInsn::ConstInt { dst, value } => {
                let di = dst.0 as usize;
                if val_def_count.get(di).copied().unwrap_or(0) == 1
                    && val_use_count.get(di).copied().unwrap_or(0) == 1
                {
                    const_defs.insert(*dst, (idx, *value));
                }
            }
            IrInsn::Binary {
                dst,
                op,
                kind: PrimKind::Int,
                lhs,
                rhs,
            } if lhs != rhs => {
                let match_pair = if let Some(&(ci, cval)) = const_defs.get(rhs) {
                    Some((ci, true, cval, *lhs))
                } else {
                    const_defs
                        .get(lhs)
                        .map(|&(ci, cval)| (ci, false, cval, *rhs))
                };
                if let Some((ci, const_is_rhs, cval, other)) = match_pair
                    && let Some(fused) =
                        try_make_lit_bin(*op, const_is_rhs, cval, *dst, other, alloc)
                {
                    skip_const[ci] = true;
                    fused_bin[idx] = Some(fused);
                    carry_line[idx] = insns[ci].line;
                }
            }
            _ => {}
        }
    }

    (skip_const, fused_bin, carry_line)
}

fn try_make_lit_bin(
    op: BinOp,
    const_is_rhs: bool,
    const_val: i32,
    dst: ValueId,
    src: ValueId,
    alloc: &RegAllocResult,
) -> Option<FusedBinLit> {
    let d_raw = alloc.val_to_reg[dst.0 as usize];
    let s_raw = alloc.val_to_reg[src.0 as usize];

    if d_raw < 256 && s_raw < 256 {
        let lit8 = if const_is_rhs {
            match op {
                BinOp::Add => i8::try_from(const_val).ok().map(|v| (0xd8, v as i16)),
                BinOp::Sub => const_val
                    .checked_neg()
                    .and_then(|n| i8::try_from(n).ok())
                    .map(|v| (0xd8, v as i16)),
                BinOp::Mul => i8::try_from(const_val).ok().map(|v| (0xda, v as i16)),
                BinOp::Div => i8::try_from(const_val).ok().map(|v| (0xdb, v as i16)),
                BinOp::Rem => i8::try_from(const_val).ok().map(|v| (0xdc, v as i16)),
                BinOp::And => i8::try_from(const_val).ok().map(|v| (0xdd, v as i16)),
                BinOp::Or => i8::try_from(const_val).ok().map(|v| (0xde, v as i16)),
                BinOp::Xor => i8::try_from(const_val).ok().map(|v| (0xdf, v as i16)),
                BinOp::Shl => Some((0xe0, ((const_val & 0x1f) as i8) as i16)),
                BinOp::Shr => Some((0xe1, ((const_val & 0x1f) as i8) as i16)),
                BinOp::Ushr => Some((0xe2, ((const_val & 0x1f) as i8) as i16)),
            }
        } else {
            match op {
                BinOp::Add => i8::try_from(const_val).ok().map(|v| (0xd8, v as i16)),
                BinOp::Sub => i8::try_from(const_val).ok().map(|v| (0xd9, v as i16)),
                BinOp::Mul => i8::try_from(const_val).ok().map(|v| (0xda, v as i16)),
                BinOp::And => i8::try_from(const_val).ok().map(|v| (0xdd, v as i16)),
                BinOp::Or => i8::try_from(const_val).ok().map(|v| (0xde, v as i16)),
                BinOp::Xor => i8::try_from(const_val).ok().map(|v| (0xdf, v as i16)),
                _ => None,
            }
        };
        if let Some((opcode, imm)) = lit8 {
            return Some(FusedBinLit {
                opcode,
                is_lit8: true,
                dst,
                src,
                imm,
            });
        }
    }

    if d_raw < 16 && s_raw < 16 {
        let lit16 = if const_is_rhs {
            match op {
                BinOp::Add => i16::try_from(const_val).ok().map(|v| (0xd0, v)),
                BinOp::Sub => const_val
                    .checked_neg()
                    .and_then(|n| i16::try_from(n).ok())
                    .map(|v| (0xd0, v)),
                BinOp::Mul => i16::try_from(const_val).ok().map(|v| (0xd2, v)),
                BinOp::Div => i16::try_from(const_val).ok().map(|v| (0xd3, v)),
                BinOp::Rem => i16::try_from(const_val).ok().map(|v| (0xd4, v)),
                BinOp::And => i16::try_from(const_val).ok().map(|v| (0xd5, v)),
                BinOp::Or => i16::try_from(const_val).ok().map(|v| (0xd6, v)),
                BinOp::Xor => i16::try_from(const_val).ok().map(|v| (0xd7, v)),
                _ => None,
            }
        } else {
            match op {
                BinOp::Add => i16::try_from(const_val).ok().map(|v| (0xd0, v)),
                BinOp::Sub => i16::try_from(const_val).ok().map(|v| (0xd1, v)),
                BinOp::Mul => i16::try_from(const_val).ok().map(|v| (0xd2, v)),
                BinOp::And => i16::try_from(const_val).ok().map(|v| (0xd5, v)),
                BinOp::Or => i16::try_from(const_val).ok().map(|v| (0xd6, v)),
                BinOp::Xor => i16::try_from(const_val).ok().map(|v| (0xd7, v)),
                _ => None,
            }
        };
        if let Some((opcode, imm)) = lit16 {
            return Some(FusedBinLit {
                opcode,
                is_lit8: false,
                dst,
                src,
                imm,
            });
        }
    }

    None
}

fn emit_fused_bin_lit(fused: FusedBinLit, alloc: &RegAllocResult, out: &mut Vec<u16>) {
    let d_raw = alloc.val_to_reg[fused.dst.0 as usize];
    let s_raw = alloc.val_to_reg[fused.src.0 as usize];
    if fused.is_lit8 {
        out.push(fused.opcode | (d_raw << 8));
        out.push(s_raw | (((fused.imm as i8 as u8) as u16) << 8));
    } else {
        out.push(fused.opcode | (d_raw << 8) | (s_raw << 12));
        out.push(fused.imm as u16);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::regalloc::allocate_registers;
    use r8x_ir::{BasicBlock, IrType, Stmt};
    use r8x_symbols::KeepFlags;

    struct DummyResolver;
    impl DexIndexResolver for DummyResolver {
        fn intern_string(&mut self, _s: &str) -> u32 {
            0
        }
        fn intern_type(&mut self, _desc: &str) -> u16 {
            0
        }
        fn intern_proto(&mut self, _desc: &str) -> u16 {
            0
        }
        fn intern_field(&mut self, _owner_internal: &str, _name: &str, _desc: &str) -> u16 {
            0
        }
        fn intern_method(&mut self, _owner_internal: &str, _name: &str, _desc: &str) -> u16 {
            0
        }
        fn intern_method_handle(&mut self, _mh: &r8x_ir::MethodHandleRef) -> u16 {
            0
        }
    }

    #[test]
    fn emits_binop_2addr_and_fuses_const_int_to_lit8_and_lit16() {
        // Check:
        // - x = x + y -> add-int/2addr (0xb0)
        // - c1=1; z = x + c1 -> fused add-int/lit8 (0xd8) (no ConstInt emitted)
        // - c2=5; r = c2 - x -> fused rsub-int/lit8 (0xd9)
        // - c3=3; s = x << c3 -> fused shl-int/lit8 (0xe0)
        // - c4=1000; big = x + c4 -> fused add-int/lit16 (0xd0)
        let method = IrMethod {
            access_flags: 0x0009,
            name: "arith".to_owned(),
            descriptor: "(II)I".to_owned(),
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
                        insn: IrInsn::Param {
                            dst: ValueId(1),
                            slot_offset: 1,
                            ty: IrType::Int,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Binary {
                            dst: ValueId(0),
                            op: BinOp::Add,
                            kind: PrimKind::Int,
                            lhs: ValueId(0),
                            rhs: ValueId(1),
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::ConstInt {
                            dst: ValueId(2),
                            value: 1,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Binary {
                            dst: ValueId(3),
                            op: BinOp::Add,
                            kind: PrimKind::Int,
                            lhs: ValueId(0),
                            rhs: ValueId(2),
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::ConstInt {
                            dst: ValueId(4),
                            value: 5,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Binary {
                            dst: ValueId(5),
                            op: BinOp::Sub,
                            kind: PrimKind::Int,
                            lhs: ValueId(4),
                            rhs: ValueId(3),
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::ConstInt {
                            dst: ValueId(6),
                            value: 3,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Binary {
                            dst: ValueId(7),
                            op: BinOp::Shl,
                            kind: PrimKind::Int,
                            lhs: ValueId(5),
                            rhs: ValueId(6),
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::ConstInt {
                            dst: ValueId(8),
                            value: 1000,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Binary {
                            dst: ValueId(9),
                            op: BinOp::Add,
                            kind: PrimKind::Int,
                            lhs: ValueId(7),
                            rhs: ValueId(8),
                        },
                    },
                ],
                terminator: Terminator::Return(Some(ValueId(9)), None),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![IrType::Int; 10],
            ins_size: 2,
        };

        let alloc = allocate_registers(&method);
        let mut res = DummyResolver;
        let code = encode_method_code(&method, &alloc, &mut res).unwrap();

        let op0 = code.insns[0] & 0xff;
        assert_eq!(op0, 0xb0, "expected add-int/2addr, got 0x{op0:02x}");
        let op1 = code.insns[1] & 0xff;
        assert_eq!(op1, 0xd8, "expected fused add-int/lit8, got 0x{op1:02x}");
        let op2 = code.insns[3] & 0xff;
        assert_eq!(op2, 0xd9, "expected fused rsub-int/lit8, got 0x{op2:02x}");
        let op3 = code.insns[5] & 0xff;
        assert_eq!(op3, 0xe0, "expected fused shl-int/lit8, got 0x{op3:02x}");
        let op4 = code.insns[7] & 0xff;
        assert_eq!(op4, 0xd0, "expected fused add-int/lit16, got 0x{op4:02x}");
    }

    #[test]
    fn emits_partial_scratch_invoke35c_and_zero_move_contiguous_range() {
        // Method with low_scratch = 4, one high param at v20, one low local at v4 -> 35c moving ONLY v20 -> v0.
        // Plus a 6-arg call whose args are already contiguous v4..v9 -> zero-move invoke-range!
        let method = IrMethod {
            access_flags: 0x0009,
            name: "calls".to_owned(),
            descriptor: "(Ljava/lang/Object;)V".to_owned(),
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
                        insn: IrInsn::Invoke {
                            dst: None,
                            kind: DexInvokeKind::Static,
                            owner: "test/T".to_owned(),
                            name: "two".to_owned(),
                            descriptor: "(Ljava/lang/Object;Ljava/lang/Object;)V".to_owned(),
                            args: vec![ValueId(0), ValueId(1)],
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: None,
                            kind: DexInvokeKind::Static,
                            owner: "test/T".to_owned(),
                            name: "six".to_owned(),
                            descriptor: "(IIIIII)V".to_owned(),
                            args: (1..=6).map(ValueId).collect(),
                        },
                    },
                ],
                terminator: Terminator::Return(None, None),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![
                IrType::Ref("Ljava/lang/Object;".to_owned()),
                IrType::Int,
                IrType::Int,
                IrType::Int,
                IrType::Int,
                IrType::Int,
                IrType::Int,
            ],
            ins_size: 1,
        };
        let alloc = RegAllocResult {
            val_to_reg: vec![20, 4, 5, 6, 7, 8, 9],
            rpo_blocks: vec![BlockId(0)],
            registers_size: 21,
            ins_size: 1,
            outs_size: 6,
            low_scratch: 4,
            range_base: 10,
            param_entry_moves: Vec::new(),
        };
        let mut res = DummyResolver;
        let code = encode_method_code(&method, &alloc, &mut res).unwrap();

        // Expected:
        // 0..2: move-object/from16 v0, v20 (0x0008, 20) -- ONLY 1 move!
        // 2..5: invoke-static {v0, v4} (0x2071, m_idx, 0x0040)
        // 5..8: invoke-static/range {v4..v9} (0x0677, m_idx, 4) -- ZERO moves!
        // 8..9: return-void (0x000e)
        assert_eq!(code.insns[0], 0x0008);
        assert_eq!(code.insns[1], 20);
        assert_eq!(code.insns[2], 0x2071);
        assert_eq!(code.insns[4], 0x0040);
        assert_eq!(code.insns[5], 0x0677);
        assert_eq!(code.insns[7], 4);
        assert_eq!(code.insns[8], 0x000e);
        assert_eq!(code.insns.len(), 9);
    }

    #[test]
    fn inverts_branch_to_fallthrough_true_and_uses_short_goto() {
        // RPO: BB0 -> BB1 -> BB2 -> BB3
        // BB0: IfZero(Eq, true=BB1, false=BB2) -> inverted to IfZero(Ne, target=BB2) + fallthrough to BB1 (0 goto)!
        // BB1: returns 1
        // BB2: IfZero(Eq, true=BB0, false=BB1) with BB3 next in RPO -> cannot fallthrough, emits short 1-unit goto (0x28)!
        let method = IrMethod {
            access_flags: 0x0009,
            name: "branches".to_owned(),
            descriptor: "(I)I".to_owned(),
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            mapped_lines: Vec::new(),
            blocks: vec![
                BasicBlock {
                    id: BlockId(0),
                    insns: vec![Stmt {
                        line: None,
                        insn: IrInsn::Param {
                            dst: ValueId(0),
                            slot_offset: 0,
                            ty: IrType::Int,
                        },
                    }],
                    terminator: Terminator::IfZero {
                        cond: CmpCond::Eq,
                        value: ValueId(0),
                        is_ref: false,
                        true_bb: BlockId(1),
                        false_bb: BlockId(2),
                        line: None,
                    },
                    catch_handlers: Vec::new(),
                },
                BasicBlock {
                    id: BlockId(1),
                    insns: vec![Stmt {
                        line: None,
                        insn: IrInsn::ConstInt {
                            dst: ValueId(1),
                            value: 1,
                        },
                    }],
                    terminator: Terminator::Return(Some(ValueId(1)), None),
                    catch_handlers: Vec::new(),
                },
                BasicBlock {
                    id: BlockId(2),
                    insns: Vec::new(),
                    terminator: Terminator::IfZero {
                        cond: CmpCond::Eq,
                        value: ValueId(0),
                        is_ref: false,
                        true_bb: BlockId(0),
                        false_bb: BlockId(1),
                        line: None,
                    },
                    catch_handlers: Vec::new(),
                },
                BasicBlock {
                    id: BlockId(3),
                    insns: vec![Stmt {
                        line: None,
                        insn: IrInsn::ConstInt {
                            dst: ValueId(2),
                            value: 2,
                        },
                    }],
                    terminator: Terminator::Return(Some(ValueId(2)), None),
                    catch_handlers: Vec::new(),
                },
            ],
            value_types: vec![IrType::Int; 3],
            ins_size: 1,
        };

        let alloc = RegAllocResult {
            val_to_reg: vec![2, 0, 1],
            rpo_blocks: vec![BlockId(0), BlockId(1), BlockId(2), BlockId(3)],
            registers_size: 3,
            ins_size: 1,
            outs_size: 0,
            low_scratch: 0,
            range_base: 2,
            param_entry_moves: Vec::new(),
        };
        let mut res = DummyResolver;
        let code = encode_method_code(&method, &alloc, &mut res).unwrap();

        // BB0: if-nez v2 -> BB2 (no trailing goto!)
        assert_eq!(code.insns[0] & 0xff, 0x39);
        assert_eq!(
            code.insns[2] & 0xff,
            0x12,
            "BB1 const/4 must immediately follow inverted if-nez"
        );
        // BB2: if-eqz -> BB0 + short 1-unit goto (0x28) -> BB1
        assert!(
            code.insns.iter().skip(4).any(|&u| (u & 0xff) == 0x28),
            "expected short 1-unit goto (0x28) for non-fallthrough false_bb in {:?}",
            code.insns
        );
    }

    #[test]
    fn materializes_single_use_consts_directly_into_invoke_range_without_moves() {
        // 6-arg call with non-contiguous regs where 4 single-use constants (int, null, string, long)
        // plus 2 params are passed to invoke-range -> constants materialize directly into range_base slots!
        let method = IrMethod {
            access_flags: 0x0009,
            name: "rangeConsts".to_owned(),
            descriptor: "(ILjava/lang/Object;)V".to_owned(),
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
                        insn: IrInsn::Param {
                            dst: ValueId(1),
                            slot_offset: 1,
                            ty: IrType::Ref("Ljava/lang/Object;".to_owned()),
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::ConstInt {
                            dst: ValueId(2),
                            value: 7,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::ConstNull { dst: ValueId(3) },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::ConstString {
                            dst: ValueId(4),
                            value: "hi".to_owned(),
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::ConstLong {
                            dst: ValueId(5),
                            value: 123,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: None,
                            kind: DexInvokeKind::Static,
                            owner: "test/T".to_owned(),
                            name: "many".to_owned(),
                            descriptor: "(ILjava/lang/Object;ILjava/lang/Object;Ljava/lang/String;J)V"
                                .to_owned(),
                            args: vec![
                                ValueId(0),
                                ValueId(2),
                                ValueId(3),
                                ValueId(4),
                                ValueId(5),
                                ValueId(1),
                            ],
                        },
                    },
                ],
                terminator: Terminator::Return(None, None),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![
                IrType::Int,
                IrType::Ref("Ljava/lang/Object;".to_owned()),
                IrType::Int,
                IrType::Null,
                IrType::Ref("Ljava/lang/String;".to_owned()),
                IrType::Long,
            ],
            ins_size: 2,
        };

        let alloc = RegAllocResult {
            val_to_reg: vec![20, 21, 4, 5, 6, 8],
            rpo_blocks: vec![BlockId(0)],
            registers_size: 22,
            ins_size: 2,
            outs_size: 7,
            low_scratch: 4,
            range_base: 13,
            param_entry_moves: Vec::new(),
        };
        let mut res = DummyResolver;
        let code = encode_method_code(&method, &alloc, &mut res).unwrap();

        // Count move opcodes (only the 2 params at v20/v21 should move; the 4 constants emit directly into v14..v18!).
        let move_count = code
            .insns
            .iter()
            .filter(|&&u| matches!(u & 0xff, 0x01..=0x09))
            .count();
        assert_eq!(move_count, 2, "expected only 2 param moves into range_base, got {move_count}: {:?}", code.insns);
        assert!(code.insns.iter().any(|&u| (u & 0xff) == 0x77)); // invoke-static/range
    }

    #[test]
    fn emits_param_promotion_prologue_and_shifts_branch_and_line_offsets() {
        let method = IrMethod {
            access_flags: 0x0009,
            name: "promo".to_owned(),
            descriptor: "(I)I".to_owned(),
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            mapped_lines: Vec::new(),
            blocks: vec![
                BasicBlock {
                    id: BlockId(0),
                    insns: vec![Stmt {
                        line: Some(12),
                        insn: IrInsn::Param {
                            dst: ValueId(0),
                            slot_offset: 0,
                            ty: IrType::Int,
                        },
                    }],
                    terminator: Terminator::IfZero {
                        cond: CmpCond::Eq,
                        value: ValueId(0),
                        is_ref: false,
                        true_bb: BlockId(1),
                        false_bb: BlockId(2),
                        line: Some(12),
                    },
                    catch_handlers: Vec::new(),
                },
                BasicBlock {
                    id: BlockId(1),
                    insns: Vec::new(),
                    terminator: Terminator::Return(Some(ValueId(0)), None),
                    catch_handlers: Vec::new(),
                },
                BasicBlock {
                    id: BlockId(2),
                    insns: vec![Stmt {
                        line: Some(15),
                        insn: IrInsn::ConstInt {
                            dst: ValueId(1),
                            value: 1,
                        },
                    }],
                    terminator: Terminator::Return(Some(ValueId(1)), None),
                    catch_handlers: Vec::new(),
                },
            ],
            value_types: vec![IrType::Int, IrType::Int],
            ins_size: 1,
        };

        let alloc = RegAllocResult {
            val_to_reg: vec![4, 5],
            rpo_blocks: vec![BlockId(0), BlockId(1), BlockId(2)],
            registers_size: 21,
            ins_size: 1,
            outs_size: 0,
            low_scratch: 4,
            range_base: 20,
            param_entry_moves: vec![(4, 20, RegKind::Prim32)],
        };
        let mut res = DummyResolver;
        let code = encode_method_code(&method, &alloc, &mut res).unwrap();

        // 0..2: move/from16 v4, v20 (0x0402, 20)
        // 2..4: if-nez v4, +1 (0x0439, ...) -> branch target delta still relative to 2, pointing at BB2!
        assert_eq!(code.insns[0], 0x0402);
        assert_eq!(code.insns[1], 20);
        assert_eq!(code.insns[2] & 0xff, 0x39);
        assert_eq!(code.debug_entries[0], (2, 12));
    }

    #[test]
    fn emits_zero_move_contiguous_range_for_1_and_2_high_args() {
        let method = IrMethod {
            access_flags: 0x0009,
            name: "highRange".to_owned(),
            descriptor: "(Ljava/lang/Object;I)V".to_owned(),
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
                        insn: IrInsn::Invoke {
                            dst: None,
                            kind: DexInvokeKind::Interface,
                            owner: "test/I".to_owned(),
                            name: "one".to_owned(),
                            descriptor: "()V".to_owned(),
                            args: vec![ValueId(0)],
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: None,
                            kind: DexInvokeKind::Virtual,
                            owner: "test/O".to_owned(),
                            name: "two".to_owned(),
                            descriptor: "(I)V".to_owned(),
                            args: vec![ValueId(0), ValueId(1)],
                        },
                    },
                ],
                terminator: Terminator::Return(None, None),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![IrType::Ref("Ljava/lang/Object;".to_owned()), IrType::Int],
            ins_size: 2,
        };
        let alloc = RegAllocResult {
            val_to_reg: vec![238, 239],
            rpo_blocks: vec![BlockId(0)],
            registers_size: 240,
            ins_size: 2,
            outs_size: 2,
            low_scratch: 4,
            range_base: 10,
            param_entry_moves: Vec::new(),
        };
        let mut res = DummyResolver;
        let code = encode_method_code(&method, &alloc, &mut res).unwrap();

        // 0..3: invoke-interface/range {v238..v238} (0x0178, m_idx, 238)
        // 3..6: invoke-virtual/range   {v238..v239} (0x0274, m_idx, 238)
        // 6..7: return-void (0x000e)
        assert_eq!(code.insns[0], 0x0178);
        assert_eq!(code.insns[2], 238);
        assert_eq!(code.insns[3], 0x0274);
        assert_eq!(code.insns[5], 238);
        assert_eq!(code.insns[6], 0x000e);
        assert_eq!(code.insns.len(), 7);
    }

    #[test]
    fn emits_filled_new_array_for_int_string_and_object_arrays_and_guards_soundness() {
        // `[Ljava/lang/String;` with ("a", null) in distinct low regs -> emits filled-new-array (0x24) + move-result-object (0x0c).
        let str_method = IrMethod {
            access_flags: 0x0009,
            name: "makeStrs".to_owned(),
            descriptor: "(Ljava/lang/String;)[Ljava/lang/String;".to_owned(),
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
                        line: Some(42),
                        insn: IrInsn::ConstInt {
                            dst: ValueId(1),
                            value: 2,
                        },
                    },
                    Stmt {
                        line: Some(42),
                        insn: IrInsn::NewArray {
                            dst: ValueId(2),
                            len: ValueId(1),
                            array_desc: "[Ljava/lang/String;".to_owned(),
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::ConstInt {
                            dst: ValueId(3),
                            value: 0,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::ArrayPut {
                            src: ValueId(0),
                            array: ValueId(2),
                            index: ValueId(3),
                            elem_kind: ArrayElemKind::Object,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::ConstInt {
                            dst: ValueId(4),
                            value: 1,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::ConstNull { dst: ValueId(5) },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::ArrayPut {
                            src: ValueId(5),
                            array: ValueId(2),
                            index: ValueId(4),
                            elem_kind: ArrayElemKind::Object,
                        },
                    },
                ],
                terminator: Terminator::Return(Some(ValueId(2)), None),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![
                IrType::Ref("Ljava/lang/String;".to_owned()),
                IrType::Int,
                IrType::Ref("[Ljava/lang/String;".to_owned()),
                IrType::Int,
                IrType::Int,
                IrType::Null,
            ],
            ins_size: 1,
        };
        let alloc = RegAllocResult {
            val_to_reg: vec![4, 1, 2, 1, 1, 3],
            rpo_blocks: vec![BlockId(0)],
            registers_size: 5,
            ins_size: 1,
            outs_size: 0,
            low_scratch: 4,
            range_base: 4,
            param_entry_moves: Vec::new(),
        };
        let mut res = DummyResolver;
        let code = encode_method_code(&str_method, &alloc, &mut res).unwrap();
        // const/4 v3, 0 (1) + filled-new-array {v4, v3} (3) + move-result-object v2 (1) + return-object v2 (1)
        assert!(
            code.insns.iter().any(|&u| (u & 0xff) == 0x24),
            "expected filled-new-array (0x24), got {:?}",
            code.insns
        );
        assert!(
            !code.insns.iter().any(|&u| (u & 0xff) == 0x23),
            "did not expect new-array (0x23), got {:?}",
            code.insns
        );

        // Guard: incompatible static element type (`Object` stored into `[Ljava/lang/String;`) must NOT use filled-new-array.
        let mut bad_elem_method = str_method.clone();
        bad_elem_method.value_types[0] = IrType::Ref("Ljava/lang/Object;".to_owned());
        let code_bad = encode_method_code(&bad_elem_method, &alloc, &mut res).unwrap();
        assert!(
            !code_bad.insns.iter().any(|&u| (u & 0xff) == 0x24),
            "incompatible element type must stay new-array + aput"
        );

        // Guard: `[Ljava/lang/Object;` accepts any Ref elements (e.g. String).
        let mut obj_arr_method = str_method.clone();
        if let IrInsn::NewArray {
            ref mut array_desc, ..
        } = obj_arr_method.blocks[0].insns[2].insn
        {
            *array_desc = "[Ljava/lang/Object;".to_owned();
        }
        obj_arr_method.value_types[2] = IrType::Ref("[Ljava/lang/Object;".to_owned());
        let code_obj = encode_method_code(&obj_arr_method, &alloc, &mut res).unwrap();
        assert!(code_obj.insns.iter().any(|&u| (u & 0xff) == 0x24));

        // Guard: if a kept instruction clobbers an earlier element register (regalloc reuse), must fall back.
        let clobber_alloc = RegAllocResult {
            val_to_reg: vec![3, 1, 2, 1, 1, 3], // elem1 (`ValueId(5)`) overwrites elem0 (`ValueId(0)`) at v3!
            ..alloc.clone()
        };
        let mut clobber_method = str_method;
        clobber_method.blocks[0].insns[0] = Stmt {
            line: None,
            insn: IrInsn::ConstString {
                dst: ValueId(0),
                value: "first".to_owned(),
            },
        };
        clobber_method.blocks[0].insns.insert(
            0,
            Stmt {
                line: None,
                insn: IrInsn::Param {
                    dst: ValueId(6),
                    slot_offset: 0,
                    ty: IrType::Ref("Ljava/lang/String;".to_owned()),
                },
            },
        );
        clobber_method.value_types.push(IrType::Int);
        // Move ConstString v0 AFTER NewArray so regalloc reuse of v3 by ConstNull clobbers v0 before put_last!
        let cs = clobber_method.blocks[0].insns.remove(1);
        clobber_method.blocks[0].insns.insert(3, cs);
        let clobber_alloc = RegAllocResult {
            val_to_reg: vec![3, 1, 2, 1, 1, 3, 4],
            ..clobber_alloc
        };
        let code_clobber = encode_method_code(&clobber_method, &clobber_alloc, &mut res).unwrap();
        assert!(
            !code_clobber.insns.iter().any(|&u| (u & 0xff) == 0x24),
            "clobbered element register must decline filled-new-array"
        );
    }

    #[test]
    fn emits_fill_array_data_and_aligned_payloads_with_relative_offsets() {
        // Odd-sized `byte[5]` (7-unit payload) followed by `int[4]` and `long[3]`:
        // verifies `fill-array-data` (0x26), 4-byte payload alignment, `0x0300` payloads, and patched offsets.
        let method = IrMethod {
            access_flags: 0x0009,
            name: "arrays".to_owned(),
            descriptor: "()[J".to_owned(),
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
                    // byte[5] = {1, -2, 3, 4, 5}
                    Stmt { line: None, insn: IrInsn::ConstInt { dst: ValueId(0), value: 5 } },
                    Stmt { line: None, insn: IrInsn::NewArray { dst: ValueId(1), len: ValueId(0), array_desc: "[B".to_owned() } },
                    Stmt { line: None, insn: IrInsn::ConstInt { dst: ValueId(2), value: 0 } },
                    Stmt { line: None, insn: IrInsn::ConstInt { dst: ValueId(3), value: 1 } },
                    Stmt { line: None, insn: IrInsn::ArrayPut { src: ValueId(3), array: ValueId(1), index: ValueId(2), elem_kind: ArrayElemKind::Byte } },
                    Stmt { line: None, insn: IrInsn::ConstInt { dst: ValueId(4), value: 1 } },
                    Stmt { line: None, insn: IrInsn::ConstInt { dst: ValueId(5), value: -2 } },
                    Stmt { line: None, insn: IrInsn::ArrayPut { src: ValueId(5), array: ValueId(1), index: ValueId(4), elem_kind: ArrayElemKind::Byte } },
                    Stmt { line: None, insn: IrInsn::ConstInt { dst: ValueId(6), value: 2 } },
                    Stmt { line: None, insn: IrInsn::ConstInt { dst: ValueId(7), value: 3 } },
                    Stmt { line: None, insn: IrInsn::ArrayPut { src: ValueId(7), array: ValueId(1), index: ValueId(6), elem_kind: ArrayElemKind::Byte } },
                    Stmt { line: None, insn: IrInsn::ConstInt { dst: ValueId(8), value: 3 } },
                    Stmt { line: None, insn: IrInsn::ConstInt { dst: ValueId(9), value: 4 } },
                    Stmt { line: None, insn: IrInsn::ArrayPut { src: ValueId(9), array: ValueId(1), index: ValueId(8), elem_kind: ArrayElemKind::Byte } },
                    Stmt { line: None, insn: IrInsn::ConstInt { dst: ValueId(10), value: 4 } },
                    Stmt { line: None, insn: IrInsn::ConstInt { dst: ValueId(11), value: 5 } },
                    Stmt { line: None, insn: IrInsn::ArrayPut { src: ValueId(11), array: ValueId(1), index: ValueId(10), elem_kind: ArrayElemKind::Byte } },
                    // long[3] = {10, 20, 30}
                    Stmt { line: None, insn: IrInsn::ConstInt { dst: ValueId(12), value: 3 } },
                    Stmt { line: None, insn: IrInsn::NewArray { dst: ValueId(13), len: ValueId(12), array_desc: "[J".to_owned() } },
                    Stmt { line: None, insn: IrInsn::ConstInt { dst: ValueId(14), value: 0 } },
                    Stmt { line: None, insn: IrInsn::ConstLong { dst: ValueId(15), value: 10 } },
                    Stmt { line: None, insn: IrInsn::ArrayPut { src: ValueId(15), array: ValueId(13), index: ValueId(14), elem_kind: ArrayElemKind::Long } },
                    Stmt { line: None, insn: IrInsn::ConstInt { dst: ValueId(16), value: 1 } },
                    Stmt { line: None, insn: IrInsn::ConstLong { dst: ValueId(17), value: 20 } },
                    Stmt { line: None, insn: IrInsn::ArrayPut { src: ValueId(17), array: ValueId(13), index: ValueId(16), elem_kind: ArrayElemKind::Long } },
                    Stmt { line: None, insn: IrInsn::ConstInt { dst: ValueId(18), value: 2 } },
                    Stmt { line: None, insn: IrInsn::ConstLong { dst: ValueId(19), value: 30 } },
                    Stmt { line: None, insn: IrInsn::ArrayPut { src: ValueId(19), array: ValueId(13), index: ValueId(18), elem_kind: ArrayElemKind::Long } },
                ],
                terminator: Terminator::Return(Some(ValueId(13)), None),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![
                IrType::Int, IrType::Ref("[B".to_owned()),
                IrType::Int, IrType::Int, IrType::Int, IrType::Int, IrType::Int, IrType::Int, IrType::Int, IrType::Int, IrType::Int, IrType::Int,
                IrType::Int, IrType::Ref("[J".to_owned()),
                IrType::Int, IrType::Long, IrType::Int, IrType::Long, IrType::Int, IrType::Long,
            ],
            ins_size: 0,
        };

        let alloc = allocate_registers(&method);
        let mut res = DummyResolver;
        let code = encode_method_code(&method, &alloc, &mut res).unwrap();

        let fill_pcs: Vec<usize> = code
            .insns
            .iter()
            .enumerate()
            .filter_map(|(i, &u)| ((u & 0xff) == 0x26).then_some(i))
            .collect();
        assert_eq!(fill_pcs.len(), 2, "expected 2 fill-array-data ops, got {:?}", code.insns);
        assert!(
            !code.insns.iter().any(|&u| matches!(u & 0xff, 0x4b..=0x51)),
            "expected all ArrayPut ops eliminated, got {:?}",
            code.insns
        );

        for (expect_ew, expect_cnt, &pc) in [(1u16, 5u16, &fill_pcs[0]), (8u16, 3u16, &fill_pcs[1])] {
            let rel = (u32::from(code.insns[pc + 1]) | (u32::from(code.insns[pc + 2]) << 16)) as i32;
            let payload_pc = (pc as i32 + rel) as usize;
            assert_eq!(payload_pc % 2, 0, "payload at {payload_pc} must be 4-byte aligned (even unit offset)");
            assert_eq!(code.insns[payload_pc], 0x0300);
            assert_eq!(code.insns[payload_pc + 1], expect_ew);
            assert_eq!(code.insns[payload_pc + 2], expect_cnt);
        }
    }

    #[test]
    fn collapses_trivial_goto_chains_and_folds_single_unit_return() {
        // BB0: if p0 == 0 -> BB1 (empty Copy -> Goto BB3) else BB2
        // BB3: empty Copy -> Goto BB5 (`return v2`)
        // BB2: if p1 == 0 -> BB4 (`const 7 -> Goto BB5`) else BB6 (`const 8 -> Goto BB5`)
        // Layout: [BB0, BB2, BB4, BB1, BB3, BB6, BB5]
        // Step 1 removes BB1 & BB3 and rewrites BB0 true_bb -> BB5 directly.
        // Step 2 sees BB4 -> Goto(BB5) is non-fallthrough (followed by BB6) and folds `return v2`,
        // while BB6 falls through to BB5 -> ZERO gotos and 2 `return` ops!
        let method = IrMethod {
            access_flags: 0x0009,
            name: "collapseGotoAndRet".to_owned(),
            descriptor: "(II)I".to_owned(),
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            mapped_lines: Vec::new(),
            blocks: vec![
                BasicBlock {
                    id: BlockId(0),
                    insns: vec![
                        Stmt {
                            line: Some(10),
                            insn: IrInsn::Param {
                                dst: ValueId(0),
                                slot_offset: 0,
                                ty: IrType::Int,
                            },
                        },
                        Stmt {
                            line: Some(10),
                            insn: IrInsn::Param {
                                dst: ValueId(1),
                                slot_offset: 1,
                                ty: IrType::Int,
                            },
                        },
                    ],
                    terminator: Terminator::IfZero {
                        cond: CmpCond::Eq,
                        value: ValueId(0),
                        is_ref: false,
                        true_bb: BlockId(1),
                        false_bb: BlockId(2),
                        line: Some(11),
                    },
                    catch_handlers: Vec::new(),
                },
                BasicBlock {
                    id: BlockId(1),
                    insns: vec![Stmt {
                        line: None,
                        insn: IrInsn::Copy {
                            dst: ValueId(2),
                            src: ValueId(1),
                            kind: RegKind::Prim32,
                        },
                    }],
                    terminator: Terminator::Goto(BlockId(3)),
                    catch_handlers: Vec::new(),
                },
                BasicBlock {
                    id: BlockId(2),
                    insns: Vec::new(),
                    terminator: Terminator::IfZero {
                        cond: CmpCond::Eq,
                        value: ValueId(1),
                        is_ref: false,
                        true_bb: BlockId(4),
                        false_bb: BlockId(6),
                        line: Some(12),
                    },
                    catch_handlers: Vec::new(),
                },
                BasicBlock {
                    id: BlockId(3),
                    insns: vec![Stmt {
                        line: None,
                        insn: IrInsn::Copy {
                            dst: ValueId(2),
                            src: ValueId(1),
                            kind: RegKind::Prim32,
                        },
                    }],
                    terminator: Terminator::Goto(BlockId(5)),
                    catch_handlers: Vec::new(),
                },
                BasicBlock {
                    id: BlockId(4),
                    insns: vec![Stmt {
                        line: Some(13),
                        insn: IrInsn::ConstInt {
                            dst: ValueId(2),
                            value: 7,
                        },
                    }],
                    terminator: Terminator::Goto(BlockId(5)),
                    catch_handlers: Vec::new(),
                },
                BasicBlock {
                    id: BlockId(5),
                    insns: Vec::new(),
                    terminator: Terminator::Return(Some(ValueId(2)), Some(15)),
                    catch_handlers: Vec::new(),
                },
                BasicBlock {
                    id: BlockId(6),
                    insns: vec![Stmt {
                        line: Some(14),
                        insn: IrInsn::ConstInt {
                            dst: ValueId(2),
                            value: 6,
                        },
                    }],
                    terminator: Terminator::Goto(BlockId(5)),
                    catch_handlers: Vec::new(),
                },
            ],
            value_types: vec![IrType::Int, IrType::Int, IrType::Int],
            ins_size: 2,
        };

        let alloc = RegAllocResult {
            val_to_reg: vec![1, 2, 2],
            rpo_blocks: vec![
                BlockId(0),
                BlockId(2),
                BlockId(4),
                BlockId(1),
                BlockId(3),
                BlockId(6),
                BlockId(5),
            ],
            registers_size: 3,
            ins_size: 2,
            outs_size: 0,
            low_scratch: 0,
            range_base: 1,
            param_entry_moves: Vec::new(),
        };
        let mut res = DummyResolver;
        let code = encode_method_code(&method, &alloc, &mut res).unwrap();

        let has_any_goto = code
            .insns
            .iter()
            .any(|&u| matches!(u & 0xff, 0x28 | 0x29 | 0x2a));
        assert!(
            !has_any_goto,
            "expected trivial gotos collapsed and non-fallthrough goto->return folded, got {:?}",
            code.insns
        );
        let ret_count = code.insns.iter().filter(|&&u| (u & 0xff) == 0x0f).count();
        assert_eq!(ret_count, 2, "expected BB4 folded return + BB5 return");
    }

    #[test]
    fn switch_fallthrough_to_default_emits_zero_trailing_goto() {
        let method = IrMethod {
            access_flags: 0x0009,
            name: "swFall".to_owned(),
            descriptor: "(I)I".to_owned(),
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            mapped_lines: Vec::new(),
            blocks: vec![
                BasicBlock {
                    id: BlockId(0),
                    insns: vec![Stmt {
                        line: None,
                        insn: IrInsn::Param {
                            dst: ValueId(0),
                            slot_offset: 0,
                            ty: IrType::Int,
                        },
                    }],
                    terminator: Terminator::Switch {
                        value: ValueId(0),
                        cases: vec![(1, BlockId(2)), (2, BlockId(3))],
                        default_bb: BlockId(1),
                        line: None,
                    },
                    catch_handlers: Vec::new(),
                },
                BasicBlock {
                    id: BlockId(1),
                    insns: vec![Stmt {
                        line: None,
                        insn: IrInsn::ConstInt {
                            dst: ValueId(1),
                            value: -1,
                        },
                    }],
                    terminator: Terminator::Return(Some(ValueId(1)), None),
                    catch_handlers: Vec::new(),
                },
                BasicBlock {
                    id: BlockId(2),
                    insns: vec![Stmt {
                        line: None,
                        insn: IrInsn::ConstInt {
                            dst: ValueId(1),
                            value: 10,
                        },
                    }],
                    terminator: Terminator::Return(Some(ValueId(1)), None),
                    catch_handlers: Vec::new(),
                },
                BasicBlock {
                    id: BlockId(3),
                    insns: vec![Stmt {
                        line: None,
                        insn: IrInsn::ConstInt {
                            dst: ValueId(1),
                            value: 20,
                        },
                    }],
                    terminator: Terminator::Return(Some(ValueId(1)), None),
                    catch_handlers: Vec::new(),
                },
            ],
            value_types: vec![IrType::Int, IrType::Int],
            ins_size: 1,
        };

        let alloc = crate::regalloc::allocate_registers(&method);
        assert_eq!(alloc.rpo_blocks.get(1), Some(&BlockId(1)));
        let mut res = DummyResolver;
        let code = encode_method_code(&method, &alloc, &mut res).unwrap();
        assert_eq!(code.insns[0] & 0xff, 0x2b); // packed-switch (3 units)
        assert_eq!(
            code.insns[3] & 0xff,
            0x12, // const/4 v0, #-1 (default_bb placed immediately after switch!)
            "default_bb must immediately follow packed-switch without goto, got {:?}",
            code.insns
        );
    }

    #[test]
    fn splits_huge_protected_block_over_65k_units_into_multiple_tries() {
        // Construct a single protected block exceeding 65,535 Dalvik code units using ConstLong
        // (5 units each: 14,000 * 5 = 70,000 units) + a throwing instruction.
        let n_consts = 14_000u32;
        let mut insns = Vec::with_capacity(n_consts as usize + 2);
        let mut value_types = vec![IrType::Long, IrType::Ref("Ljava/lang/Throwable;".to_owned())];
        for _ in 0..n_consts {
            insns.push(Stmt {
                line: None,
                insn: IrInsn::ConstLong {
                    dst: ValueId(0),
                    value: 0x0123_4567_89ab_cdefu64 as i64,
                },
            });
        }
        insns.push(Stmt {
            line: None,
            insn: IrInsn::Invoke {
                dst: None,
                kind: DexInvokeKind::Static,
                owner: "p/Foo".to_owned(),
                name: "bar".to_owned(),
                descriptor: "()V".to_owned(),
                args: Vec::new(),
            },
        });
        let method = IrMethod {
            access_flags: 0x0009,
            name: "huge".to_owned(),
            descriptor: "()V".to_owned(),
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            mapped_lines: Vec::new(),
            blocks: vec![
                BasicBlock {
                    id: BlockId(0),
                    insns,
                    terminator: Terminator::Return(None, None),
                    catch_handlers: vec![r8x_ir::CatchHandler {
                        catch_type: Some("java/lang/RuntimeException".to_owned()),
                        target_bb: BlockId(1),
                    }],
                },
                BasicBlock {
                    id: BlockId(1),
                    insns: vec![Stmt {
                        line: None,
                        insn: IrInsn::MoveException {
                            dst: ValueId(1),
                            ty: IrType::Ref("Ljava/lang/Throwable;".to_owned()),
                        },
                    }],
                    terminator: Terminator::Return(None, None),
                    catch_handlers: Vec::new(),
                },
            ],
            value_types: std::mem::take(&mut value_types),
            ins_size: 0,
        };
        let alloc = allocate_registers(&method);
        let mut res = DummyResolver;
        let code = encode_method_code(&method, &alloc, &mut res).unwrap();
        assert!(code.insns.len() > usize::from(u16::MAX));
        assert!(
            code.tries.len() >= 2,
            "expected >= 2 split try_items, got {}",
            code.tries.len()
        );
        let covered: u32 = code.tries.iter().map(|t| u32::from(t.insn_count)).sum();
        assert!(covered > u32::from(u16::MAX), "covered units {covered} truncated");
        for w in code.tries.windows(2) {
            assert_eq!(w[0].start_addr + u32::from(w[0].insn_count), w[1].start_addr);
        }
    }

    #[test]
    fn emits_invoke_polymorphic_const_mh_mt_and_const_class_try_item() {
        let method = IrMethod {
            access_flags: 0x0009,
            name: "poly".to_owned(),
            descriptor: "(Ljava/lang/invoke/MethodHandle;Ljava/lang/Object;)I".to_owned(),
            exceptions: Vec::new(),
            signature: None,
            annotations: Vec::new(),
            annotation_default: None,
            parameter_annotations: Vec::new(),
            keep_flags: KeepFlags::REACHABLE,
            mapped_lines: Vec::new(),
            blocks: vec![
                BasicBlock {
                    id: BlockId(0),
                    insns: vec![
                        Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(0),
                                slot_offset: 0,
                                ty: IrType::Ref("Ljava/lang/invoke/MethodHandle;".to_owned()),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Param {
                                dst: ValueId(1),
                                slot_offset: 1,
                                ty: IrType::Ref("Ljava/lang/Object;".to_owned()),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::ConstMethodType {
                                dst: ValueId(2),
                                descriptor: "(II)I".to_owned(),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::ConstMethodHandle {
                                dst: ValueId(3),
                                handle: r8x_ir::MethodHandleRef {
                                    kind: r8x_ir::MethodHandleKind::InvokeStatic,
                                    owner: "p/Foo".to_owned(),
                                    name: "add".to_owned(),
                                    descriptor: "(II)I".to_owned(),
                                    is_interface: false,
                                },
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: Some(ValueId(4)),
                                kind: DexInvokeKind::Polymorphic,
                                owner: "java/lang/invoke/MethodHandle".to_owned(),
                                name: "invokeExact".to_owned(),
                                descriptor: "(I)I".to_owned(),
                                args: vec![ValueId(0), ValueId(4)],
                            },
                        },
                    ],
                    terminator: Terminator::Goto(BlockId(1)),
                    catch_handlers: Vec::new(),
                },
                BasicBlock {
                    id: BlockId(1),
                    insns: vec![
                        Stmt {
                            line: None,
                            insn: IrInsn::ConstClass {
                                dst: ValueId(5),
                                descriptor: "Lext/Optional;".to_owned(),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::InstanceOf {
                                dst: ValueId(6),
                                value: ValueId(1),
                                type_desc: "Lext/Optional;".to_owned(),
                            },
                        },
                    ],
                    terminator: Terminator::Return(Some(ValueId(6)), None),
                    catch_handlers: vec![r8x_ir::CatchHandler {
                        catch_type: Some("java/lang/NoClassDefFoundError".to_owned()),
                        target_bb: BlockId(2),
                    }],
                },
                BasicBlock {
                    id: BlockId(2),
                    insns: vec![
                        Stmt {
                            line: None,
                            insn: IrInsn::MoveException {
                                dst: ValueId(7),
                                ty: IrType::Ref("Ljava/lang/Throwable;".to_owned()),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::ConstInt {
                                dst: ValueId(6),
                                value: 77,
                            },
                        },
                    ],
                    terminator: Terminator::Return(Some(ValueId(6)), None),
                    catch_handlers: Vec::new(),
                },
            ],
            value_types: vec![
                IrType::Ref("Ljava/lang/invoke/MethodHandle;".to_owned()),
                IrType::Ref("Ljava/lang/Object;".to_owned()),
                IrType::Ref("Ljava/lang/invoke/MethodType;".to_owned()),
                IrType::Ref("Ljava/lang/invoke/MethodHandle;".to_owned()),
                IrType::Int,
                IrType::Ref("Ljava/lang/Class;".to_owned()),
                IrType::Int,
                IrType::Ref("Ljava/lang/Throwable;".to_owned()),
            ],
            ins_size: 2,
        };
        let alloc = allocate_registers(&method);
        let mut res = DummyResolver;
        let code = encode_method_code(&method, &alloc, &mut res).unwrap();
        assert!(code.insns.iter().any(|u| (u & 0xff) == 0xff)); // const-method-type
        assert!(code.insns.iter().any(|u| (u & 0xff) == 0xfe)); // const-method-handle
        assert!(code.insns.iter().any(|u| (u & 0xff) == 0xfa)); // invoke-polymorphic
        assert_eq!(code.tries.len(), 1, "ConstClass/InstanceOf block must emit try_item");
    }
}
