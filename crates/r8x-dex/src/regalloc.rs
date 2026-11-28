//! Bitset-backed interference-graph coloring with move coalescing, priority `< 16` register
//! assignment, and zero-wall Dalvik frame layout (falling back to linear scan for huge methods).

use r8x_ir::ir::BinOp;
use r8x_ir::{
    BlockId, IrInsn, IrMethod, RegKind, Terminator, ValueId, opt::count_value_defs,
    opt::insn_may_throw, parse_method_descriptor,
};
use rustc_hash::FxHashMap;
use std::cmp::Reverse;

const GRAPH_COLOR_LOCAL_LIMIT: usize = 8192;
const MAX_PROMOTED_PARAMS: usize = 6;
const MIN_PROMOTE_PARAM_U4_USES: u32 = 3;

/// Physical register assignment and frame layout for one `IrMethod`.
#[derive(Clone, Debug)]
pub struct RegAllocResult {
    /// Physical Dalvik register for each `ValueId` (`wide` values occupy `[r, r+1]`).
    pub val_to_reg: Vec<u16>,
    /// RPO block visitation order.
    pub rpo_blocks: Vec<BlockId>,
    pub registers_size: u16,
    pub ins_size: u16,
    pub outs_size: u16,
    /// Dedicated low scratch registers `v0..v(low_scratch-1)` (`0` or `4`).
    pub low_scratch: u16,
    /// Starting register for `invoke-*/range` staging (placed above locals, below params).
    pub range_base: u16,
    /// Entry-prologue `(dst_low_reg, src_param_reg, kind)` moves for promoted hot parameters.
    pub param_entry_moves: Vec<(u16, u16, RegKind)>,
}

#[derive(Clone, Copy, Debug)]
struct Interval {
    val: usize,
    wide: bool,
    start: usize,
    end: usize,
}

#[inline]
fn bit_get(words: &[u64], idx: usize) -> bool {
    (words[idx >> 6] & (1u64 << (idx & 63))) != 0
}

#[inline]
fn bit_set(words: &mut [u64], idx: usize) {
    words[idx >> 6] |= 1u64 << (idx & 63);
}

#[inline]
fn bit_clear(words: &mut [u64], idx: usize) {
    words[idx >> 6] &= !(1u64 << (idx & 63));
}

#[inline]
fn bit_or(dst: &mut [u64], src: &[u64]) -> bool {
    let mut changed = false;
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        let next = *d | s;
        if next != *d {
            *d = next;
            changed = true;
        }
    }
    changed
}

#[inline]
fn bit_or_andnot(dst: &mut [u64], src: &[u64], not_mask: &[u64]) -> bool {
    let mut changed = false;
    for ((d, &s), &m) in dst.iter_mut().zip(src.iter()).zip(not_mask.iter()) {
        let next = *d | (s & !m);
        if next != *d {
            *d = next;
            changed = true;
        }
    }
    changed
}

#[inline]
fn for_each_bit(words: &[u64], mut f: impl FnMut(usize)) {
    for (wi, &w) in words.iter().enumerate() {
        let mut cur = w;
        while cur != 0 {
            let tz = cur.trailing_zeros() as usize;
            f((wi << 6) | tz);
            cur &= cur - 1;
        }
    }
}

struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let p = self.parent[x];
            self.parent[x] = self.parent[p];
            x = p;
        }
        x
    }

    #[inline]
    fn union_into(&mut self, keep_root: usize, absorbed_root: usize) {
        self.parent[absorbed_root] = keep_root;
    }
}

/// Allocate physical Dalvik registers and compute optimal frame layout for `method`.
pub fn allocate_registers(method: &IrMethod) -> RegAllocResult {
    let n_vals = method.value_types.len();
    if method.blocks.is_empty() {
        return RegAllocResult {
            val_to_reg: vec![0; n_vals],
            rpo_blocks: Vec::new(),
            registers_size: method.ins_size,
            ins_size: method.ins_size,
            outs_size: 0,
            low_scratch: 0,
            range_base: 0,
            param_entry_moves: Vec::new(),
        };
    }

    // 1. Compute fallthrough-aware block order from block 0 (including catch handlers).
    let n_blocks = method.blocks.len();
    let postorder = order_blocks_for_layout(method);
    let rpo_blocks: Vec<BlockId> = postorder.iter().map(|&i| BlockId(i as u32)).collect();

    let mut rpo_pos = vec![usize::MAX; n_blocks];
    for (pos, &b_idx) in postorder.iter().enumerate() {
        rpo_pos[b_idx] = pos;
    }

    // 2. Identify incoming parameter ValueIds & invoke-range requirements.
    let def_counts = count_value_defs(method);
    let mut base_param_slot: Vec<Option<u16>> = vec![None; n_vals];
    let mut blk0_params: Vec<(usize, u16, RegKind)> = Vec::new();
    for stmt in &method.blocks[0].insns {
        if let IrInsn::Param {
            dst,
            slot_offset,
            ty,
        } = &stmt.insn
        {
            let vi = dst.0 as usize;
            if vi < n_vals {
                base_param_slot[vi] = Some(*slot_offset);
                if def_counts.get(vi).copied().unwrap_or(0) == 1 {
                    blk0_params.push((vi, *slot_offset, ty.reg_kind()));
                }
            }
        }
    }

    let val_words = n_vals.div_ceil(64);
    let mut max_invoke_arg_slots: u16 = 0;
    let mut max_true_range_slots: u16 = 0;
    let mut five_slot_invokes: Vec<Vec<(usize, bool)>> = Vec::new();
    for &b_idx in &postorder {
        let blk = &method.blocks[b_idx];
        for stmt in &blk.insns {
            if let IrInsn::Invoke {
                descriptor, args, ..
            } = &stmt.insn
            {
                let slots = compute_invoke_arg_slots(&stmt.insn, descriptor, args.len(), method);
                max_invoke_arg_slots = max_invoke_arg_slots.max(slots);
                if slots > 5 {
                    max_true_range_slots = max_true_range_slots.max(slots);
                } else if slots == 5 {
                    let arg_info = args
                        .iter()
                        .map(|&a| {
                            let vi = a.0 as usize;
                            let wide = method.value_types.get(vi).is_some_and(|t| t.is_wide());
                            (vi, wide)
                        })
                        .collect();
                    five_slot_invokes.push(arg_info);
                }
            }
        }
    }

    // 3. Initial liveness & register allocation with all incoming params pinned above locals.
    let (mut raw_reg, num_local_regs, gt5_blocked, eq5_blocked) = run_liveness_and_alloc(
        method,
        &postorder,
        &rpo_pos,
        &base_param_slot,
        val_words,
    );
    let (mut low_scratch, mut range_base, mut param_base) = compute_frame_layout(
        num_local_regs,
        max_true_range_slots,
        method.ins_size,
        &five_slot_invokes,
        &base_param_slot,
        &raw_reg,
        &gt5_blocked,
        &eq5_blocked,
    );
    let mut eff_param_slot = base_param_slot.clone();
    let mut param_entry_moves: Vec<(u16, u16, RegKind)> = Vec::new();

    // 4. Promote hot high incoming parameters (>= 16) to < 16 local registers in an entry prologue.
    let block0_has_pred = method.blocks.iter().any(|b| {
        b.terminator.has_successor(BlockId(0))
            || b.catch_handlers.iter().any(|ch| ch.target_bb == BlockId(0))
    });
    if low_scratch > 0 && !block0_has_pred && !blk0_params.is_empty() {
        let high_params: Vec<(usize, u16, RegKind)> = blk0_params
            .iter()
            .copied()
            .filter(|&(_, slot, kind)| {
                let preg = param_base + slot;
                let limit = if kind == RegKind::Wide64 { 15 } else { 16 };
                preg >= limit
            })
            .collect();
        if !high_params.is_empty() {
            let mut is_high_param = vec![false; n_vals];
            for &(vi, _, _) in &high_params {
                is_high_param[vi] = true;
            }
            let u4_uses = count_param_u4_uses(method, &postorder, &is_high_param);
            let mut ranked: Vec<(u32, usize, u16, RegKind)> = high_params
                .into_iter()
                .filter_map(|(vi, slot, kind)| {
                    let u = u4_uses[vi];
                    (u >= MIN_PROMOTE_PARAM_U4_USES).then_some((u, vi, slot, kind))
                })
                .collect();
            ranked.sort_unstable_by_key(|&(u, vi, _, _)| (Reverse(u), vi));
            ranked.truncate(MAX_PROMOTED_PARAMS);

            if !ranked.is_empty() {
                let mut try_param_slot = base_param_slot.clone();
                for &(_, vi, _, _) in &ranked {
                    try_param_slot[vi] = None;
                }
                let (raw2, nlocals2, gt5_b2, eq5_b2) = run_liveness_and_alloc(
                    method,
                    &postorder,
                    &rpo_pos,
                    &try_param_slot,
                    val_words,
                );
                let (ls2, rb2, pb2) = compute_frame_layout(
                    nlocals2,
                    max_true_range_slots,
                    method.ins_size,
                    &five_slot_invokes,
                    &try_param_slot,
                    &raw2,
                    &gt5_b2,
                    &eq5_b2,
                );
                let mut kept_moves: Vec<(u16, u16, RegKind)> = Vec::new();
                let mut reverted: Vec<(usize, u16)> = Vec::new();
                for &(_, vi, orig_slot, kind) in &ranked {
                    let cand_reg = ls2 + raw2[vi];
                    let limit = if kind == RegKind::Wide64 { 15 } else { 16 };
                    if cand_reg < limit {
                        kept_moves.push((cand_reg, pb2 + orig_slot, kind));
                    } else {
                        reverted.push((vi, orig_slot));
                    }
                }
                if !kept_moves.is_empty() {
                    for (vi, orig_slot) in reverted {
                        try_param_slot[vi] = Some(orig_slot);
                    }
                    kept_moves.sort_unstable_by_key(|&(dst, src, _)| (dst, src));
                    raw_reg = raw2;
                    low_scratch = ls2;
                    range_base = rb2;
                    param_base = pb2;
                    eff_param_slot = try_param_slot;
                    param_entry_moves = kept_moves;
                }
            }
        }
    }

    let mut val_to_reg = vec![0u16; n_vals];
    for v in 0..n_vals {
        if let Some(slot) = eff_param_slot[v] {
            val_to_reg[v] = param_base + slot;
        } else {
            val_to_reg[v] = low_scratch + raw_reg[v];
        }
    }

    RegAllocResult {
        val_to_reg,
        rpo_blocks,
        registers_size: param_base + method.ins_size,
        ins_size: method.ins_size,
        outs_size: max_invoke_arg_slots,
        low_scratch,
        range_base,
        param_entry_moves,
    }
}

fn count_param_u4_uses(
    method: &IrMethod,
    postorder: &[usize],
    is_high_param: &[bool],
) -> Vec<u32> {
    let mut counts = vec![0u32; is_high_param.len()];
    let mut bump = |v: ValueId| {
        let vi = v.0 as usize;
        if is_high_param.get(vi).copied().unwrap_or(false) {
            counts[vi] += 1;
        }
    };
    for &b_idx in postorder {
        let blk = &method.blocks[b_idx];
        for stmt in &blk.insns {
            match &stmt.insn {
                IrInsn::GetField { object, .. }
                | IrInsn::ArrayLength { array: object, .. }
                | IrInsn::Unary { src: object, .. }
                | IrInsn::InstanceOf { value: object, .. }
                | IrInsn::NewArray { len: object, .. } => bump(*object),
                IrInsn::PutField { src, object, .. } => {
                    bump(*src);
                    bump(*object);
                }
                IrInsn::ArrayGet { array, index, .. } => {
                    bump(*array);
                    bump(*index);
                }
                IrInsn::ArrayPut {
                    array, index, src, ..
                } => {
                    bump(*array);
                    bump(*index);
                    bump(*src);
                }
                IrInsn::Binary { lhs, rhs, .. } => {
                    bump(*lhs);
                    bump(*rhs);
                }
                IrInsn::Invoke {
                    descriptor, args, ..
                } => {
                    let slots =
                        compute_invoke_arg_slots(&stmt.insn, descriptor, args.len(), method);
                    if slots <= 5 {
                        for &a in args {
                            bump(a);
                        }
                    }
                }
                _ => {}
            }
        }
        if let Terminator::IfCmp { lhs, rhs, .. } = &blk.terminator {
            bump(*lhs);
            bump(*rhs);
        }
    }
    counts
}

fn find_lowest_range_base(blocked: &[bool], slots: u16) -> u16 {
    if slots == 0 {
        return 0;
    }
    let s = slots as usize;
    let mut rb = 0usize;
    loop {
        if let Some(conflict_off) = (0..s).rfind(|&k| blocked.get(rb + k).copied().unwrap_or(false))
        {
            rb += conflict_off + 1;
        } else {
            return rb as u16;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_frame_layout(
    num_local_regs: u16,
    max_true_range_slots: u16,
    ins_size: u16,
    five_slot_invokes: &[Vec<(usize, bool)>],
    param_slot: &[Option<u16>],
    raw_reg: &[u16],
    gt5_blocked: &[bool],
    eq5_blocked: &[bool],
) -> (u16, u16, u16) {
    let raw_rb0 = if max_true_range_slots > 0 {
        find_lowest_range_base(gt5_blocked, max_true_range_slots)
    } else {
        num_local_regs
    };
    let eff0 = num_local_regs.max(if max_true_range_slots > 0 {
        raw_rb0 + max_true_range_slots
    } else {
        0
    });
    if eff0 + ins_size <= 16 {
        return (0u16, raw_rb0, eff0);
    }

    let ls = 4u16;
    let mut needs_eq5 = false;
    for _ in 0..2 {
        let range_slots = if needs_eq5 {
            max_true_range_slots.max(5)
        } else {
            max_true_range_slots
        };
        let raw_rb = if range_slots == 0 {
            num_local_regs
        } else if needs_eq5 {
            let len = gt5_blocked.len().max(eq5_blocked.len());
            let combined: Vec<bool> = (0..len)
                .map(|i| {
                    gt5_blocked.get(i).copied().unwrap_or(false)
                        || eq5_blocked.get(i).copied().unwrap_or(false)
                })
                .collect();
            find_lowest_range_base(&combined, range_slots)
        } else {
            find_lowest_range_base(gt5_blocked, range_slots)
        };
        let eff = num_local_regs.max(if range_slots > 0 {
            raw_rb + range_slots
        } else {
            0
        });
        let pb = ls + eff;
        if !needs_eq5
            && !five_slot_invokes.is_empty()
            && five_slot_invokes
                .iter()
                .any(|args| five_slot_needs_range_spill(args, param_slot, raw_reg, ls, pb))
        {
            needs_eq5 = true;
            continue;
        }
        return (ls, ls + raw_rb, pb);
    }
    unreachable!("frame layout loop always returns in at most 2 iterations")
}

fn run_liveness_and_alloc(
    method: &IrMethod,
    postorder: &[usize],
    rpo_pos: &[usize],
    param_slot: &[Option<u16>],
    val_words: usize,
) -> (Vec<u16>, u16, Vec<bool>, Vec<bool>) {
    let n_blocks = method.blocks.len();
    let n_vals = method.value_types.len();
    let mut use_before_def = vec![0u64; n_blocks * val_words];
    let mut defs = vec![0u64; n_blocks * val_words];
    let mut def_before_throw = vec![0u64; n_blocks * val_words];
    let mut active_val = vec![false; n_vals];

    for &b_idx in postorder {
        let blk = &method.blocks[b_idx];
        let base = b_idx * val_words;
        let mut seen_throw = false;
        for stmt in &blk.insns {
            visit_insn_uses(&stmt.insn, |v| {
                let vi = v.0 as usize;
                if vi < n_vals && param_slot[vi].is_none() {
                    active_val[vi] = true;
                    if !bit_get(&defs[base..base + val_words], vi) {
                        bit_set(&mut use_before_def[base..base + val_words], vi);
                    }
                }
            });
            if insn_may_throw(&stmt.insn) {
                seen_throw = true;
            }
            if let Some(d) = insn_def(&stmt.insn) {
                let di = d.0 as usize;
                if di < n_vals && param_slot[di].is_none() {
                    active_val[di] = true;
                    if !seen_throw {
                        bit_set(&mut def_before_throw[base..base + val_words], di);
                    }
                    bit_set(&mut defs[base..base + val_words], di);
                }
            }
        }
        visit_term_uses(&blk.terminator, |v| {
            let vi = v.0 as usize;
            if vi < n_vals && param_slot[vi].is_none() {
                active_val[vi] = true;
                if !bit_get(&defs[base..base + val_words], vi) {
                    bit_set(&mut use_before_def[base..base + val_words], vi);
                }
            }
        });
    }

    let mut live_in = vec![0u64; n_blocks * val_words];
    let mut normal_live_out = vec![0u64; n_blocks * val_words];
    let mut handler_live_out = vec![0u64; n_blocks * val_words];
    for b in 0..n_blocks {
        let base = b * val_words;
        live_in[base..base + val_words].copy_from_slice(&use_before_def[base..base + val_words]);
    }

    loop {
        let mut changed = false;
        for &b_idx in postorder.iter().rev() {
            let blk = &method.blocks[b_idx];
            let base = b_idx * val_words;
            blk.terminator.for_each_successor(|succ| {
                let s = succ.0 as usize;
                if s >= n_blocks || rpo_pos[s] == usize::MAX || s == b_idx {
                    return;
                }
                let s_base = s * val_words;
                for wi in 0..val_words {
                    let next = normal_live_out[base + wi] | live_in[s_base + wi];
                    if next != normal_live_out[base + wi] {
                        normal_live_out[base + wi] = next;
                        changed = true;
                    }
                }
            });
            if blk.terminator.has_successor(BlockId(b_idx as u32)) {
                for wi in 0..val_words {
                    let next = normal_live_out[base + wi] | live_in[base + wi];
                    if next != normal_live_out[base + wi] {
                        normal_live_out[base + wi] = next;
                        changed = true;
                    }
                }
            }
            for ch in &blk.catch_handlers {
                let h = ch.target_bb.0 as usize;
                if h >= n_blocks || rpo_pos[h] == usize::MAX {
                    continue;
                }
                let h_base = h * val_words;
                for wi in 0..val_words {
                    let next = handler_live_out[base + wi] | live_in[h_base + wi];
                    if next != handler_live_out[base + wi] {
                        handler_live_out[base + wi] = next;
                        changed = true;
                    }
                }
            }
            if bit_or_andnot(
                &mut live_in[base..base + val_words],
                &normal_live_out[base..base + val_words],
                &defs[base..base + val_words],
            ) {
                changed = true;
            }
            if bit_or_andnot(
                &mut live_in[base..base + val_words],
                &handler_live_out[base..base + val_words],
                &def_before_throw[base..base + val_words],
            ) {
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let mut val_to_local = vec![u32::MAX; n_vals];
    let mut local_to_val = Vec::new();
    for vi in 0..n_vals {
        if active_val[vi] && param_slot[vi].is_none() {
            val_to_local[vi] = local_to_val.len() as u32;
            local_to_val.push(vi);
        }
    }
    let m = local_to_val.len();
    if m == 0 {
        (vec![0u16; n_vals], 0u16, Vec::new(), Vec::new())
    } else if m <= GRAPH_COLOR_LOCAL_LIMIT {
        allocate_graph_color(
            method,
            postorder,
            &val_to_local,
            &local_to_val,
            val_words,
            &normal_live_out,
            &handler_live_out,
        )
    } else {
        allocate_linear_scan_fallback(
            method,
            postorder,
            param_slot,
            val_words,
            &live_in,
            &normal_live_out,
            &handler_live_out,
        )
    }
}

fn five_slot_needs_range_spill(
    args: &[(usize, bool)],
    param_slot: &[Option<u16>],
    raw_reg: &[u16],
    low_scratch: u16,
    param_base: u16,
) -> bool {
    let mut high_slots = 0u16;
    let mut seen_regs: [u16; 5] = [0; 5];
    let mut seen_len = 0usize;
    for &(vi, wide) in args {
        let reg = if let Some(slot) = param_slot.get(vi).copied().flatten() {
            param_base + slot
        } else {
            low_scratch + raw_reg.get(vi).copied().unwrap_or(0)
        };
        let is_high = if wide { reg >= 15 } else { reg >= 16 };
        if is_high && !seen_regs[..seen_len].contains(&reg) {
            seen_regs[seen_len] = reg;
            seen_len += 1;
            high_slots += if wide { 2 } else { 1 };
        }
    }
    high_slots > 4
}

fn allocate_graph_color(
    method: &IrMethod,
    postorder: &[usize],
    val_to_local: &[u32],
    local_to_val: &[usize],
    val_words: usize,
    normal_live_out: &[u64],
    handler_live_out: &[u64],
) -> (Vec<u16>, u16, Vec<bool>, Vec<bool>) {
    let n_vals = method.value_types.len();
    let m = local_to_val.len();
    let local_words = m.div_ceil(64);

    let wide_local: Vec<bool> = local_to_val
        .iter()
        .map(|&v| method.value_types[v].is_wide())
        .collect();
    let mut u4_weight = vec![0u32; m];
    let mut total_weight = vec![0u32; m];
    let mut agg_edges: FxHashMap<(u32, u32), i32> = FxHashMap::default();

    let local_of = |v: ValueId| -> Option<usize> {
        let l = val_to_local.get(v.0 as usize).copied().unwrap_or(u32::MAX);
        if l == u32::MAX {
            None
        } else {
            Some(l as usize)
        }
    };
    let mut add_edge = |a: usize, b: usize, w: i32| {
        if a != b && wide_local[a] == wide_local[b] {
            let key = if a < b {
                (a as u32, b as u32)
            } else {
                (b as u32, a as u32)
            };
            *agg_edges.entry(key).or_insert(0) += w;
        }
    };

    for &b_idx in postorder {
        let blk = &method.blocks[b_idx];
        for stmt in &blk.insns {
            if let Some(d) = insn_def(&stmt.insn)
                && let Some(ld) = local_of(d)
            {
                total_weight[ld] += 1;
            }
            visit_insn_uses(&stmt.insn, |u| {
                if let Some(lu) = local_of(u) {
                    total_weight[lu] += 1;
                }
            });

            match &stmt.insn {
                IrInsn::Copy { dst, src, .. } => {
                    if let Some(ld) = local_of(*dst) {
                        u4_weight[ld] += 1;
                        if let Some(ls) = local_of(*src) {
                            u4_weight[ls] += 1;
                            add_edge(ld, ls, 4);
                        }
                    } else if let Some(ls) = local_of(*src) {
                        u4_weight[ls] += 1;
                    }
                }
                IrInsn::CheckCast { dst, value, .. } => {
                    if let (Some(ld), Some(lv)) = (local_of(*dst), local_of(*value)) {
                        add_edge(ld, lv, 4);
                    }
                }
                IrInsn::Binary {
                    dst, op, lhs, rhs, ..
                } => {
                    if let Some(ld) = local_of(*dst) {
                        u4_weight[ld] += 1;
                        if let Some(ll) = local_of(*lhs) {
                            add_edge(ld, ll, 2);
                        }
                        if matches!(
                            op,
                            BinOp::Add | BinOp::Mul | BinOp::And | BinOp::Or | BinOp::Xor
                        ) && let Some(lr) = local_of(*rhs)
                        {
                            add_edge(ld, lr, 1);
                        }
                    }
                    if let Some(ll) = local_of(*lhs) {
                        u4_weight[ll] += 1;
                    }
                    if let Some(lr) = local_of(*rhs) {
                        u4_weight[lr] += 1;
                    }
                }
                IrInsn::Unary { dst, src, .. }
                | IrInsn::GetField {
                    dst, object: src, ..
                }
                | IrInsn::ArrayLength { dst, array: src }
                | IrInsn::NewArray { dst, len: src, .. }
                | IrInsn::InstanceOf {
                    dst, value: src, ..
                } => {
                    if let Some(ld) = local_of(*dst) {
                        u4_weight[ld] += 1;
                    }
                    if let Some(ls) = local_of(*src) {
                        u4_weight[ls] += 1;
                    }
                }
                IrInsn::PutField { src, object, .. } => {
                    if let Some(ls) = local_of(*src) {
                        u4_weight[ls] += 1;
                    }
                    if let Some(lo) = local_of(*object) {
                        u4_weight[lo] += 1;
                    }
                }
                IrInsn::ArrayGet {
                    dst, array, index, ..
                } => {
                    if let Some(ld) = local_of(*dst) {
                        u4_weight[ld] += 1;
                    }
                    if let Some(la) = local_of(*array) {
                        u4_weight[la] += 1;
                    }
                    if let Some(li) = local_of(*index) {
                        u4_weight[li] += 1;
                    }
                }
                IrInsn::ArrayPut {
                    array, index, src, ..
                } => {
                    if let Some(la) = local_of(*array) {
                        u4_weight[la] += 1;
                    }
                    if let Some(li) = local_of(*index) {
                        u4_weight[li] += 1;
                    }
                    if let Some(ls) = local_of(*src) {
                        u4_weight[ls] += 1;
                    }
                }
                IrInsn::ConstInt { dst, value } if (-8..=7).contains(value) => {
                    if let Some(ld) = local_of(*dst) {
                        u4_weight[ld] += 1;
                    }
                }
                IrInsn::ConstNull { dst } => {
                    if let Some(ld) = local_of(*dst) {
                        u4_weight[ld] += 1;
                    }
                }
                IrInsn::Invoke {
                    descriptor, args, ..
                } => {
                    let slots = compute_invoke_arg_slots(&stmt.insn, descriptor, args.len(), method);
                    if slots <= 5 {
                        for &a in args {
                            if let Some(la) = local_of(a) {
                                u4_weight[la] += 2;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        visit_term_uses(&blk.terminator, |u| {
            if let Some(lu) = local_of(u) {
                total_weight[lu] += 1;
            }
        });
        if let Terminator::IfCmp { lhs, rhs, .. } = &blk.terminator {
            if let Some(ll) = local_of(*lhs) {
                u4_weight[ll] += 1;
            }
            if let Some(lr) = local_of(*rhs) {
                u4_weight[lr] += 1;
            }
        }
    }

    // Build symmetric bit-matrix `adj` (m * local_words) via exact reverse block scan.
    let mut adj = vec![0u64; m * local_words];
    let mut live = vec![0u64; local_words];
    let mut hlive = vec![0u64; local_words];
    let mut range_conflict_gt5 = vec![0u64; local_words];
    let mut range_conflict_eq5 = vec![0u64; local_words];
    let mut skipped_wide_copy_pairs: Vec<(usize, usize)> = Vec::new();

    let map_val_bits_to_local = |src_words: &[u64], dst_words: &mut [u64]| {
        dst_words.fill(0);
        for_each_bit(src_words, |vi| {
            let li = val_to_local[vi];
            if li != u32::MAX {
                bit_set(dst_words, li as usize);
            }
        });
    };

    for &b_idx in postorder {
        let blk = &method.blocks[b_idx];
        let vbase = b_idx * val_words;
        map_val_bits_to_local(&normal_live_out[vbase..vbase + val_words], &mut live);
        map_val_bits_to_local(&handler_live_out[vbase..vbase + val_words], &mut hlive);

        if matches!(blk.terminator, Terminator::Throw(..)) {
            bit_or(&mut live, &hlive);
        }
        visit_term_uses(&blk.terminator, |u| {
            if let Some(lu) = local_of(u) {
                bit_set(&mut live, lu);
            }
        });

        for stmt in blk.insns.iter().rev() {
            if insn_may_throw(&stmt.insn) {
                // Must union handler_live_out BEFORE interfering `dst` (guards CheckCast/throwing defs).
                bit_or(&mut live, &hlive);
            }
            if let Some(d) = insn_def(&stmt.insn)
                && let Some(ld) = local_of(d)
            {
                let exclude = match &stmt.insn {
                    IrInsn::Copy { src, .. } => local_of(*src),
                    _ => None,
                };
                if let Some(ls) = exclude
                    && ls != ld
                    && wide_local[ld]
                    && wide_local[ls]
                    && bit_get(&live, ls)
                {
                    skipped_wide_copy_pairs.push((ld, ls));
                }
                add_interference_row(&mut adj, local_words, ld, &live, exclude);
                bit_clear(&mut live, ld);
            }
            visit_insn_uses(&stmt.insn, |u| {
                if let Some(lu) = local_of(u) {
                    bit_set(&mut live, lu);
                }
            });
            if let IrInsn::Invoke {
                descriptor, args, ..
            } = &stmt.insn
            {
                let slots = compute_invoke_arg_slots(&stmt.insn, descriptor, args.len(), method);
                if slots > 5 {
                    bit_or(&mut range_conflict_gt5, &live);
                } else if slots == 5 {
                    bit_or(&mut range_conflict_eq5, &live);
                }
            }
        }

        // Defensive guard for malformed bytecode leaving non-param locals live at entry.
        if b_idx == 0 {
            let mut entry_live = Vec::new();
            for_each_bit(&live, |li| entry_live.push(li));
            if entry_live.len() > 1 {
                for &u in &entry_live {
                    add_interference_row(&mut adj, local_words, u, &live, None);
                }
            }
        }
    }

    // Sort all edges deterministically.
    let mut sorted_edges: Vec<(u32, u32, i32)> = agg_edges
        .into_iter()
        .map(|((a, b), w)| (a, b, w))
        .collect();
    sorted_edges.sort_unstable_by_key(|&(a, b, w)| (Reverse(w), a, b));

    // Conservative move coalescing (Briggs/Chaitin slot-degree test < 16 or < 8 for wide).
    let mut uf = UnionFind::new(m);
    for &(ua, ub, w) in &sorted_edges {
        if w < 4 {
            continue;
        }
        let mut ru = uf.find(ua as usize);
        let mut rv = uf.find(ub as usize);
        if ru == rv || wide_local[ru] != wide_local[rv] {
            continue;
        }
        if bit_get(&adj[ru * local_words..(ru + 1) * local_words], rv) {
            continue;
        }
        if ru > rv {
            std::mem::swap(&mut ru, &mut rv);
        }

        let mut deg_slots = 0usize;
        let mut ru_deg_slots = 0usize;
        let mut rv_deg_slots = 0usize;
        let ru_off = ru * local_words;
        let rv_off = rv * local_words;
        for wi in 0..local_words {
            let wu = adj[ru_off + wi];
            let wv = adj[rv_off + wi];
            let mut combined = wu | wv;
            while combined != 0 {
                let tz = combined.trailing_zeros() as usize;
                let nb = (wi << 6) | tz;
                let span = if wide_local[nb] { 2 } else { 1 };
                deg_slots += span;
                if (wu & (1u64 << tz)) != 0 {
                    ru_deg_slots += span;
                }
                if (wv & (1u64 << tz)) != 0 {
                    rv_deg_slots += span;
                }
                combined &= combined - 1;
            }
        }
        let limit = if wide_local[ru] { 8 } else { 16 };
        if deg_slots >= limit && !(ru_deg_slots >= limit && rv_deg_slots >= limit) {
            continue;
        }

        // Merge `rv` into `ru` and keep `adj` strictly over active UF roots.
        uf.union_into(ru, rv);
        u4_weight[ru] += u4_weight[rv];
        total_weight[ru] += total_weight[rv];

        let mut rv_neighbors = Vec::new();
        for_each_bit(&adj[rv_off..rv_off + local_words], |nb| {
            rv_neighbors.push(nb);
        });
        for nb in rv_neighbors {
            bit_clear(&mut adj[nb * local_words..(nb + 1) * local_words], rv);
            bit_set(&mut adj[ru_off..ru_off + local_words], nb);
            bit_set(&mut adj[nb * local_words..(nb + 1) * local_words], ru);
        }
        adj[rv_off..rv_off + local_words].fill(0);
    }

    // Collect UF representatives and compute interference slot degrees.
    let mut reps = Vec::with_capacity(m);
    let mut rep_deg = vec![0usize; m];
    for i in 0..m {
        if uf.find(i) == i {
            let mut d = 0usize;
            for_each_bit(&adj[i * local_words..(i + 1) * local_words], |nb| {
                d += if wide_local[nb] { 2 } else { 1 };
            });
            rep_deg[i] = d;
            reps.push(i);
        }
    }
    reps.sort_unstable_by_key(|&r| {
        (
            Reverse(u4_weight[r]),
            Reverse(total_weight[r]),
            Reverse(rep_deg[r]),
            r,
        )
    });

    // Collect non-interfering hint lists per UF root from unmerged copies & 2addr binary edges.
    let mut pair_hints: FxHashMap<(usize, usize), i32> = FxHashMap::default();
    for &(ua, ub, w) in &sorted_edges {
        let ra = uf.find(ua as usize);
        let rb = uf.find(ub as usize);
        if ra != rb
            && wide_local[ra] == wide_local[rb]
            && !bit_get(&adj[ra * local_words..(ra + 1) * local_words], rb)
        {
            let key = if ra < rb { (ra, rb) } else { (rb, ra) };
            *pair_hints.entry(key).or_insert(0) += w;
        }
    }
    let mut hints_for: Vec<Vec<(i32, usize)>> = vec![Vec::new(); m];
    for ((ra, rb), w) in pair_hints {
        hints_for[ra].push((w, rb));
        hints_for[rb].push((w, ra));
    }
    for list in &mut hints_for {
        list.sort_unstable_by_key(|&(w, partner)| (Reverse(w), partner));
    }

    // Track non-interfering Wide64 copy pairs so uncoalesced partners can share `r` (`r == rp`)
    // or use disjoint pairs (`|r - rp| >= 2`), never half-overlapping (`|r - rp| == 1`).
    let mut wide_no_half_overlap: Vec<Vec<usize>> = vec![Vec::new(); m];
    for &(a, b) in &skipped_wide_copy_pairs {
        let ra = uf.find(a);
        let rb = uf.find(b);
        if ra != rb && !bit_get(&adj[ra * local_words..(ra + 1) * local_words], rb) {
            wide_no_half_overlap[ra].push(rb);
            wide_no_half_overlap[rb].push(ra);
        }
    }
    for list in &mut wide_no_half_overlap {
        list.sort_unstable();
        list.dedup();
    }

    // Priority-ordered greedy graph coloring.
    let mut color: Vec<Option<u16>> = vec![None; m];
    let mut num_local_regs: u16 = 0;
    let mut blocked: Vec<bool> = Vec::with_capacity(32);

    for rep in reps {
        blocked.clear();
        for_each_bit(&adj[rep * local_words..(rep + 1) * local_words], |nb| {
            if let Some(c) = color[nb] {
                let need = c as usize + if wide_local[nb] { 2 } else { 1 };
                if need > blocked.len() {
                    blocked.resize(need, false);
                }
                blocked[c as usize] = true;
                if wide_local[nb] {
                    blocked[c as usize + 1] = true;
                }
            }
        });

        let span = if wide_local[rep] { 2u16 } else { 1u16 };
        let is_free = |r: u16, blk: &[bool]| -> bool {
            let ri = r as usize;
            if blk.get(ri).copied().unwrap_or(false) {
                return false;
            }
            if span == 2 {
                if blk.get(ri + 1).copied().unwrap_or(false) {
                    return false;
                }
                if wide_no_half_overlap[rep]
                    .iter()
                    .any(|&p| color[p].is_some_and(|rp| r.abs_diff(rp) == 1))
                {
                    return false;
                }
            }
            true
        };

        let mut first_free = 0u16;
        while !is_free(first_free, &blocked) {
            first_free += 1;
        }
        let mut chosen: Option<u16> = None;
        for &(_, partner) in &hints_for[rep] {
            if let Some(rp) = color[partner]
                && is_free(rp, &blocked)
                && (rp < 16 || first_free >= 16 || u4_weight[rep] == 0)
            {
                chosen = Some(rp);
                break;
            }
        }
        let reg = chosen.unwrap_or(first_free);
        color[rep] = Some(reg);
        num_local_regs = num_local_regs.max(reg + span);
    }

    let mut raw_reg = vec![0u16; n_vals];
    for (li, &vi) in local_to_val.iter().enumerate() {
        raw_reg[vi] = color[uf.find(li)].expect("all active local reps colored");
    }
    let mut gt5_blocked = vec![false; num_local_regs as usize];
    for_each_bit(&range_conflict_gt5, |li| {
        if let Some(c) = color[uf.find(li)] {
            let cu = c as usize;
            if cu < gt5_blocked.len() {
                gt5_blocked[cu] = true;
            }
            if wide_local[li] && cu + 1 < gt5_blocked.len() {
                gt5_blocked[cu + 1] = true;
            }
        }
    });
    let mut eq5_blocked = vec![false; num_local_regs as usize];
    for_each_bit(&range_conflict_eq5, |li| {
        if let Some(c) = color[uf.find(li)] {
            let cu = c as usize;
            if cu < eq5_blocked.len() {
                eq5_blocked[cu] = true;
            }
            if wide_local[li] && cu + 1 < eq5_blocked.len() {
                eq5_blocked[cu + 1] = true;
            }
        }
    });
    (raw_reg, num_local_regs, gt5_blocked, eq5_blocked)
}

#[inline]
fn add_interference_row(
    adj: &mut [u64],
    local_words: usize,
    u: usize,
    live_mask: &[u64],
    exclude: Option<usize>,
) {
    let u_off = u * local_words;
    for (wi, &w) in live_mask.iter().enumerate() {
        let mut cur = w;
        while cur != 0 {
            let tz = cur.trailing_zeros() as usize;
            let v = (wi << 6) | tz;
            if v != u && Some(v) != exclude {
                bit_set(&mut adj[u_off..u_off + local_words], v);
                bit_set(&mut adj[v * local_words..(v + 1) * local_words], u);
            }
            cur &= cur - 1;
        }
    }
}

fn allocate_linear_scan_fallback(
    method: &IrMethod,
    postorder: &[usize],
    param_slot: &[Option<u16>],
    val_words: usize,
    live_in: &[u64],
    normal_live_out: &[u64],
    handler_live_out: &[u64],
) -> (Vec<u16>, u16, Vec<bool>, Vec<bool>) {
    let n_vals = method.value_types.len();
    let mut start = vec![usize::MAX; n_vals];
    let mut end = vec![0usize; n_vals];
    let mut copy_partners: Vec<Vec<usize>> = vec![Vec::new(); n_vals];
    let mut extend = |v: usize, pt_s: usize, pt_e: usize| {
        start[v] = start[v].min(pt_s);
        end[v] = end[v].max(pt_e);
    };

    let mut cur_pt = 0usize;
    for &b_idx in postorder {
        let blk = &method.blocks[b_idx];
        let b_s = cur_pt;
        let b_e = cur_pt + blk.insns.len() + 1;
        let base = b_idx * val_words;

        for_each_bit(&live_in[base..base + val_words], |v| extend(v, b_s, b_s));
        for_each_bit(&normal_live_out[base..base + val_words], |v| {
            extend(v, b_s, b_e)
        });
        for_each_bit(&handler_live_out[base..base + val_words], |v| {
            extend(v, b_s, b_e)
        });

        let mut pt = b_s;
        for stmt in &blk.insns {
            match &stmt.insn {
                IrInsn::Copy { dst, src, .. } | IrInsn::CheckCast { dst, value: src, .. } => {
                    let di = dst.0 as usize;
                    let si = src.0 as usize;
                    if di != si
                        && di < n_vals
                        && si < n_vals
                        && param_slot[di].is_none()
                        && param_slot[si].is_none()
                        && method.value_types[di].is_wide() == method.value_types[si].is_wide()
                        && !copy_partners[di].contains(&si)
                    {
                        copy_partners[di].push(si);
                    }
                }
                _ => {}
            }
            visit_insn_uses(&stmt.insn, |v| {
                let vi = v.0 as usize;
                if param_slot[vi].is_none() {
                    extend(vi, pt, pt);
                }
            });
            if let Some(d) = insn_def(&stmt.insn) {
                let di = d.0 as usize;
                if param_slot[di].is_none() {
                    extend(di, pt, pt + 1);
                }
            }
            pt += 1;
        }
        visit_term_uses(&blk.terminator, |v| {
            let vi = v.0 as usize;
            if param_slot[vi].is_none() {
                extend(vi, pt, pt);
            }
        });
        cur_pt = b_e;
    }

    let mut intervals = Vec::new();
    for v in 0..n_vals {
        if param_slot[v].is_none() && start[v] < end[v] {
            intervals.push(Interval {
                val: v,
                wide: method.value_types[v].is_wide(),
                start: start[v],
                end: end[v],
            });
        }
    }
    intervals.sort_unstable_by_key(|iv| (iv.start, iv.end, iv.val));

    let mut raw_reg = vec![0u16; n_vals];
    let mut has_reg = vec![false; n_vals];
    let mut active: Vec<(usize, u16, bool)> = Vec::new();
    let mut occupied: Vec<bool> = Vec::new();
    let mut num_local_regs: u16 = 0;

    for iv in intervals {
        active.retain(|&(a_end, a_reg, a_wide)| {
            if a_end <= iv.start {
                occupied[a_reg as usize] = false;
                if a_wide {
                    occupied[a_reg as usize + 1] = false;
                }
                false
            } else {
                true
            }
        });

        let mut preferred: Option<u16> = None;
        for &partner in &copy_partners[iv.val] {
            if has_reg[partner] {
                let r = raw_reg[partner];
                let ri = r as usize;
                if ri + usize::from(iv.wide) < occupied.len()
                    && !occupied[ri]
                    && (!iv.wide || !occupied[ri + 1])
                    && preferred.is_none_or(|best| r < best)
                {
                    preferred = Some(r);
                }
            }
        }

        let reg = preferred.unwrap_or_else(|| find_free_reg(&mut occupied, iv.wide));
        let need = reg as usize + usize::from(iv.wide) + 1;
        if need > occupied.len() {
            occupied.resize(need, false);
        }
        occupied[reg as usize] = true;
        if iv.wide {
            occupied[reg as usize + 1] = true;
        }
        let span = if iv.wide { 2 } else { 1 };
        num_local_regs = num_local_regs.max(reg + span);
        raw_reg[iv.val] = reg;
        has_reg[iv.val] = true;
        active.push((iv.end, reg, iv.wide));
    }

    let conservative = vec![true; num_local_regs as usize];
    (raw_reg, num_local_regs, conservative.clone(), conservative)
}

fn find_free_reg(occupied: &mut Vec<bool>, wide: bool) -> u16 {
    let mut r = 0usize;
    loop {
        if r + usize::from(wide) >= occupied.len() {
            occupied.resize(r + 2, false);
        }
        if !occupied[r] && (!wide || !occupied[r + 1]) {
            return r as u16;
        }
        r += 1;
    }
}

fn compute_invoke_arg_slots(
    insn: &IrInsn,
    descriptor: &str,
    arg_count: usize,
    method: &IrMethod,
) -> u16 {
    let IrInsn::Invoke { kind, args, .. } = insn else {
        return 0;
    };
    let _ = (descriptor, arg_count, kind);
    let mut slots: u16 = 0;
    for &arg in args {
        let wide = method
            .value_types
            .get(arg.0 as usize)
            .is_some_and(|t| t.is_wide());
        slots += if wide { 2 } else { 1 };
    }
    let _ = parse_method_descriptor(descriptor);
    slots
}

fn order_blocks_for_layout(method: &IrMethod) -> Vec<usize> {
    let n_blocks = method.blocks.len();
    if n_blocks == 0 {
        return Vec::new();
    }

    let mut reachable = vec![false; n_blocks];
    let mut dfs_stack = vec![0usize];
    while let Some(b_idx) = dfs_stack.pop() {
        if b_idx >= n_blocks || reachable[b_idx] {
            continue;
        }
        reachable[b_idx] = true;
        let blk = &method.blocks[b_idx];
        blk.terminator.for_each_successor(|succ| {
            let si = succ.0 as usize;
            if si < n_blocks && !reachable[si] {
                dfs_stack.push(si);
            }
        });
        for ch in &blk.catch_handlers {
            let hi = ch.target_bb.0 as usize;
            if hi < n_blocks && !reachable[hi] {
                dfs_stack.push(hi);
            }
        }
    }

    let mut remaining_preds = vec![0u32; n_blocks];
    let mut edge_seen = vec![u32::MAX; n_blocks];
    for (b_idx, blk) in method.blocks.iter().enumerate() {
        if !reachable[b_idx] {
            continue;
        }
        let stamp = b_idx as u32;
        blk.terminator.for_each_successor(|succ| {
            let si = succ.0 as usize;
            if si < n_blocks && si != b_idx && reachable[si] && edge_seen[si] != stamp {
                edge_seen[si] = stamp;
                remaining_preds[si] += 1;
            }
        });
    }

    let pop_next = |normal_wl: &mut Vec<usize>,
                    handler_wl: &mut Vec<usize>,
                    placed: &[bool],
                    rem: &[u32]|
     -> Option<usize> {
        while normal_wl.last().is_some_and(|&b| placed[b]) {
            normal_wl.pop();
        }
        if !normal_wl.is_empty() {
            if let Some(pos) = normal_wl.iter().rposition(|&b| !placed[b] && rem[b] == 0) {
                return Some(normal_wl.remove(pos));
            }
            while let Some(b) = normal_wl.pop() {
                if !placed[b] {
                    return Some(b);
                }
            }
        }
        while let Some(h) = handler_wl.pop() {
            if !placed[h] {
                return Some(h);
            }
        }
        None
    };

    let mut placed = vec![false; n_blocks];
    let mut order = Vec::with_capacity(n_blocks);
    let mut normal_wl: Vec<usize> = Vec::new();
    let mut handler_wl: Vec<usize> = Vec::new();
    let mut cur_opt = Some(0usize);

    while let Some(cur) = cur_opt {
        if cur >= n_blocks || placed[cur] {
            cur_opt = pop_next(&mut normal_wl, &mut handler_wl, &placed, &remaining_preds);
            continue;
        }
        placed[cur] = true;
        order.push(cur);

        let blk = &method.blocks[cur];
        let stamp = n_blocks as u32 + cur as u32;
        blk.terminator.for_each_successor(|succ| {
            let si = succ.0 as usize;
            if si < n_blocks && si != cur && edge_seen[si] != stamp {
                edge_seen[si] = stamp;
                remaining_preds[si] = remaining_preds[si].saturating_sub(1);
            }
        });
        for ch in blk.catch_handlers.iter().rev() {
            let hi = ch.target_bb.0 as usize;
            if hi < n_blocks && !placed[hi] {
                handler_wl.push(hi);
            }
        }

        let mut next_opt: Option<usize> = None;
        match &blk.terminator {
            Terminator::Goto(t) => {
                let ti = t.0 as usize;
                if ti < n_blocks && !placed[ti] {
                    if remaining_preds[ti] == 0 {
                        next_opt = Some(ti);
                    } else {
                        normal_wl.push(ti);
                    }
                }
            }
            Terminator::Switch {
                cases, default_bb, ..
            } => {
                for &(_, target_bb) in cases.iter().rev() {
                    let ci = target_bb.0 as usize;
                    if ci < n_blocks && !placed[ci] {
                        normal_wl.push(ci);
                    }
                }
                let di = default_bb.0 as usize;
                if di < n_blocks && !placed[di] {
                    next_opt = Some(di);
                }
            }
            Terminator::IfZero {
                true_bb, false_bb, ..
            }
            | Terminator::IfCmp {
                true_bb, false_bb, ..
            } => {
                let ti = true_bb.0 as usize;
                let fi = false_bb.0 as usize;
                if fi < n_blocks && !placed[fi] {
                    if ti < n_blocks && !placed[ti] && ti != fi {
                        normal_wl.push(ti);
                    }
                    next_opt = Some(fi);
                } else if ti < n_blocks && !placed[ti] {
                    next_opt = Some(ti);
                }
            }
            Terminator::Return(..) | Terminator::Throw(..) => {}
        }

        if next_opt.is_none() {
            next_opt = pop_next(&mut normal_wl, &mut handler_wl, &placed, &remaining_preds);
        }
        cur_opt = next_opt;
    }

    order
}

fn insn_def(insn: &IrInsn) -> Option<ValueId> {
    match insn {
        IrInsn::Param { dst, .. }
        | IrInsn::MoveException { dst, .. }
        | IrInsn::Copy { dst, .. }
        | IrInsn::ConstInt { dst, .. }
        | IrInsn::ConstLong { dst, .. }
        | IrInsn::ConstFloat { dst, .. }
        | IrInsn::ConstDouble { dst, .. }
        | IrInsn::ConstNull { dst }
        | IrInsn::ConstString { dst, .. }
        | IrInsn::ConstClass { dst, .. }
        | IrInsn::ConstMethodType { dst, .. }
        | IrInsn::ConstMethodHandle { dst, .. }
        | IrInsn::Unary { dst, .. }
        | IrInsn::Binary { dst, .. }
        | IrInsn::CmpLong { dst, .. }
        | IrInsn::CmpFloat { dst, .. }
        | IrInsn::CmpDouble { dst, .. }
        | IrInsn::GetStatic { dst, .. }
        | IrInsn::GetField { dst, .. }
        | IrInsn::ArrayGet { dst, .. }
        | IrInsn::ArrayLength { dst, .. }
        | IrInsn::NewInstance { dst, .. }
        | IrInsn::NewArray { dst, .. }
        | IrInsn::CheckCast { dst, .. }
        | IrInsn::InstanceOf { dst, .. } => Some(*dst),
        IrInsn::Invoke { dst, .. } | IrInsn::InvokeDynamic { dst, .. } => *dst,
        IrInsn::PutStatic { .. }
        | IrInsn::PutField { .. }
        | IrInsn::ArrayPut { .. }
        | IrInsn::MonitorEnter { .. }
        | IrInsn::MonitorExit { .. } => None,
    }
}

fn visit_insn_uses(insn: &IrInsn, mut f: impl FnMut(ValueId)) {
    match insn {
        IrInsn::Param { .. }
        | IrInsn::MoveException { .. }
        | IrInsn::ConstInt { .. }
        | IrInsn::ConstLong { .. }
        | IrInsn::ConstFloat { .. }
        | IrInsn::ConstDouble { .. }
        | IrInsn::ConstNull { .. }
        | IrInsn::ConstString { .. }
        | IrInsn::ConstClass { .. }
        | IrInsn::ConstMethodType { .. }
        | IrInsn::ConstMethodHandle { .. }
        | IrInsn::GetStatic { .. }
        | IrInsn::NewInstance { .. } => {}
        IrInsn::Copy { src, .. }
        | IrInsn::Unary { src, .. }
        | IrInsn::PutStatic { src, .. }
        | IrInsn::GetField { object: src, .. }
        | IrInsn::ArrayLength { array: src, .. }
        | IrInsn::NewArray { len: src, .. }
        | IrInsn::CheckCast { value: src, .. }
        | IrInsn::InstanceOf { value: src, .. }
        | IrInsn::MonitorEnter { object: src }
        | IrInsn::MonitorExit { object: src } => f(*src),
        IrInsn::Binary { lhs, rhs, .. }
        | IrInsn::CmpLong { lhs, rhs, .. }
        | IrInsn::CmpFloat { lhs, rhs, .. }
        | IrInsn::CmpDouble { lhs, rhs, .. }
        | IrInsn::PutField {
            src: lhs,
            object: rhs,
            ..
        }
        | IrInsn::ArrayGet {
            array: lhs,
            index: rhs,
            ..
        } => {
            f(*lhs);
            f(*rhs);
        }
        IrInsn::ArrayPut {
            src, array, index, ..
        } => {
            f(*src);
            f(*array);
            f(*index);
        }
        IrInsn::Invoke { args, .. } | IrInsn::InvokeDynamic { args, .. } => {
            for &a in args {
                f(a);
            }
        }
    }
}

fn visit_term_uses(term: &Terminator, mut f: impl FnMut(ValueId)) {
    match term {
        Terminator::Return(Some(v), _) | Terminator::Throw(v, _) => f(*v),
        Terminator::Return(None, _) | Terminator::Goto(_) => {}
        Terminator::IfZero { value, .. } | Terminator::Switch { value, .. } => f(*value),
        Terminator::IfCmp { lhs, rhs, .. } => {
            f(*lhs);
            f(*rhs);
        }
    }
}

pub(crate) fn move_opcode_base(kind: RegKind) -> u16 {
    match kind {
        RegKind::Prim32 => 0x01,
        RegKind::Wide64 => 0x04,
        RegKind::Ref => 0x07,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use r8x_ir::{BasicBlock, IrType, Stmt};
    use r8x_symbols::KeepFlags;

    #[test]
    fn checkcast_allocates_distinct_reg_while_source_remains_live_and_reuses_when_dead() {
        let method = IrMethod {
            access_flags: 0x0001,
            name: "testCast".to_owned(),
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
                            ty: IrType::Ref("Ltest/Host;".to_owned()),
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Param {
                            dst: ValueId(1),
                            slot_offset: 1,
                            ty: IrType::Ref("Ljava/lang/String;".to_owned()),
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Copy {
                            dst: ValueId(2),
                            src: ValueId(1),
                            kind: RegKind::Ref,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::CheckCast {
                            dst: ValueId(3),
                            value: ValueId(2),
                            type_desc: "Ljava/lang/CharSequence;".to_owned(),
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::CheckCast {
                            dst: ValueId(4),
                            value: ValueId(3),
                            type_desc: "Ljava/lang/Object;".to_owned(),
                        },
                    },
                ],
                terminator: Terminator::Return(Some(ValueId(2)), None),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![
                IrType::Ref("Ltest/Host;".to_owned()),
                IrType::Ref("Ljava/lang/String;".to_owned()),
                IrType::Ref("Ljava/lang/String;".to_owned()),
                IrType::Ref("Ljava/lang/CharSequence;".to_owned()),
                IrType::Ref("Ljava/lang/Object;".to_owned()),
            ],
            ins_size: 2,
        };

        let res = allocate_registers(&method);
        assert_ne!(
            res.val_to_reg[3], res.val_to_reg[2],
            "live source ValueId(2) must not be overwritten by CheckCast dst ValueId(3)"
        );
        assert_eq!(
            res.val_to_reg[4], res.val_to_reg[3],
            "dead CheckCast input ValueId(3) can coalesce with ValueId(4)"
        );
    }

    #[test]
    fn catch_handler_keeps_pre_throw_value_live_even_when_redefined_after_throw_in_try_block() {
        // CFG with RPO [0, 1, 2, 3]:
        //   Block 0 -> Block 1
        //   Block 1 (try): invokes helper (may throw to Block 2), uses v2, redefines v0 = v1 -> Block 3
        //   Block 2 (catch): returns v0
        //   Block 3 (latch): defines v0 -> Block 1 (loop)
        // Without `def_before_throw`, `defs[1]` containing `v0` killed `v0` at Block 1 entry,
        // confining `v0` to `[block_2_start, block_3_end]` so it missed Block 1 and coalesced with `v2`!
        let method = IrMethod {
            access_flags: 0x0009,
            name: "catchLive".to_owned(),
            descriptor: "()I".to_owned(),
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
                            insn: IrInsn::ConstInt {
                                dst: ValueId(0),
                                value: 11,
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::ConstInt {
                                dst: ValueId(1),
                                value: 22,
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
                            insn: IrInsn::ConstInt {
                                dst: ValueId(2),
                                value: 33,
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Invoke {
                                dst: None,
                                kind: r8x_ir::DexInvokeKind::Static,
                                owner: "test/Helper".to_owned(),
                                name: "ping".to_owned(),
                                descriptor: "(I)V".to_owned(),
                                args: vec![ValueId(2)],
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Copy {
                                dst: ValueId(0),
                                src: ValueId(1),
                                kind: RegKind::Prim32,
                            },
                        },
                    ],
                    terminator: Terminator::IfZero {
                        cond: r8x_ir::CmpCond::Eq,
                        value: ValueId(2),
                        is_ref: false,
                        true_bb: BlockId(3),
                        false_bb: BlockId(3),
                        line: None,
                    },
                    catch_handlers: vec![r8x_ir::CatchHandler {
                        catch_type: None,
                        target_bb: BlockId(2),
                    }],
                },
                BasicBlock {
                    id: BlockId(2),
                    insns: vec![Stmt {
                        line: None,
                        insn: IrInsn::MoveException {
                            dst: ValueId(3),
                            ty: IrType::Ref("Ljava/lang/Throwable;".to_owned()),
                        },
                    }],
                    terminator: Terminator::Return(Some(ValueId(0)), None),
                    catch_handlers: Vec::new(),
                },
                BasicBlock {
                    id: BlockId(3),
                    insns: vec![Stmt {
                        line: None,
                        insn: IrInsn::ConstInt {
                            dst: ValueId(0),
                            value: 44,
                        },
                    }],
                    terminator: Terminator::Goto(BlockId(1)),
                    catch_handlers: Vec::new(),
                },
            ],
            value_types: vec![
                IrType::Int,
                IrType::Int,
                IrType::Int,
                IrType::Ref("Ljava/lang/Throwable;".to_owned()),
            ],
            ins_size: 0,
        };

        let res = allocate_registers(&method);
        assert_ne!(
            res.val_to_reg[0], res.val_to_reg[2],
            "v0 live across try block for catch handler must not share a register with v2 in try block"
        );
        assert_ne!(
            res.val_to_reg[0], res.val_to_reg[3],
            "v0 read by catch handler must not share a register with MoveException v3"
        );
    }

    #[test]
    fn coalesces_branch_join_copies_and_keeps_method_under_16_regs() {
        // Models the branch-join copy pattern observed in `LcLR;`:
        // v5, v6 live across branch; both branches emit `v9 = Copy(v5); v10 = Copy(v6); v11 = Copy(v8|v7)`.
        let method = IrMethod {
            access_flags: 0x0009,
            name: "joinCopies".to_owned(),
            descriptor: "(Ljava/lang/Object;I)Ljava/lang/Object;".to_owned(),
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
                            insn: IrInsn::GetField {
                                dst: ValueId(5),
                                object: ValueId(0),
                                owner: "test/A".to_owned(),
                                name: "f1".to_owned(),
                                descriptor: "Ljava/lang/Object;".to_owned(),
                                kind: RegKind::Ref,
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::GetField {
                                dst: ValueId(6),
                                object: ValueId(0),
                                owner: "test/A".to_owned(),
                                name: "f2".to_owned(),
                                descriptor: "Ljava/lang/Object;".to_owned(),
                                kind: RegKind::Ref,
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::GetField {
                                dst: ValueId(7),
                                object: ValueId(0),
                                owner: "test/A".to_owned(),
                                name: "f3".to_owned(),
                                descriptor: "Ljava/lang/Object;".to_owned(),
                                kind: RegKind::Ref,
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::GetField {
                                dst: ValueId(8),
                                object: ValueId(0),
                                owner: "test/A".to_owned(),
                                name: "f4".to_owned(),
                                descriptor: "Ljava/lang/Object;".to_owned(),
                                kind: RegKind::Ref,
                            },
                        },
                    ],
                    terminator: Terminator::IfZero {
                        cond: r8x_ir::CmpCond::Eq,
                        value: ValueId(1),
                        is_ref: false,
                        true_bb: BlockId(1),
                        false_bb: BlockId(2),
                        line: None,
                    },
                    catch_handlers: Vec::new(),
                },
                BasicBlock {
                    id: BlockId(1),
                    insns: vec![
                        Stmt {
                            line: None,
                            insn: IrInsn::Copy {
                                dst: ValueId(2),
                                src: ValueId(5),
                                kind: RegKind::Ref,
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Copy {
                                dst: ValueId(3),
                                src: ValueId(6),
                                kind: RegKind::Ref,
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Copy {
                                dst: ValueId(4),
                                src: ValueId(8),
                                kind: RegKind::Ref,
                            },
                        },
                    ],
                    terminator: Terminator::Goto(BlockId(3)),
                    catch_handlers: Vec::new(),
                },
                BasicBlock {
                    id: BlockId(2),
                    insns: vec![
                        Stmt {
                            line: None,
                            insn: IrInsn::Copy {
                                dst: ValueId(2),
                                src: ValueId(5),
                                kind: RegKind::Ref,
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Copy {
                                dst: ValueId(3),
                                src: ValueId(6),
                                kind: RegKind::Ref,
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Copy {
                                dst: ValueId(4),
                                src: ValueId(7),
                                kind: RegKind::Ref,
                            },
                        },
                    ],
                    terminator: Terminator::Goto(BlockId(3)),
                    catch_handlers: Vec::new(),
                },
                BasicBlock {
                    id: BlockId(3),
                    insns: vec![Stmt {
                        line: None,
                        insn: IrInsn::Invoke {
                            dst: Some(ValueId(9)),
                            kind: r8x_ir::DexInvokeKind::Static,
                            owner: "test/A".to_owned(),
                            name: "combine".to_owned(),
                            descriptor: "(Ljava/lang/Object;Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;".to_owned(),
                            args: vec![ValueId(2), ValueId(3), ValueId(4)],
                        },
                    }],
                    terminator: Terminator::Return(Some(ValueId(9)), None),
                    catch_handlers: Vec::new(),
                },
            ],
            value_types: vec![
                IrType::Ref("Ljava/lang/Object;".to_owned()),
                IrType::Int,
                IrType::Ref("Ljava/lang/Object;".to_owned()),
                IrType::Ref("Ljava/lang/Object;".to_owned()),
                IrType::Ref("Ljava/lang/Object;".to_owned()),
                IrType::Ref("Ljava/lang/Object;".to_owned()),
                IrType::Ref("Ljava/lang/Object;".to_owned()),
                IrType::Ref("Ljava/lang/Object;".to_owned()),
                IrType::Ref("Ljava/lang/Object;".to_owned()),
                IrType::Ref("Ljava/lang/Object;".to_owned()),
            ],
            ins_size: 2,
        };

        let res = allocate_registers(&method);
        assert_eq!(res.val_to_reg[2], res.val_to_reg[5]);
        assert_eq!(res.val_to_reg[3], res.val_to_reg[6]);
        assert!(res.registers_size <= 16, "regs={} exceeded 16", res.registers_size);
        assert_eq!(res.low_scratch, 0);
    }

    #[test]
    fn places_range_outs_above_locals_so_hot_locals_stay_below_16() {
        let mut insns = Vec::new();
        for i in 0..8usize {
            insns.push(Stmt {
                line: None,
                insn: IrInsn::ConstInt {
                    dst: ValueId(i as u32),
                    value: i as i32,
                },
            });
        }
        // Extra simultaneous live locals (>16 total) + an 8-arg invoke.
        for i in 8..16usize {
            insns.push(Stmt {
                line: None,
                insn: IrInsn::ConstInt {
                    dst: ValueId(i as u32),
                    value: 100 + i as i32,
                },
            });
        }
        // Repeatedly use ValueId(0) and ValueId(1) in Binary + IfCmp so they have high u4_weight.
        for _ in 0..3 {
            insns.push(Stmt {
                line: None,
                insn: IrInsn::Binary {
                    dst: ValueId(0),
                    op: BinOp::Add,
                    kind: r8x_ir::PrimKind::Int,
                    lhs: ValueId(0),
                    rhs: ValueId(1),
                },
            });
        }
        insns.push(Stmt {
            line: None,
            insn: IrInsn::Invoke {
                dst: None,
                kind: r8x_ir::DexInvokeKind::Static,
                owner: "test/Big".to_owned(),
                name: "many".to_owned(),
                descriptor: "(IIIIIIII)V".to_owned(),
                args: (0..8).map(|i| ValueId(i as u32)).collect(),
            },
        });
        let sum_acc = ValueId(16);
        insns.push(Stmt {
            line: None,
            insn: IrInsn::Copy {
                dst: sum_acc,
                src: ValueId(8),
                kind: RegKind::Prim32,
            },
        });
        for i in 9..16usize {
            insns.push(Stmt {
                line: None,
                insn: IrInsn::Binary {
                    dst: sum_acc,
                    op: BinOp::Add,
                    kind: r8x_ir::PrimKind::Int,
                    lhs: sum_acc,
                    rhs: ValueId(i as u32),
                },
            });
        }

        let method = IrMethod {
            access_flags: 0x0009,
            name: "big".to_owned(),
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
                insns,
                terminator: Terminator::Return(Some(sum_acc), None),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![IrType::Int; 17],
            ins_size: 0,
        };

        let res = allocate_registers(&method);
        assert!(res.low_scratch <= 4);
        assert!(res.val_to_reg[0] < 16 && res.val_to_reg[1] < 16);
        assert!(
            res.range_base >= res.low_scratch + 16,
            "range_base={} must sit above locals",
            res.range_base
        );
        assert_eq!(res.outs_size, 8);
    }

    #[test]
    fn preserves_distinct_regs_for_loop_carried_copy() {
        // Entry defines one=1, a=0, b=1 -> Loop BB1: prev = b; next = a + b; a = b; b = next -> BB2 returns prev
        // Since `b` is redefined (`b = next`) while `prev` (= old `b`) stays live into Return, `prev` and `b` interfere!
        let method = IrMethod {
            access_flags: 0x0009,
            name: "loopCopy".to_owned(),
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
                            insn: IrInsn::ConstInt {
                                dst: ValueId(1),
                                value: 0,
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::ConstInt {
                                dst: ValueId(2),
                                value: 1,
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
                            insn: IrInsn::Copy {
                                dst: ValueId(3), // prev = b
                                src: ValueId(2),
                                kind: RegKind::Prim32,
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Binary {
                                dst: ValueId(4), // next = a + b
                                op: BinOp::Add,
                                kind: r8x_ir::PrimKind::Int,
                                lhs: ValueId(1),
                                rhs: ValueId(2),
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Copy {
                                dst: ValueId(1), // a = b
                                src: ValueId(2),
                                kind: RegKind::Prim32,
                            },
                        },
                        Stmt {
                            line: None,
                            insn: IrInsn::Copy {
                                dst: ValueId(2), // b = next
                                src: ValueId(4),
                                kind: RegKind::Prim32,
                            },
                        },
                    ],
                    terminator: Terminator::IfZero {
                        cond: r8x_ir::CmpCond::Eq,
                        value: ValueId(0),
                        is_ref: false,
                        true_bb: BlockId(2),
                        false_bb: BlockId(1),
                        line: None,
                    },
                    catch_handlers: Vec::new(),
                },
                BasicBlock {
                    id: BlockId(2),
                    insns: Vec::new(),
                    terminator: Terminator::Return(Some(ValueId(3)), None),
                    catch_handlers: Vec::new(),
                },
            ],
            value_types: vec![IrType::Int; 5],
            ins_size: 1,
        };

        let res = allocate_registers(&method);
        assert_ne!(
            res.val_to_reg[3], res.val_to_reg[2],
            "loop-carried copy `prev = b` must not coalesce with redefined `b`"
        );
    }

    #[test]
    fn zero_value_void_method_keeps_rpo_blocks_for_return_void() {
        let method = IrMethod {
            access_flags: 0x0009,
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
                insns: Vec::new(),
                terminator: Terminator::Return(None, None),
                catch_handlers: Vec::new(),
            }],
            value_types: Vec::new(),
            ins_size: 0,
        };

        let res = allocate_registers(&method);
        assert_eq!(res.rpo_blocks, vec![BlockId(0)]);
        assert_eq!(res.registers_size, 0);
    }

    #[test]
    fn wide_copy_never_assigns_half_overlapping_register_pair() {
        // Models `dpY.invokeSuspend`:
        // v0 (Ref) occupies r0
        // va (Long): live from ConstLong(10) through Copy `vb = va` until `cmp = CmpLong(va, v_zero)`
        // vb (Long): copied from `va`, stays live across `cmp` until Return(vb)
        // Because `cmp` (Int) interferes with `vb` (occupying e.g. r1) while `va` dies at CmpLong,
        // `va` might be colored `[1, 2]` while `vb` cannot reuse `1` (`[2, 3]` half-overlaps `va`!).
        let method = IrMethod {
            access_flags: 0x0009,
            name: "wideHalf".to_owned(),
            descriptor: "()J".to_owned(),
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
                        insn: IrInsn::ConstNull { dst: ValueId(0) }, // r0
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::ConstLong {
                            dst: ValueId(1), // va
                            value: 10,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::Copy {
                            dst: ValueId(2), // vb = va while va stays live
                            src: ValueId(1),
                            kind: RegKind::Wide64,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::ConstLong {
                            dst: ValueId(3), // zero
                            value: 0,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::CmpLong {
                            dst: ValueId(4), // cmp interferes with vb, NOT va
                            lhs: ValueId(1),
                            rhs: ValueId(3),
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::PutStatic {
                            src: ValueId(4),
                            owner: "test/W".to_owned(),
                            name: "flag".to_owned(),
                            descriptor: "I".to_owned(),
                            kind: RegKind::Prim32,
                        },
                    },
                    Stmt {
                        line: None,
                        insn: IrInsn::PutStatic {
                            src: ValueId(0),
                            owner: "test/W".to_owned(),
                            name: "obj".to_owned(),
                            descriptor: "Ljava/lang/Object;".to_owned(),
                            kind: RegKind::Ref,
                        },
                    },
                ],
                terminator: Terminator::Return(Some(ValueId(2)), None),
                catch_handlers: Vec::new(),
            }],
            value_types: vec![
                IrType::Ref("Ljava/lang/Object;".to_owned()),
                IrType::Long,
                IrType::Long,
                IrType::Long,
                IrType::Int,
            ],
            ins_size: 0,
        };

        let res = allocate_registers(&method);
        let ra = res.val_to_reg[1];
        let rb = res.val_to_reg[2];
        assert_ne!(
            ra.abs_diff(rb),
            1,
            "Wide64 Copy pair va={ra} and vb={rb} must not half-overlap!"
        );
    }

    #[test]
    fn promotes_hot_high_param_to_low_reg_with_prologue_move() {
        // Method with frame > 16 regs (20 live locals) where incoming param `ValueId(0)` has 4
        // 4-bit-requiring uses (`GetField` + 3 `Binary`/`Invoke` uses) -> promoted to < 16!
        let mut insns = vec![Stmt {
            line: None,
            insn: IrInsn::Param {
                dst: ValueId(0),
                slot_offset: 0,
                ty: IrType::Int,
            },
        }];
        let mut vtypes = vec![IrType::Int];
        // Create 20 overlapping live locals so `registers_size > 16` (`low_scratch = 4`, `param_base >= 24`).
        for i in 1..=20u32 {
            vtypes.push(IrType::Int);
            insns.push(Stmt {
                line: None,
                insn: IrInsn::ConstInt {
                    dst: ValueId(i),
                    value: i as i32,
                },
            });
        }
        // Use all 20 locals near end so all interfere simultaneously.
        let mut cur = ValueId(0);
        for k in 0..4 {
            let next_v = ValueId(vtypes.len() as u32);
            vtypes.push(IrType::Int);
            insns.push(Stmt {
                line: None,
                insn: IrInsn::Binary {
                    dst: next_v,
                    op: BinOp::Add,
                    kind: r8x_ir::PrimKind::Int,
                    lhs: ValueId(0),
                    rhs: ValueId(1 + k),
                },
            });
            cur = next_v;
        }
        for i in 1..=20u32 {
            let next_v = ValueId(vtypes.len() as u32);
            vtypes.push(IrType::Int);
            insns.push(Stmt {
                line: None,
                insn: IrInsn::Binary {
                    dst: next_v,
                    op: BinOp::Add,
                    kind: r8x_ir::PrimKind::Int,
                    lhs: cur,
                    rhs: ValueId(i),
                },
            });
            cur = next_v;
        }
        let method = IrMethod {
            access_flags: 0x0009,
            name: "hotParam".to_owned(),
            descriptor: "(I)I".to_owned(),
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
                terminator: Terminator::Return(Some(cur), None),
                catch_handlers: Vec::new(),
            }],
            value_types: vtypes,
            ins_size: 1,
        };

        let res = allocate_registers(&method);
        assert!(res.low_scratch > 0, "expected >16 frame");
        assert!(
            res.val_to_reg[0] < 16,
            "hot param ValueId(0) must be promoted to < 16, got v{}",
            res.val_to_reg[0]
        );
        assert_eq!(
            res.param_entry_moves,
            vec![(res.val_to_reg[0], res.registers_size - 1, RegKind::Prim32)]
        );
    }

    #[test]
    fn reuses_dead_local_slots_for_range_invoke_keeping_frame_under_16_regs() {
        // Phase 1: 8 locals v0..v7 summed into live_a (v14);
        // Phase 2: 6 args a0..a5 passed to 6-arg Invoke alongside live_a + live_b (10 distinct locals total,
        // wait: only 8 live at invoke = 6 args + 2 live-across!). With live-aware range_base placement,
        // dead phase-1 locals reuse phase-1 slots for [range_base .. range_base + 6), keeping regs <= 16!
        let mut insns = Vec::new();
        let mut vtypes = Vec::new();
        // Params: p0, p1 (2 slots -> ValueId 0, 1)
        for slot in 0..2u16 {
            insns.push(Stmt {
                line: None,
                insn: IrInsn::Param {
                    dst: ValueId(vtypes.len() as u32),
                    slot_offset: slot,
                    ty: IrType::Int,
                },
            });
            vtypes.push(IrType::Int);
        }
        // 8 phase-1 simultaneous locals: ValueId 2..10
        let p1_start = vtypes.len() as u32;
        for i in 0..8 {
            insns.push(Stmt {
                line: None,
                insn: IrInsn::ConstInt {
                    dst: ValueId(vtypes.len() as u32),
                    value: 100 + i,
                },
            });
            vtypes.push(IrType::Int);
        }
        // Keep 2 locals (live_a, live_b) alive across the 6-arg invoke by summing phase-1 locals
        let live_a = ValueId(vtypes.len() as u32);
        vtypes.push(IrType::Int);
        insns.push(Stmt {
            line: None,
            insn: IrInsn::Binary {
                dst: live_a,
                op: BinOp::Add,
                kind: r8x_ir::PrimKind::Int,
                lhs: ValueId(p1_start),
                rhs: ValueId(p1_start + 1),
            },
        });
        let live_b = ValueId(vtypes.len() as u32);
        vtypes.push(IrType::Int);
        insns.push(Stmt {
            line: None,
            insn: IrInsn::Binary {
                dst: live_b,
                op: BinOp::Add,
                kind: r8x_ir::PrimKind::Int,
                lhs: ValueId(p1_start + 2),
                rhs: ValueId(p1_start + 3),
            },
        });
        let mut sink_acc = live_a;
        for i in 4..8 {
            let nxt = ValueId(vtypes.len() as u32);
            vtypes.push(IrType::Int);
            insns.push(Stmt {
                line: None,
                insn: IrInsn::Binary {
                    dst: nxt,
                    op: BinOp::Add,
                    kind: r8x_ir::PrimKind::Int,
                    lhs: sink_acc,
                    rhs: ValueId(p1_start + i),
                },
            });
            sink_acc = nxt;
        }
        // Phase 2: 6 args (ValueId a0..a5) created after phase-1 locals died, plus live_a & live_b & sink_acc
        let arg_start = vtypes.len() as u32;
        for i in 0..6 {
            insns.push(Stmt {
                line: None,
                insn: IrInsn::ConstInt {
                    dst: ValueId(vtypes.len() as u32),
                    value: 200 + i,
                },
            });
            vtypes.push(IrType::Int);
        }
        let inv_args: Vec<ValueId> = (0..6).map(|i| ValueId(arg_start + i)).collect();
        insns.push(Stmt {
            line: None,
            insn: IrInsn::Invoke {
                dst: None,
                kind: r8x_ir::DexInvokeKind::Static,
                owner: "test/R".to_owned(),
                name: "six".to_owned(),
                descriptor: "(IIIIII)V".to_owned(),
                args: inv_args.clone(),
            },
        });
        // Use live_b, sink_acc, p0, p1 after the invoke so live_b and sink_acc were live across it.
        let t1 = ValueId(vtypes.len() as u32);
        vtypes.push(IrType::Int);
        insns.push(Stmt {
            line: None,
            insn: IrInsn::Binary {
                dst: t1,
                op: BinOp::Add,
                kind: r8x_ir::PrimKind::Int,
                lhs: sink_acc,
                rhs: live_b,
            },
        });
        let t2 = ValueId(vtypes.len() as u32);
        vtypes.push(IrType::Int);
        insns.push(Stmt {
            line: None,
            insn: IrInsn::Binary {
                dst: t2,
                op: BinOp::Add,
                kind: r8x_ir::PrimKind::Int,
                lhs: t1,
                rhs: ValueId(0),
            },
        });
        let t3 = ValueId(vtypes.len() as u32);
        vtypes.push(IrType::Int);
        insns.push(Stmt {
            line: None,
            insn: IrInsn::Binary {
                dst: t3,
                op: BinOp::Add,
                kind: r8x_ir::PrimKind::Int,
                lhs: t2,
                rhs: ValueId(1),
            },
        });

        let method = IrMethod {
            access_flags: 0x0009,
            name: "rangeReuse".to_owned(),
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
                insns,
                terminator: Terminator::Return(Some(t3), None),
                catch_handlers: Vec::new(),
            }],
            value_types: vtypes,
            ins_size: 2,
        };

        let res = allocate_registers(&method);
        assert!(
            res.registers_size <= 16,
            "expected registers_size <= 16 by reusing dead slots for range_base, got {} (low_scratch={}, range_base={})",
            res.registers_size,
            res.low_scratch,
            res.range_base
        );
        assert_eq!(res.low_scratch, 0);
        let range_end = res.range_base + 6;
        for &v in inv_args.iter().chain(&[live_b, sink_acc]) {
            let r = res.val_to_reg[v.0 as usize];
            assert!(
                r < res.range_base || r >= range_end,
                "live/arg value {v:?} at v{r} must not overlap range window [{}..{})",
                res.range_base,
                range_end
            );
        }
    }
}
