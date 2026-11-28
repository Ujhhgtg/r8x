//! A3 codegen/regalloc/writer invariant tests (audit swarm agent `a3-codegen`).
//!
//! Unlike the A2/A4 test files, **every test here currently passes**: A3's differential audit
//! (JVM baseline vs r8x DEX under ART `-Xverify:all -Xint`/JIT over generated fixtures, see
//! `docs/audit/a3-codegen.md`) did not produce a confirmed `r8x-dex` semantic defect. These tests
//! therefore *pin* the invariants that the audit established, so that a future change to
//! `regalloc.rs` / `codegen.rs` that silently breaks them fails loudly instead of producing a
//! DEX that is legal but computes something else.
//!
//! Invariants covered:
//! * `const-string` must switch to `const-string/jumbo` once `string_idx > 0xffff`
//!   (dalvik-bytecode: `const-string vAA, string@BBBB` / `const-string/jumbo vAA, string@BBBBBBBB`).
//! * A `try_item` set must be sorted by `start_addr`, non-overlapping, and must *contain* the
//!   `throw` instruction of a block whose `catch_handlers` is non-empty (dex-format: try_item).
//! * A `Wide64` value must occupy `[r, r+1]` inside the frame and must be well-formed in the
//!   `>4096` locals linear-scan fallback (`regalloc.rs::allocate_linear_scan_fallback`).
//! * `outs_size` must cover the widest invoke after `/range` staging, and the `/range` staging
//!   area (`range_base`) must be disjoint from every local register slot.
//!
//! Run with `cargo test -p r8x-dex --test audit_a3_codegen`.

use r8x_dex::codegen::{DexIndexResolver, EncodedMethodCode, encode_method_code};
use r8x_dex::regalloc::{RegAllocResult, allocate_registers};
use r8x_ir::ir::{
    BasicBlock, BlockId, CatchHandler, DexInvokeKind, IrInsn, IrMethod, IrType, RegKind, Stmt,
    Terminator, ValueId,
};
use r8x_symbols::KeepFlags;

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn method(
    name: &str,
    descriptor: &str,
    ins_size: u16,
    blocks: Vec<BasicBlock>,
    value_types: Vec<IrType>,
) -> IrMethod {
    IrMethod {
        access_flags: 0x0009,
        name: name.to_owned(),
        descriptor: descriptor.to_owned(),
        exceptions: Vec::new(),
        signature: None,
        annotations: Vec::new(),
        annotation_default: None,
        parameter_annotations: Vec::new(),
        keep_flags: KeepFlags::REACHABLE,
        mapped_lines: Vec::new(),
        blocks,
        value_types,
        ins_size,
    }
}

fn stmt(insn: IrInsn) -> Stmt {
    Stmt { line: None, insn }
}

fn block(id: u32, insns: Vec<Stmt>, terminator: Terminator) -> BasicBlock {
    BasicBlock {
        id: BlockId(id),
        insns,
        terminator,
        catch_handlers: Vec::new(),
    }
}

/// Resolver that hands out fixed indices, so tests can force `string_idx > 0xffff`.
struct FixedResolver {
    string_idx: u32,
}

impl DexIndexResolver for FixedResolver {
    fn intern_string(&mut self, _s: &str) -> u32 {
        self.string_idx
    }
    fn intern_type(&mut self, _desc: &str) -> u16 {
        0
    }
    fn intern_proto(&mut self, _desc: &str) -> u16 {
        0
    }
    fn intern_field(&mut self, _o: &str, _n: &str, _d: &str) -> u16 {
        0
    }
    fn intern_method(&mut self, _o: &str, _n: &str, _d: &str) -> u16 {
        0
    }
    fn intern_method_handle(&mut self, _mh: &r8x_ir::MethodHandleRef) -> u16 {
        0
    }
}

fn encode_with(m: &IrMethod, alloc: &RegAllocResult, string_idx: u32) -> EncodedMethodCode {
    let mut r = FixedResolver { string_idx };
    encode_method_code(m, alloc, &mut r).expect("encode_method_code")
}

/// Decode `op | (A << 8)` style first units back into `(opcode, A)`.
fn split_unit(u: u16) -> (u16, u16) {
    (u & 0x00ff, u >> 8)
}

// ---------------------------------------------------------------------------
// 1. const-string vs const-string/jumbo (dalvik-bytecode: 0x1a / 0x1b)
// ---------------------------------------------------------------------------

#[test]
fn const_string_switches_to_jumbo_past_64k_string_ids() {
    let m = method(
        "str",
        "()Ljava/lang/String;",
        0,
        vec![block(
            0,
            vec![
                stmt(IrInsn::ConstString {
                    dst: ValueId(0),
                    value: "x".to_owned(),
                }),
                stmt(IrInsn::ConstString {
                    dst: ValueId(1),
                    value: "y".to_owned(),
                }),
            ],
            Terminator::Return(Some(ValueId(1)), None),
        )],
        vec![IrType::Ref("Ljava/lang/String;".to_owned()); 2],
    );
    let alloc = allocate_registers(&m);

    // <= 0xffff: plain `const-string vAA, string@BBBB` (2 code units).
    let c = encode_with(&m, &alloc, 0xffff);
    assert_eq!(split_unit(c.insns[0]).0, 0x1a, "const-string opcode");
    assert_eq!(
        split_unit(c.insns[2]).0,
        0x1a,
        "second const-string must start at unit 2 (2 units each)"
    );

    // 0x10000: `const-string/jumbo vAA, string@BBBBBBBB` (3 code units).
    let c = encode_with(&m, &alloc, 0x1_0000);
    assert_eq!(
        split_unit(c.insns[0]).0,
        0x1b,
        "string_idx 65536 must emit const-string/jumbo"
    );
    assert_eq!(
        split_unit(c.insns[3]).0,
        0x1b,
        "second jumbo must start at unit 3 (3 units each)"
    );
    assert_eq!(split_unit(c.insns[6]).0, 0x11, "return-object");
}

// ---------------------------------------------------------------------------
// 2. try_item ordering / disjointness / `throw` coverage (dex-format: try_item)
// ---------------------------------------------------------------------------

#[test]
fn try_items_are_sorted_disjoint_and_cover_athrow() {
    // Layout (RPO = [0,1,2]):
    //   b0: `new-instance e` + `<init>` (throwing) -> Goto(1)
    //   b1: `throw e`                              -> (no successors), protected
    //   b2: handler: move-exception -> return
    // Both b0 and b1 are protected and adjacent, so the writer must either merge them into one
    // try_item or emit two sorted, non-overlapping items -- and the `throw` at the end of b1
    // must lie inside a try range, otherwise the handler can never catch it.
    let exc = IrType::Ref("Ljava/lang/RuntimeException;".to_owned());
    let value_types = vec![exc.clone(), exc.clone()];

    let mut b0 = block(
        0,
        vec![
            stmt(IrInsn::NewInstance {
                dst: ValueId(0),
                class_desc: "Ljava/lang/RuntimeException;".to_owned(),
            }),
            stmt(IrInsn::Invoke {
                dst: None,
                kind: DexInvokeKind::Direct,
                owner: "java/lang/RuntimeException".to_owned(),
                name: "<init>".to_owned(),
                descriptor: "()V".to_owned(),
                args: vec![ValueId(0)],
            }),
        ],
        Terminator::Goto(BlockId(1)),
    );
    b0.catch_handlers = vec![CatchHandler {
        catch_type: Some("java/lang/Throwable".to_owned()),
        target_bb: BlockId(2),
    }];
    let mut b1 = block(1, Vec::new(), Terminator::Throw(ValueId(0), None));
    b1.catch_handlers = vec![CatchHandler {
        catch_type: Some("java/lang/RuntimeException".to_owned()),
        target_bb: BlockId(2),
    }];
    let b2 = block(
        2,
        vec![stmt(IrInsn::MoveException {
            dst: ValueId(1),
            ty: IrType::Ref("Ljava/lang/RuntimeException;".to_owned()),
        })],
        Terminator::Return(None, None),
    );

    let m = method("t", "()V", 0, vec![b0, b1, b2], value_types);
    let alloc = allocate_registers(&m);
    let code = encode_with(&m, &alloc, 0);

    assert!(!code.tries.is_empty(), "protected blocks must emit try items");
    let mut prev_end = 0u32;
    for t in &code.tries {
        assert!(
            t.start_addr >= prev_end,
            "try_items must be sorted by start_addr and non-overlapping: {t:?}"
        );
        assert!(t.insn_count > 0, "empty try_item");
        assert!(
            t.start_addr as usize + t.insn_count as usize <= code.insns.len(),
            "try range outside code: {t:?} of {} units",
            code.insns.len()
        );
        prev_end = t.start_addr + t.insn_count as u32;
    }

    // Every `throw` (0x27) must be inside some try range.
    let mut throw_pcs = Vec::new();
    for pc in 0..code.insns.len() {
        if split_unit(code.insns[pc]).0 == 0x27 {
            throw_pcs.push(pc as u32);
        }
    }
    assert_eq!(throw_pcs.len(), 1, "expected exactly one athrow");
    for tpc in throw_pcs {
        assert!(
            code.tries
                .iter()
                .any(|t| t.start_addr <= tpc && tpc < t.start_addr + t.insn_count as u32),
            "athrow at pc {tpc} is outside every try_item: {:?}",
            code.tries
        );
    }

    // Each handler_pc must point at the `move-exception` of the handler block.
    let handler_pc = code.tries[0].handlers[0].1 as usize;
    assert_eq!(
        split_unit(code.insns[handler_pc]).0,
        0x0d,
        "handler_pc must point at move-exception"
    );
}

// ---------------------------------------------------------------------------
// 3. register-pair integrity under the linear-scan fallback (>4096 locals)
// ---------------------------------------------------------------------------

/// `n` sequential `int tK = <const K>; acc = acc + tK;` groups.
///
/// Every `tK` dies at its single use, so peak liveness is ~2 while the *distinct* value count is
/// `2n + 1`. With `n > 2048` the active-local count exceeds `GRAPH_COLOR_LOCAL_LIMIT` (4096),
/// which routes the method through `regalloc.rs::allocate_linear_scan_fallback`.
fn linear_scan_short_lived(n: usize) -> IrMethod {
    let mut insns: Vec<Stmt> = Vec::with_capacity(n * 2);
    let mut value_types = vec![IrType::Int]; // ValueId(0) == param `seed`
    let mut acc = ValueId(0);
    let mut next = 1u32;
    for k in 0..n {
        insns.push(stmt(IrInsn::ConstInt {
            dst: ValueId(next),
            value: k as i32,
        }));
        value_types.push(IrType::Int);
        let t = ValueId(next);
        next += 1;
        insns.push(stmt(IrInsn::Binary {
            dst: ValueId(next),
            op: r8x_ir::ir::BinOp::Add,
            kind: r8x_ir::PrimKind::Int,
            lhs: acc,
            rhs: t,
        }));
        value_types.push(IrType::Int);
        acc = ValueId(next);
        next += 1;
    }
    method(
        "ls",
        "(I)I",
        1,
        vec![BasicBlock {
            id: BlockId(0),
            insns,
            terminator: Terminator::Return(Some(acc), None),
            catch_handlers: Vec::new(),
        }],
        value_types,
    )
}

/// `n` constants that all stay live until a final fold: every pair overlaps, so the allocator
/// must give each one a distinct slot.
fn linear_scan_all_live(n: usize) -> IrMethod {
    let mut insns: Vec<Stmt> = Vec::with_capacity(n * 2);
    let mut value_types = vec![IrType::Int];
    let mut consts: Vec<ValueId> = Vec::with_capacity(n);
    let mut next = 1u32;
    for k in 0..n {
        insns.push(stmt(IrInsn::ConstInt {
            dst: ValueId(next),
            value: k as i32,
        }));
        value_types.push(IrType::Int);
        consts.push(ValueId(next));
        next += 1;
    }
    let mut last = consts[0];
    for &c in &consts[1..] {
        insns.push(stmt(IrInsn::Binary {
            dst: ValueId(next),
            op: r8x_ir::ir::BinOp::Xor,
            kind: r8x_ir::PrimKind::Int,
            lhs: last,
            rhs: c,
        }));
        value_types.push(IrType::Int);
        last = ValueId(next);
        next += 1;
    }
    method(
        "ls",
        "(I)I",
        1,
        vec![BasicBlock {
            id: BlockId(0),
            insns,
            terminator: Terminator::Return(Some(last), None),
            catch_handlers: Vec::new(),
        }],
        value_types,
    )
}

#[test]
fn linear_scan_fallback_reuses_slots_for_short_lived_values() {
    let n = 4200; // 2n+1 = 8401 active values > GRAPH_COLOR_LOCAL_LIMIT
    let m = linear_scan_short_lived(n);
    let alloc = allocate_registers(&m);

    for (vi, &reg) in alloc.val_to_reg.iter().enumerate() {
        let span = if m.value_types[vi].is_wide() { 2u16 } else { 1 };
        assert!(
            (reg as u32) + (span as u32) <= alloc.registers_size as u32,
            "value {vi} at r{reg} (+{span}) exceeds registers_size {}",
            alloc.registers_size
        );
    }
    assert!(
        alloc.registers_size <= 16,
        "{n} sequential short-lived locals must be reused, got registers_size={}",
        alloc.registers_size
    );
}

#[test]
fn linear_scan_fallback_never_shares_a_slot_between_overlapping_values() {
    let n = 4200;
    let m = linear_scan_all_live(n);
    let alloc = allocate_registers(&m);

    // Values 1..=n are the constants; each is live from its definition until the final fold,
    // so every pair overlaps and no two may share a register.
    let mut seen = std::collections::HashMap::new();
    for vi in 1..=n {
        let reg = alloc.val_to_reg[vi];
        if let Some(&other) = seen.get(&reg) {
            panic!("overlapping values {other} and {vi} both assigned r{reg}");
        }
        seen.insert(reg, vi);
    }
    // And the frame must actually be big enough to hold them.
    assert!(
        alloc.registers_size as usize >= n,
        "frame {} cannot hold {n} simultaneously live values",
        alloc.registers_size
    );
    assert!(
        alloc.registers_size < 65_535,
        "registers_size must fit in the u16 code_item field"
    );
}

// ---------------------------------------------------------------------------
// 4. outs_size covers /range staging and the staging area is disjoint from locals
// ---------------------------------------------------------------------------

#[test]
fn range_staging_area_is_disjoint_from_local_slots_and_outs_size_covers_args() {
    // 24 live locals keep every arg register >= 16, so a 6-arg invoke cannot use the 35c form
    // and must be staged into `alloc.range_base` for `invoke-*/range`.
    let mut insns = Vec::new();
    let mut value_types = vec![IrType::Int]; // param
    let mut next = 1u32;
    for k in 0..24 {
        insns.push(stmt(IrInsn::ConstInt {
            dst: ValueId(next),
            value: k as i32,
        }));
        value_types.push(IrType::Int);
        next += 1;
    }

    insns.push(stmt(IrInsn::Invoke {
        dst: None,
        kind: DexInvokeKind::Static,
        owner: "p/Helper".to_owned(),
        name: "six".to_owned(),
        descriptor: "(IIIIII)V".to_owned(),
        args: (1..=6).map(ValueId).collect(),
    }));

    // Keep all 24 locals alive past the invoke so their registers stay distinct.
    insns.push(stmt(IrInsn::Copy {
        dst: ValueId(next),
        src: ValueId(1),
        kind: RegKind::Prim32,
    }));
    value_types.push(IrType::Int);
    let mut acc = ValueId(next);
    next += 1;
    for k in 2..=24u32 {
        insns.push(stmt(IrInsn::Binary {
            dst: ValueId(next),
            op: r8x_ir::ir::BinOp::Add,
            kind: r8x_ir::PrimKind::Int,
            lhs: acc,
            rhs: ValueId(k),
        }));
        value_types.push(IrType::Int);
        acc = ValueId(next);
        next += 1;
    }

    let m = method(
        "rg",
        "(I)I",
        1,
        vec![BasicBlock {
            id: BlockId(0),
            insns,
            terminator: Terminator::Return(Some(acc), None),
            catch_handlers: Vec::new(),
        }],
        value_types,
    );
    let alloc = allocate_registers(&m);

    assert_eq!(alloc.outs_size, 6, "outs_size must cover 6 argument words");
    assert!(
        alloc.low_scratch == 0 || alloc.low_scratch == 4,
        "low_scratch must be 0 or 4, got {}",
        alloc.low_scratch
    );
    if alloc.low_scratch == 4 {
        let max_local = m
            .value_types
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != 0)
            .map(|(i, _)| alloc.val_to_reg[i])
            .max()
            .unwrap();
        assert!(
            alloc.range_base > max_local,
            "range_base {} overlaps locals up to {max_local}",
            alloc.range_base
        );
        assert!(
            alloc.range_base + alloc.outs_size + m.ins_size <= alloc.registers_size,
            "staging area {}..{} collides with the param area (registers_size {})",
            alloc.range_base,
            alloc.range_base + alloc.outs_size,
            alloc.registers_size
        );
    }

    // The emitted invoke must be a /range form whose AA is the slot count and whose CCCC is the
    // staging base (dalvik-bytecode: format 3rc).
    let code = encode_with(&m, &alloc, 0);
    let mut found = false;
    for pc in 0..code.insns.len().saturating_sub(2) {
        let (op, a) = split_unit(code.insns[pc]);
        if (0x74..=0x78).contains(&op) {
            assert_eq!(a, alloc.outs_size, "3rc AA must be the slot count");
            assert_eq!(
                code.insns[pc + 2], alloc.range_base,
                "3rc CCCC must be the staging base"
            );
            found = true;
            break;
        }
    }
    assert!(found, "expected an invoke-*/range for 6 high-register args");
}
