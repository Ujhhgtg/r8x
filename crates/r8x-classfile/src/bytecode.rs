//! Full JVM `Code` attribute decoder (opcodes `0x00..=0xc9`, exception handlers, line numbers).

use crate::constant_pool::{ConstValue, ConstantPool, InvokeDynamicRef, MemberRef, Reader};
use crate::skeleton::{read_i32_at, read_u16_at, read_u32_at};
use anyhow::{Result, bail};
use std::ops::Range;

/// Element type tag for JVM `newarray` (`0xbc`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PrimitiveArrayType {
    Boolean = 4,
    Char = 5,
    Float = 6,
    Double = 7,
    Byte = 8,
    Short = 9,
    Int = 10,
    Long = 11,
}

impl PrimitiveArrayType {
    pub fn from_u8(raw: u8) -> Result<Self> {
        Ok(match raw {
            4 => Self::Boolean,
            5 => Self::Char,
            6 => Self::Float,
            7 => Self::Double,
            8 => Self::Byte,
            9 => Self::Short,
            10 => Self::Int,
            11 => Self::Long,
            other => bail!("invalid newarray atype {other}"),
        })
    }

    pub fn descriptor(self) -> &'static str {
        match self {
            Self::Boolean => "[Z",
            Self::Char => "[C",
            Self::Float => "[F",
            Self::Double => "[D",
            Self::Byte => "[B",
            Self::Short => "[S",
            Self::Int => "[I",
            Self::Long => "[J",
        }
    }
}

/// Decoded JVM exception table entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExceptionHandler {
    pub start_pc: u32,
    pub end_pc: u32,
    pub handler_pc: u32,
    pub catch_type: Option<String>,
}

/// Decoded `LineNumberTable` entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LineNumberEntry {
    pub start_pc: u32,
    pub line_number: u32,
}

/// Decoded JVM `Code` attribute.
#[derive(Clone, Debug)]
pub struct DecodedCode {
    pub max_stack: u16,
    pub max_locals: u16,
    pub code_len: u32,
    pub instructions: Vec<(u32, JvmInsn)>,
    pub exception_handlers: Vec<ExceptionHandler>,
    pub line_numbers: Vec<LineNumberEntry>,
}

/// Decoded JVM instruction with branch offsets resolved to bytecode PCs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JvmInsn {
    Nop,
    AconstNull,
    Iconst(i32),
    Lconst(i64),
    Fconst(u32),
    Dconst(u64),
    Ldc(ConstValue),
    Ldc2(ConstValue),

    Iload(u16),
    Lload(u16),
    Fload(u16),
    Dload(u16),
    Aload(u16),

    Iaload,
    Laload,
    Faload,
    Daload,
    Aaload,
    Baload,
    Caload,
    Saload,

    Istore(u16),
    Lstore(u16),
    Fstore(u16),
    Dstore(u16),
    Astore(u16),

    Iastore,
    Lastore,
    Fastore,
    Dastore,
    Aastore,
    Bastore,
    Castore,
    Sastore,

    Pop,
    Pop2,
    Dup,
    DupX1,
    DupX2,
    Dup2,
    Dup2X1,
    Dup2X2,
    Swap,

    Iadd,
    Ladd,
    Fadd,
    Dadd,
    Isub,
    Lsub,
    Fsub,
    Dsub,
    Imul,
    Lmul,
    Fmul,
    Dmul,
    Idiv,
    Ldiv,
    Fdiv,
    Ddiv,
    Irem,
    Lrem,
    Frem,
    Drem,
    Ineg,
    Lneg,
    Fneg,
    Dneg,
    Ishl,
    Lshl,
    Ishr,
    Lshr,
    Iushr,
    Lushr,
    Iand,
    Land,
    Ior,
    Lor,
    Ixor,
    Lxor,
    Iinc { index: u16, delta: i16 },

    I2l,
    I2f,
    I2d,
    L2i,
    L2f,
    L2d,
    F2i,
    F2l,
    F2d,
    D2i,
    D2l,
    D2f,
    I2b,
    I2c,
    I2s,

    Lcmp,
    Fcmpl,
    Fcmpg,
    Dcmpl,
    Dcmpg,

    Ifeq(u32),
    Ifne(u32),
    Iflt(u32),
    Ifge(u32),
    Ifgt(u32),
    Ifle(u32),
    IfIcmpeq(u32),
    IfIcmpne(u32),
    IfIcmplt(u32),
    IfIcmpge(u32),
    IfIcmpgt(u32),
    IfIcmple(u32),
    IfAcmpeq(u32),
    IfAcmpne(u32),
    Goto(u32),
    Jsr(u32),
    Ret(u16),
    TableSwitch {
        default_pc: u32,
        low: i32,
        targets: Vec<u32>,
    },
    LookupSwitch {
        default_pc: u32,
        pairs: Vec<(i32, u32)>,
    },

    Ireturn,
    Lreturn,
    Freturn,
    Dreturn,
    Areturn,
    Return,

    GetStatic(MemberRef),
    PutStatic(MemberRef),
    GetField(MemberRef),
    PutField(MemberRef),
    InvokeVirtual(MemberRef),
    InvokeSpecial(MemberRef),
    InvokeStatic(MemberRef),
    InvokeInterface(MemberRef),
    InvokeDynamic(InvokeDynamicRef),

    New(String),
    NewArray(PrimitiveArrayType),
    ANewArray(String),
    ArrayLength,
    AThrow,
    CheckCast(String),
    InstanceOf(String),
    MonitorEnter,
    MonitorExit,
    MultiANewArray { descriptor: String, dimensions: u8 },
    IfNull(u32),
    IfNonNull(u32),
}

/// Decode a method's `Code` attribute payload into structured instructions, handlers, and line info.
pub fn decode_code_attribute(class_bytes: &[u8], code_range: Range<usize>) -> Result<DecodedCode> {
    let cp = ConstantPool::parse(class_bytes)?;
    let code_payload = class_bytes
        .get(code_range.clone())
        .ok_or_else(|| anyhow::anyhow!("code_range {code_range:?} out of bounds"))?;

    let mut r = Reader::new(code_payload);
    let max_stack = r.read_u16()?;
    let max_locals = r.read_u16()?;
    let code_len = r.read_u32()?;
    let code = r.read_bytes(code_len as usize)?;

    let mut instructions = Vec::with_capacity(code.len() / 2);
    let mut pc = 0usize;
    while pc < code.len() {
        let cur_pc = pc as u32;
        let op = code[pc];
        let (insn, step) = decode_single_insn(op, code, pc, &cp)?;
        instructions.push((cur_pc, insn));
        pc += step;
    }

    let exc_count = r.read_u16()? as usize;
    let mut exception_handlers = Vec::with_capacity(exc_count);
    for _ in 0..exc_count {
        let start_pc = r.read_u16()? as u32;
        let end_pc = r.read_u16()? as u32;
        let handler_pc = r.read_u16()? as u32;
        let catch_idx = r.read_u16()?;
        let catch_type = cp.optional_class_name(catch_idx)?;
        exception_handlers.push(ExceptionHandler {
            start_pc,
            end_pc,
            handler_pc,
            catch_type,
        });
    }

    let mut line_numbers = Vec::new();
    let attrs_count = r.read_u16()? as usize;
    for _ in 0..attrs_count {
        let attr_name = cp.utf8(r.read_u16()?)?;
        let attr_len = r.read_u32()? as usize;
        let payload = r.read_bytes(attr_len)?;
        if attr_name == "LineNumberTable" {
            let mut lr = Reader::new(payload);
            let n = lr.read_u16()? as usize;
            line_numbers.reserve(n);
            for _ in 0..n {
                let start_pc = lr.read_u16()? as u32;
                let line_number = lr.read_u16()? as u32;
                line_numbers.push(LineNumberEntry {
                    start_pc,
                    line_number,
                });
            }
        }
    }

    Ok(DecodedCode {
        max_stack,
        max_locals,
        code_len,
        instructions,
        exception_handlers,
        line_numbers,
    })
}

fn decode_single_insn(
    op: u8,
    code: &[u8],
    pc: usize,
    cp: &ConstantPool<'_>,
) -> Result<(JvmInsn, usize)> {
    let insn = match op {
        0x00 => (JvmInsn::Nop, 1),
        0x01 => (JvmInsn::AconstNull, 1),
        0x02..=0x08 => (JvmInsn::Iconst((op as i32) - 3), 1),
        0x09 => (JvmInsn::Lconst(0), 1),
        0x0a => (JvmInsn::Lconst(1), 1),
        0x0b => (JvmInsn::Fconst(0.0f32.to_bits()), 1),
        0x0c => (JvmInsn::Fconst(1.0f32.to_bits()), 1),
        0x0d => (JvmInsn::Fconst(2.0f32.to_bits()), 1),
        0x0e => (JvmInsn::Dconst(0.0f64.to_bits()), 1),
        0x0f => (JvmInsn::Dconst(1.0f64.to_bits()), 1),
        0x10 => (JvmInsn::Iconst((read_u8_at(code, pc + 1)? as i8) as i32), 2),
        0x11 => (
            JvmInsn::Iconst((read_u16_at(code, pc + 1)? as i16) as i32),
            3,
        ),
        0x12 => {
            let idx = read_u8_at(code, pc + 1)? as u16;
            (JvmInsn::Ldc(cp.const_value(idx)?), 2)
        }
        0x13 => {
            let idx = read_u16_at(code, pc + 1)?;
            (JvmInsn::Ldc(cp.const_value(idx)?), 3)
        }
        0x14 => {
            let idx = read_u16_at(code, pc + 1)?;
            (JvmInsn::Ldc2(cp.const_value(idx)?), 3)
        }
        0x15 => (JvmInsn::Iload(read_u8_at(code, pc + 1)? as u16), 2),
        0x16 => (JvmInsn::Lload(read_u8_at(code, pc + 1)? as u16), 2),
        0x17 => (JvmInsn::Fload(read_u8_at(code, pc + 1)? as u16), 2),
        0x18 => (JvmInsn::Dload(read_u8_at(code, pc + 1)? as u16), 2),
        0x19 => (JvmInsn::Aload(read_u8_at(code, pc + 1)? as u16), 2),
        0x1a..=0x1d => (JvmInsn::Iload((op - 0x1a) as u16), 1),
        0x1e..=0x21 => (JvmInsn::Lload((op - 0x1e) as u16), 1),
        0x22..=0x25 => (JvmInsn::Fload((op - 0x22) as u16), 1),
        0x26..=0x29 => (JvmInsn::Dload((op - 0x26) as u16), 1),
        0x2a..=0x2d => (JvmInsn::Aload((op - 0x2a) as u16), 1),
        0x2e => (JvmInsn::Iaload, 1),
        0x2f => (JvmInsn::Laload, 1),
        0x30 => (JvmInsn::Faload, 1),
        0x31 => (JvmInsn::Daload, 1),
        0x32 => (JvmInsn::Aaload, 1),
        0x33 => (JvmInsn::Baload, 1),
        0x34 => (JvmInsn::Caload, 1),
        0x35 => (JvmInsn::Saload, 1),
        0x36 => (JvmInsn::Istore(read_u8_at(code, pc + 1)? as u16), 2),
        0x37 => (JvmInsn::Lstore(read_u8_at(code, pc + 1)? as u16), 2),
        0x38 => (JvmInsn::Fstore(read_u8_at(code, pc + 1)? as u16), 2),
        0x39 => (JvmInsn::Dstore(read_u8_at(code, pc + 1)? as u16), 2),
        0x3a => (JvmInsn::Astore(read_u8_at(code, pc + 1)? as u16), 2),
        0x3b..=0x3e => (JvmInsn::Istore((op - 0x3b) as u16), 1),
        0x3f..=0x42 => (JvmInsn::Lstore((op - 0x3f) as u16), 1),
        0x43..=0x46 => (JvmInsn::Fstore((op - 0x43) as u16), 1),
        0x47..=0x4a => (JvmInsn::Dstore((op - 0x47) as u16), 1),
        0x4b..=0x4e => (JvmInsn::Astore((op - 0x4b) as u16), 1),
        0x4f => (JvmInsn::Iastore, 1),
        0x50 => (JvmInsn::Lastore, 1),
        0x51 => (JvmInsn::Fastore, 1),
        0x52 => (JvmInsn::Dastore, 1),
        0x53 => (JvmInsn::Aastore, 1),
        0x54 => (JvmInsn::Bastore, 1),
        0x55 => (JvmInsn::Castore, 1),
        0x56 => (JvmInsn::Sastore, 1),
        0x57 => (JvmInsn::Pop, 1),
        0x58 => (JvmInsn::Pop2, 1),
        0x59 => (JvmInsn::Dup, 1),
        0x5a => (JvmInsn::DupX1, 1),
        0x5b => (JvmInsn::DupX2, 1),
        0x5c => (JvmInsn::Dup2, 1),
        0x5d => (JvmInsn::Dup2X1, 1),
        0x5e => (JvmInsn::Dup2X2, 1),
        0x5f => (JvmInsn::Swap, 1),
        0x60 => (JvmInsn::Iadd, 1),
        0x61 => (JvmInsn::Ladd, 1),
        0x62 => (JvmInsn::Fadd, 1),
        0x63 => (JvmInsn::Dadd, 1),
        0x64 => (JvmInsn::Isub, 1),
        0x65 => (JvmInsn::Lsub, 1),
        0x66 => (JvmInsn::Fsub, 1),
        0x67 => (JvmInsn::Dsub, 1),
        0x68 => (JvmInsn::Imul, 1),
        0x69 => (JvmInsn::Lmul, 1),
        0x6a => (JvmInsn::Fmul, 1),
        0x6b => (JvmInsn::Dmul, 1),
        0x6c => (JvmInsn::Idiv, 1),
        0x6d => (JvmInsn::Ldiv, 1),
        0x6e => (JvmInsn::Fdiv, 1),
        0x6f => (JvmInsn::Ddiv, 1),
        0x70 => (JvmInsn::Irem, 1),
        0x71 => (JvmInsn::Lrem, 1),
        0x72 => (JvmInsn::Frem, 1),
        0x73 => (JvmInsn::Drem, 1),
        0x74 => (JvmInsn::Ineg, 1),
        0x75 => (JvmInsn::Lneg, 1),
        0x76 => (JvmInsn::Fneg, 1),
        0x77 => (JvmInsn::Dneg, 1),
        0x78 => (JvmInsn::Ishl, 1),
        0x79 => (JvmInsn::Lshl, 1),
        0x7a => (JvmInsn::Ishr, 1),
        0x7b => (JvmInsn::Lshr, 1),
        0x7c => (JvmInsn::Iushr, 1),
        0x7d => (JvmInsn::Lushr, 1),
        0x7e => (JvmInsn::Iand, 1),
        0x7f => (JvmInsn::Land, 1),
        0x80 => (JvmInsn::Ior, 1),
        0x81 => (JvmInsn::Lor, 1),
        0x82 => (JvmInsn::Ixor, 1),
        0x83 => (JvmInsn::Lxor, 1),
        0x84 => (
            JvmInsn::Iinc {
                index: read_u8_at(code, pc + 1)? as u16,
                delta: (read_u8_at(code, pc + 2)? as i8) as i16,
            },
            3,
        ),
        0x85 => (JvmInsn::I2l, 1),
        0x86 => (JvmInsn::I2f, 1),
        0x87 => (JvmInsn::I2d, 1),
        0x88 => (JvmInsn::L2i, 1),
        0x89 => (JvmInsn::L2f, 1),
        0x8a => (JvmInsn::L2d, 1),
        0x8b => (JvmInsn::F2i, 1),
        0x8c => (JvmInsn::F2l, 1),
        0x8d => (JvmInsn::F2d, 1),
        0x8e => (JvmInsn::D2i, 1),
        0x8f => (JvmInsn::D2l, 1),
        0x90 => (JvmInsn::D2f, 1),
        0x91 => (JvmInsn::I2b, 1),
        0x92 => (JvmInsn::I2c, 1),
        0x93 => (JvmInsn::I2s, 1),
        0x94 => (JvmInsn::Lcmp, 1),
        0x95 => (JvmInsn::Fcmpl, 1),
        0x96 => (JvmInsn::Fcmpg, 1),
        0x97 => (JvmInsn::Dcmpl, 1),
        0x98 => (JvmInsn::Dcmpg, 1),
        0x99 => (JvmInsn::Ifeq(branch_i16(pc, code)?), 3),
        0x9a => (JvmInsn::Ifne(branch_i16(pc, code)?), 3),
        0x9b => (JvmInsn::Iflt(branch_i16(pc, code)?), 3),
        0x9c => (JvmInsn::Ifge(branch_i16(pc, code)?), 3),
        0x9d => (JvmInsn::Ifgt(branch_i16(pc, code)?), 3),
        0x9e => (JvmInsn::Ifle(branch_i16(pc, code)?), 3),
        0x9f => (JvmInsn::IfIcmpeq(branch_i16(pc, code)?), 3),
        0xa0 => (JvmInsn::IfIcmpne(branch_i16(pc, code)?), 3),
        0xa1 => (JvmInsn::IfIcmplt(branch_i16(pc, code)?), 3),
        0xa2 => (JvmInsn::IfIcmpge(branch_i16(pc, code)?), 3),
        0xa3 => (JvmInsn::IfIcmpgt(branch_i16(pc, code)?), 3),
        0xa4 => (JvmInsn::IfIcmple(branch_i16(pc, code)?), 3),
        0xa5 => (JvmInsn::IfAcmpeq(branch_i16(pc, code)?), 3),
        0xa6 => (JvmInsn::IfAcmpne(branch_i16(pc, code)?), 3),
        0xa7 => (JvmInsn::Goto(branch_i16(pc, code)?), 3),
        0xa8 => (JvmInsn::Jsr(branch_i16(pc, code)?), 3),
        0xa9 => (JvmInsn::Ret(read_u8_at(code, pc + 1)? as u16), 2),
        0xaa => {
            let aligned = (pc + 4) & !3;
            let default_pc = branch_rel(pc, read_i32_at(code, aligned)?)?;
            let low = read_i32_at(code, aligned + 4)?;
            let high = read_i32_at(code, aligned + 8)?;
            if high < low {
                bail!("invalid tableswitch bounds low={low} high={high} at pc {pc}");
            }
            let count = usize::try_from((high as i64) - (low as i64) + 1)?;
            let mut targets = Vec::with_capacity(count);
            for i in 0..count {
                let rel = read_i32_at(code, aligned + 12 + i * 4)?;
                targets.push(branch_rel(pc, rel)?);
            }
            let next_pc = aligned + 12 + count * 4;
            (
                JvmInsn::TableSwitch {
                    default_pc,
                    low,
                    targets,
                },
                next_pc - pc,
            )
        }
        0xab => {
            let aligned = (pc + 4) & !3;
            let default_pc = branch_rel(pc, read_i32_at(code, aligned)?)?;
            let npairs = read_u32_at(code, aligned + 4)? as usize;
            let mut pairs = Vec::with_capacity(npairs);
            for i in 0..npairs {
                let key = read_i32_at(code, aligned + 8 + i * 8)?;
                let rel = read_i32_at(code, aligned + 8 + i * 8 + 4)?;
                pairs.push((key, branch_rel(pc, rel)?));
            }
            let next_pc = aligned + 8 + npairs * 8;
            (JvmInsn::LookupSwitch { default_pc, pairs }, next_pc - pc)
        }
        0xac => (JvmInsn::Ireturn, 1),
        0xad => (JvmInsn::Lreturn, 1),
        0xae => (JvmInsn::Freturn, 1),
        0xaf => (JvmInsn::Dreturn, 1),
        0xb0 => (JvmInsn::Areturn, 1),
        0xb1 => (JvmInsn::Return, 1),
        0xb2 => (
            JvmInsn::GetStatic(cp.member_ref(read_u16_at(code, pc + 1)?)?),
            3,
        ),
        0xb3 => (
            JvmInsn::PutStatic(cp.member_ref(read_u16_at(code, pc + 1)?)?),
            3,
        ),
        0xb4 => (
            JvmInsn::GetField(cp.member_ref(read_u16_at(code, pc + 1)?)?),
            3,
        ),
        0xb5 => (
            JvmInsn::PutField(cp.member_ref(read_u16_at(code, pc + 1)?)?),
            3,
        ),
        0xb6 => (
            JvmInsn::InvokeVirtual(cp.member_ref(read_u16_at(code, pc + 1)?)?),
            3,
        ),
        0xb7 => (
            JvmInsn::InvokeSpecial(cp.member_ref(read_u16_at(code, pc + 1)?)?),
            3,
        ),
        0xb8 => (
            JvmInsn::InvokeStatic(cp.member_ref(read_u16_at(code, pc + 1)?)?),
            3,
        ),
        0xb9 => (
            JvmInsn::InvokeInterface(cp.member_ref(read_u16_at(code, pc + 1)?)?),
            5,
        ),
        0xba => (
            JvmInsn::InvokeDynamic(cp.invoke_dynamic(read_u16_at(code, pc + 1)?)?),
            5,
        ),
        0xbb => (JvmInsn::New(cp.class_name(read_u16_at(code, pc + 1)?)?), 3),
        0xbc => (
            JvmInsn::NewArray(PrimitiveArrayType::from_u8(read_u8_at(code, pc + 1)?)?),
            2,
        ),
        0xbd => (
            JvmInsn::ANewArray(cp.class_name(read_u16_at(code, pc + 1)?)?),
            3,
        ),
        0xbe => (JvmInsn::ArrayLength, 1),
        0xbf => (JvmInsn::AThrow, 1),
        0xc0 => (
            JvmInsn::CheckCast(cp.class_name(read_u16_at(code, pc + 1)?)?),
            3,
        ),
        0xc1 => (
            JvmInsn::InstanceOf(cp.class_name(read_u16_at(code, pc + 1)?)?),
            3,
        ),
        0xc2 => (JvmInsn::MonitorEnter, 1),
        0xc3 => (JvmInsn::MonitorExit, 1),
        0xc4 => {
            let sub = read_u8_at(code, pc + 1)?;
            let index = read_u16_at(code, pc + 2)?;
            match sub {
                0x15 => (JvmInsn::Iload(index), 4),
                0x16 => (JvmInsn::Lload(index), 4),
                0x17 => (JvmInsn::Fload(index), 4),
                0x18 => (JvmInsn::Dload(index), 4),
                0x19 => (JvmInsn::Aload(index), 4),
                0x36 => (JvmInsn::Istore(index), 4),
                0x37 => (JvmInsn::Lstore(index), 4),
                0x38 => (JvmInsn::Fstore(index), 4),
                0x39 => (JvmInsn::Dstore(index), 4),
                0x3a => (JvmInsn::Astore(index), 4),
                0xa9 => (JvmInsn::Ret(index), 4),
                0x84 => {
                    let delta = read_u16_at(code, pc + 4)? as i16;
                    (JvmInsn::Iinc { index, delta }, 6)
                }
                other => bail!("invalid wide sub-opcode 0x{other:02x} at pc {pc}"),
            }
        }
        0xc5 => (
            JvmInsn::MultiANewArray {
                descriptor: cp.class_name(read_u16_at(code, pc + 1)?)?,
                dimensions: read_u8_at(code, pc + 3)?,
            },
            4,
        ),
        0xc6 => (JvmInsn::IfNull(branch_i16(pc, code)?), 3),
        0xc7 => (JvmInsn::IfNonNull(branch_i16(pc, code)?), 3),
        0xc8 => (
            JvmInsn::Goto(branch_rel(pc, read_i32_at(code, pc + 1)?)?),
            5,
        ),
        0xc9 => (
            JvmInsn::Jsr(branch_rel(pc, read_i32_at(code, pc + 1)?)?),
            5,
        ),
        other => bail!("unknown JVM opcode 0x{other:02x} at pc {pc}"),
    };
    Ok(insn)
}

#[inline]
fn read_u8_at(code: &[u8], off: usize) -> Result<u8> {
    code.get(off)
        .copied()
        .ok_or_else(|| anyhow::anyhow!("truncated u8 operand at bytecode offset {off}"))
}

#[inline]
fn branch_i16(pc: usize, code: &[u8]) -> Result<u32> {
    let rel = (read_u16_at(code, pc + 1)? as i16) as i32;
    branch_rel(pc, rel)
}

#[inline]
fn branch_rel(pc: usize, rel: i32) -> Result<u32> {
    let target = (pc as i64) + (rel as i64);
    u32::try_from(target)
        .map_err(|_| anyhow::anyhow!("negative/overflow branch target {target} from pc {pc}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skeleton::parse_class_skeleton;
    use std::fs;
    use std::process::Command;

    #[test]
    fn parses_real_javac_classfile_skeleton_and_code() {
        let dir = std::env::temp_dir().join("r8x-classfile-javac-test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let src = dir.join("Sample.java");
        fs::write(
            &src,
            r#"
            public class Sample {
                public static int add(int a, int b) {
                    int s = a + b;
                    Runnable r = () -> System.out.println("sum=" + s);
                    r.run();
                    return s;
                }
            }
            "#,
        )
        .unwrap();

        let status = Command::new("javac")
            .args(["--release", "21", "-d"])
            .arg(&dir)
            .arg(&src)
            .status()
            .expect("javac must be available");
        assert!(status.success());

        let bytes = fs::read(dir.join("Sample.class")).unwrap();
        let skel = parse_class_skeleton(&bytes).unwrap();
        assert_eq!(skel.this_class, "Sample");
        assert_eq!(skel.super_class.as_deref(), Some("java/lang/Object"));
        assert!(!skel.bootstrap_methods.is_empty());

        let add_m = skel.methods.iter().find(|m| m.name == "add").unwrap();
        assert!(!add_m.refs.indy_calls.is_empty());

        let decoded = decode_code_attribute(&bytes, add_m.code_range.clone().unwrap()).unwrap();
        assert!(decoded.instructions.iter().any(|(_, i)| matches!(i, JvmInsn::InvokeDynamic(_))));
        assert!(!decoded.line_numbers.is_empty());

        let _ = fs::remove_dir_all(&dir);
    }
}
