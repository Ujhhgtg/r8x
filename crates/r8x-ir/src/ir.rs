//! Compact typed IR aligned with Dalvik registers and instructions.

use crate::shake::LoadedSkeleton;
pub use r8x_classfile::{
    AnnotationElement, AnnotationValue, AnnotationVisibility, BootstrapMethod, ClasspathRole,
    ConstValue, EnclosingMethod, InnerClassInfo, RawAnnotation,
};
use r8x_symbols::KeepFlags;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::VecDeque;

/// Dense virtual value identifier local to one `IrMethod`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct ValueId(pub u32);

/// Dense basic-block identifier local to one `IrMethod`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct BlockId(pub u32);

/// Physical Dalvik register equivalence class.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum RegKind {
    /// 32-bit primitive (`boolean`, `byte`, `char`, `short`, `int`, `float`).
    Prim32,
    /// Object or array reference (or `null`).
    Ref,
    /// 64-bit wide primitive (`long`, `double`) occupying two adjacent registers.
    Wide64,
}

/// Static IR type tracked for every `ValueId`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum IrType {
    Int,
    Float,
    Long,
    Double,
    /// Object (`Ljava/lang/String;`) or array (`[Z`, `[[I`, `[Ljava/lang/Object;`) descriptor.
    Ref(String),
    /// Bottom null reference type.
    Null,
}

impl IrType {
    #[inline]
    pub fn is_wide(&self) -> bool {
        matches!(self, Self::Long | Self::Double)
    }

    #[inline]
    pub fn is_ref(&self) -> bool {
        matches!(self, Self::Ref(_) | Self::Null)
    }

    #[inline]
    pub fn reg_kind(&self) -> RegKind {
        match self {
            Self::Int | Self::Float => RegKind::Prim32,
            Self::Long | Self::Double => RegKind::Wide64,
            Self::Ref(_) | Self::Null => RegKind::Ref,
        }
    }

    pub fn from_descriptor(desc: &str) -> Option<Self> {
        match desc.as_bytes().first()? {
            b'V' => None,
            b'Z' | b'B' | b'C' | b'S' | b'I' => Some(Self::Int),
            b'F' => Some(Self::Float),
            b'J' => Some(Self::Long),
            b'D' => Some(Self::Double),
            b'L' | b'[' => Some(Self::Ref(desc.to_owned())),
            _ => None,
        }
    }

    /// Merge two incoming types at a CFG join point.
    pub fn join(&self, other: &Self) -> Self {
        if self == other {
            return self.clone();
        }
        match (self, other) {
            (Self::Null, r @ Self::Ref(_)) | (r @ Self::Ref(_), Self::Null) => r.clone(),
            (Self::Ref(a), Self::Ref(b)) => {
                if a == b {
                    Self::Ref(a.clone())
                } else {
                    Self::Ref("Ljava/lang/Object;".to_owned())
                }
            }
            (Self::Int, Self::Int) => Self::Int,
            (Self::Float, Self::Float) => Self::Float,
            (Self::Long, Self::Long) => Self::Long,
            (Self::Double, Self::Double) => Self::Double,
            // Fallback for merged 32-bit or ref slots if JVM verified.
            (a, b) if a.reg_kind() == RegKind::Ref || b.reg_kind() == RegKind::Ref => {
                Self::Ref("Ljava/lang/Object;".to_owned())
            }
            _ => self.clone(),
        }
    }
}

/// Array element access kind distinguishing `aget-boolean` vs `aget-byte`, etc.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ArrayElemKind {
    Boolean,
    Byte,
    Char,
    Short,
    Int,
    Float,
    Long,
    Double,
    Object,
}

impl ArrayElemKind {
    pub fn from_array_descriptor(desc: &str) -> Self {
        if let Some(elem) = desc.strip_prefix('[') {
            match elem.as_bytes().first() {
                Some(b'Z') => Self::Boolean,
                Some(b'B') => Self::Byte,
                Some(b'C') => Self::Char,
                Some(b'S') => Self::Short,
                Some(b'I') => Self::Int,
                Some(b'F') => Self::Float,
                Some(b'J') => Self::Long,
                Some(b'D') => Self::Double,
                _ => Self::Object,
            }
        } else {
            Self::Object
        }
    }

    pub fn ir_type(self) -> IrType {
        match self {
            Self::Boolean | Self::Byte | Self::Char | Self::Short | Self::Int => IrType::Int,
            Self::Float => IrType::Float,
            Self::Long => IrType::Long,
            Self::Double => IrType::Double,
            Self::Object => IrType::Ref("Ljava/lang/Object;".to_owned()),
        }
    }
}

/// Arithmetic/bitwise primitive operand width & flavor.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum PrimKind {
    Int,
    Long,
    Float,
    Double,
}

/// Dalvik invocation family.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum DexInvokeKind {
    Direct,
    Super,
    Virtual,
    Static,
    Interface,
    Polymorphic,
}

/// If `(owner, name)` is a JVM signature-polymorphic method (`MethodHandle.invoke*` or
/// `VarHandle.*`), return the erased DEX `method_id` descriptor used by `invoke-polymorphic`.
pub fn polymorphic_erased_descriptor(owner: &str, name: &str) -> Option<&'static str> {
    match owner {
        "java/lang/invoke/MethodHandle" => match name {
            "invoke" | "invokeExact" => Some("([Ljava/lang/Object;)Ljava/lang/Object;"),
            _ => None,
        },
        "java/lang/invoke/VarHandle" => match name {
            "set" | "setVolatile" | "setRelease" | "setOpaque" => Some("([Ljava/lang/Object;)V"),
            "compareAndSet"
            | "weakCompareAndSetPlain"
            | "weakCompareAndSet"
            | "weakCompareAndSetAcquire"
            | "weakCompareAndSetRelease" => Some("([Ljava/lang/Object;)Z"),
            "get"
            | "getVolatile"
            | "getAcquire"
            | "getOpaque"
            | "compareAndExchange"
            | "compareAndExchangeAcquire"
            | "compareAndExchangeRelease"
            | "getAndSet"
            | "getAndSetAcquire"
            | "getAndSetRelease"
            | "getAndAdd"
            | "getAndAddAcquire"
            | "getAndAddRelease"
            | "getAndBitwiseOr"
            | "getAndBitwiseOrRelease"
            | "getAndBitwiseOrAcquire"
            | "getAndBitwiseAnd"
            | "getAndBitwiseAndRelease"
            | "getAndBitwiseAndAcquire"
            | "getAndBitwiseXor"
            | "getAndBitwiseXorRelease"
            | "getAndBitwiseXorAcquire" => Some("([Ljava/lang/Object;)Ljava/lang/Object;"),
            _ => None,
        },
        _ => None,
    }
}

/// Branch comparison condition.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum CmpCond {
    Eq,
    Ne,
    Lt,
    Ge,
    Gt,
    Le,
}

impl CmpCond {
    pub fn invert(self) -> Self {
        match self {
            Self::Eq => Self::Ne,
            Self::Ne => Self::Eq,
            Self::Lt => Self::Ge,
            Self::Ge => Self::Lt,
            Self::Gt => Self::Le,
            Self::Le => Self::Gt,
        }
    }
}

/// Binary arithmetic/logic operator.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    And,
    Or,
    Xor,
    Shl,
    Shr,
    Ushr,
}

/// Unary operator or numeric cast.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum UnOp {
    NegInt,
    NegLong,
    NegFloat,
    NegDouble,
    IntToLong,
    IntToFloat,
    IntToDouble,
    LongToInt,
    LongToFloat,
    LongToDouble,
    FloatToInt,
    FloatToLong,
    FloatToDouble,
    DoubleToInt,
    DoubleToLong,
    DoubleToFloat,
    IntToByte,
    IntToChar,
    IntToShort,
}

/// One typed IR instruction with optional JVM source line number.
#[derive(Clone, Debug)]
pub struct Stmt {
    pub line: Option<u32>,
    pub insn: IrInsn,
}

/// Dalvik-aligned IR instruction variants.
#[derive(Clone, Debug)]
pub enum IrInsn {
    Param {
        dst: ValueId,
        slot_offset: u16,
        ty: IrType,
    },
    MoveException {
        dst: ValueId,
        ty: IrType,
    },
    Copy {
        dst: ValueId,
        src: ValueId,
        kind: RegKind,
    },
    ConstInt {
        dst: ValueId,
        value: i32,
    },
    ConstLong {
        dst: ValueId,
        value: i64,
    },
    ConstFloat {
        dst: ValueId,
        bits: u32,
    },
    ConstDouble {
        dst: ValueId,
        bits: u64,
    },
    ConstNull {
        dst: ValueId,
    },
    ConstString {
        dst: ValueId,
        value: String,
    },
    ConstClass {
        dst: ValueId,
        descriptor: String,
    },
    ConstMethodType {
        dst: ValueId,
        descriptor: String,
    },
    ConstMethodHandle {
        dst: ValueId,
        handle: r8x_classfile::MethodHandleRef,
    },
    Unary {
        dst: ValueId,
        op: UnOp,
        src: ValueId,
    },
    Binary {
        dst: ValueId,
        op: BinOp,
        kind: PrimKind,
        lhs: ValueId,
        rhs: ValueId,
    },
    CmpLong {
        dst: ValueId,
        lhs: ValueId,
        rhs: ValueId,
    },
    CmpFloat {
        dst: ValueId,
        gt_bias: bool,
        lhs: ValueId,
        rhs: ValueId,
    },
    CmpDouble {
        dst: ValueId,
        gt_bias: bool,
        lhs: ValueId,
        rhs: ValueId,
    },
    GetStatic {
        dst: ValueId,
        owner: String,
        name: String,
        descriptor: String,
        kind: RegKind,
    },
    PutStatic {
        src: ValueId,
        owner: String,
        name: String,
        descriptor: String,
        kind: RegKind,
    },
    GetField {
        dst: ValueId,
        object: ValueId,
        owner: String,
        name: String,
        descriptor: String,
        kind: RegKind,
    },
    PutField {
        src: ValueId,
        object: ValueId,
        owner: String,
        name: String,
        descriptor: String,
        kind: RegKind,
    },
    ArrayGet {
        dst: ValueId,
        array: ValueId,
        index: ValueId,
        elem_kind: ArrayElemKind,
    },
    ArrayPut {
        src: ValueId,
        array: ValueId,
        index: ValueId,
        elem_kind: ArrayElemKind,
    },
    ArrayLength {
        dst: ValueId,
        array: ValueId,
    },
    NewInstance {
        dst: ValueId,
        class_desc: String,
    },
    NewArray {
        dst: ValueId,
        len: ValueId,
        array_desc: String,
    },
    CheckCast {
        dst: ValueId,
        value: ValueId,
        type_desc: String,
    },
    InstanceOf {
        dst: ValueId,
        value: ValueId,
        type_desc: String,
    },
    MonitorEnter {
        object: ValueId,
    },
    MonitorExit {
        object: ValueId,
    },
    Invoke {
        dst: Option<ValueId>,
        kind: DexInvokeKind,
        owner: String,
        name: String,
        descriptor: String,
        args: Vec<ValueId>,
    },
    /// Transient instruction produced by JVM `invokedynamic` and eliminated by `desugar`.
    InvokeDynamic {
        dst: Option<ValueId>,
        bsm: BootstrapMethod,
        name: String,
        descriptor: String,
        args: Vec<ValueId>,
    },
}

/// Block-ending control-flow terminator.
#[derive(Clone, Debug)]
pub enum Terminator {
    Return(Option<ValueId>, Option<u32>),
    Throw(ValueId, Option<u32>),
    Goto(BlockId),
    IfZero {
        cond: CmpCond,
        value: ValueId,
        is_ref: bool,
        true_bb: BlockId,
        false_bb: BlockId,
        line: Option<u32>,
    },
    IfCmp {
        cond: CmpCond,
        lhs: ValueId,
        rhs: ValueId,
        is_ref: bool,
        true_bb: BlockId,
        false_bb: BlockId,
        line: Option<u32>,
    },
    Switch {
        value: ValueId,
        cases: Vec<(i32, BlockId)>,
        default_bb: BlockId,
        line: Option<u32>,
    },
}

impl Terminator {
    pub fn line(&self) -> Option<u32> {
        match self {
            Self::Return(_, line) | Self::Throw(_, line) | Self::IfZero { line, .. }
            | Self::IfCmp { line, .. } | Self::Switch { line, .. } => *line,
            Self::Goto(_) => None,
        }
    }

    pub fn successors(&self) -> Vec<BlockId> {
        let mut out = Vec::new();
        self.for_each_successor(|b| out.push(b));
        out
    }

    #[inline]
    pub fn for_each_successor(&self, mut f: impl FnMut(BlockId)) {
        match self {
            Self::Return(_, _) | Self::Throw(_, _) => {}
            Self::Goto(bb) => f(*bb),
            Self::IfZero {
                true_bb, false_bb, ..
            }
            | Self::IfCmp {
                true_bb, false_bb, ..
            } => {
                f(*true_bb);
                f(*false_bb);
            }
            Self::Switch {
                cases, default_bb, ..
            } => {
                for &(_, b) in cases {
                    f(b);
                }
                f(*default_bb);
            }
        }
    }

    #[inline]
    pub fn has_successor(&self, target: BlockId) -> bool {
        match self {
            Self::Return(_, _) | Self::Throw(_, _) => false,
            Self::Goto(bb) => *bb == target,
            Self::IfZero {
                true_bb, false_bb, ..
            }
            | Self::IfCmp {
                true_bb, false_bb, ..
            } => *true_bb == target || *false_bb == target,
            Self::Switch {
                cases, default_bb, ..
            } => *default_bb == target || cases.iter().any(|&(_, b)| b == target),
        }
    }
}

/// Catch edge attached to a basic block.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CatchHandler {
    /// Internal JVM class name (e.g. `java/lang/Exception`) or `None` for catch-all.
    pub catch_type: Option<String>,
    pub target_bb: BlockId,
}

/// Basic block in a method's CFG.
#[derive(Clone, Debug)]
pub struct BasicBlock {
    pub id: BlockId,
    pub insns: Vec<Stmt>,
    pub terminator: Terminator,
    pub catch_handlers: Vec<CatchHandler>,
}

/// IR field definition.
#[derive(Clone, Debug)]
pub struct IrField {
    pub access_flags: u16,
    pub name: String,
    pub descriptor: String,
    pub constant_value: Option<ConstValue>,
    pub signature: Option<String>,
    pub annotations: Vec<RawAnnotation>,
    pub keep_flags: KeepFlags,
}

/// Original source frame inside an inlined line range (innermost-first in `MappedLineRange::frames`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InlineFrame {
    pub orig_class: String,
    pub orig_method: String,
    pub orig_descriptor: String,
    pub orig_line: u32,
    pub synthesized: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutlineCallsite {
    pub outline: String,
    pub positions: Vec<u32>,
}

/// Synthetic line range mapped to one or more original frames via method inlining.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MappedLineRange {
    pub mapped_start: u32,
    pub mapped_end: u32,
    /// Innermost-first call stack (`frames[0]` is innermost inlined callee, `frames.last()` is outer caller).
    pub frames: Vec<InlineFrame>,
    pub outline_callsite: Option<Box<OutlineCallsite>>,
}

/// External (boot/referenced classpath) class hierarchy summary for devirtualization & obfuscation pinning.
#[derive(Clone, Debug, Default)]
pub struct ExternalClassInfo {
    pub access_flags: u16,
    pub super_name: Option<String>,
    pub interfaces: Vec<String>,
    pub virtual_methods: FxHashSet<(String, String)>,
    pub fields: FxHashMap<(String, String), u16>,
    pub methods: FxHashMap<(String, String), u16>,
    pub abstract_methods: FxHashSet<(String, String)>,
}

/// Whole-classpath external class metadata keyed by internal class name (e.g. `java/lang/Object`).
#[derive(Clone, Debug, Default)]
pub struct ExternalHierarchy {
    pub classes: FxHashMap<String, ExternalClassInfo>,
}

impl ExternalHierarchy {
    pub fn from_skeletons(loaded: &[LoadedSkeleton<'_>]) -> Self {
        let mut classes = FxHashMap::default();
        for item in loaded {
            if item.role == ClasspathRole::Program {
                continue;
            }
            let skel = item.skeleton;
            let mut virtual_methods = FxHashSet::default();
            let mut abstract_methods = FxHashSet::default();
            let mut methods = FxHashMap::default();
            for m in &skel.methods {
                methods.insert((m.name.clone(), m.descriptor.clone()), m.access_flags);
                if m.name != "<init>" && m.name != "<clinit>" && (m.access_flags & 0x000A) == 0 {
                    let sig = (m.name.clone(), m.descriptor.clone());
                    if (m.access_flags & 0x0400) != 0 {
                        abstract_methods.insert(sig.clone());
                    }
                    virtual_methods.insert(sig);
                }
            }
            let fields = skel
                .fields
                .iter()
                .map(|f| ((f.name.clone(), f.descriptor.clone()), f.access_flags))
                .collect();
            classes.insert(
                skel.this_class.clone(),
                ExternalClassInfo {
                    access_flags: skel.access_flags,
                    super_name: skel.super_class.clone(),
                    interfaces: skel.interfaces.clone(),
                    virtual_methods,
                    fields,
                    methods,
                    abstract_methods,
                },
            );
        }
        Self { classes }
    }

    #[inline]
    pub fn contains_class(&self, internal: &str) -> bool {
        self.classes.contains_key(internal)
    }

    /// Returns `true` if `start_external` or any of its external supertypes declares virtual `(name, desc)`.
    pub fn has_virtual_method(&self, start_external: &str, name: &str, desc: &str) -> bool {
        let mut queue = VecDeque::from([start_external]);
        let mut visited: FxHashSet<&str> = FxHashSet::default();
        while let Some(cur) = queue.pop_front() {
            if !visited.insert(cur) {
                continue;
            }
            if let Some(info) = self.classes.get(cur) {
                if info
                    .virtual_methods
                    .iter()
                    .any(|(n, d)| n == name && d == desc)
                {
                    return true;
                }
                if let Some(sup) = &info.super_name {
                    queue.push_back(sup.as_str());
                }
                for iface in &info.interfaces {
                    queue.push_back(iface.as_str());
                }
            }
        }
        false
    }

    /// Collect all transitive external virtual and abstract method signatures reachable from `start_externals`.
    pub fn collect_virtual_and_abstract_methods(
        &self,
        start_externals: &[&str],
    ) -> (FxHashSet<(String, String)>, FxHashSet<(String, String)>) {
        let mut virt = FxHashSet::default();
        let mut abs = FxHashSet::default();
        let mut queue: VecDeque<&str> = start_externals.iter().copied().collect();
        let mut visited: FxHashSet<&str> = FxHashSet::default();
        while let Some(cur) = queue.pop_front() {
            if !visited.insert(cur) {
                continue;
            }
            if let Some(info) = self.classes.get(cur) {
                virt.extend(info.virtual_methods.iter().cloned());
                abs.extend(info.abstract_methods.iter().cloned());
                if let Some(sup) = &info.super_name {
                    queue.push_back(sup.as_str());
                }
                for iface in &info.interfaces {
                    queue.push_back(iface.as_str());
                }
            }
        }
        (virt, abs)
    }

    /// Resolve a field across external superclasses/interfaces per JVMS §5.4.3.2 (`self` -> `interfaces` -> `super`).
    pub fn resolve_field_access(
        &self,
        start_external: &str,
        name: &str,
        desc: &str,
    ) -> Option<(&str, u16, u16)> {
        let key = (name.to_owned(), desc.to_owned());
        let mut visited: FxHashSet<&str> = FxHashSet::default();
        self.resolve_field_rec(start_external, &key, &mut visited)
    }

    fn resolve_field_rec<'a>(
        &'a self,
        cur: &str,
        key: &(String, String),
        visited: &mut FxHashSet<&'a str>,
    ) -> Option<(&'a str, u16, u16)> {
        let (stored_name, info) = self.classes.get_key_value(cur)?;
        if !visited.insert(stored_name.as_str()) {
            return None;
        }
        if let Some(&f_acc) = info.fields.get(key) {
            return Some((stored_name.as_str(), info.access_flags, f_acc));
        }
        for iface in &info.interfaces {
            if let Some(found) = self.resolve_field_rec(iface.as_str(), key, visited) {
                return Some(found);
            }
        }
        if let Some(sup) = &info.super_name {
            return self.resolve_field_rec(sup.as_str(), key, visited);
        }
        None
    }

    /// Resolve a method across external superclasses first, then interfaces.
    pub fn resolve_method_access(
        &self,
        start_external: &str,
        name: &str,
        desc: &str,
    ) -> Option<(&str, u16, u16)> {
        let key = (name.to_owned(), desc.to_owned());
        let mut cur = Some(start_external);
        let mut seen = FxHashSet::default();
        while let Some(c) = cur {
            if !seen.insert(c) {
                break;
            }
            let Some((stored_name, info)) = self.classes.get_key_value(c) else {
                break;
            };
            if let Some(&m_acc) = info.methods.get(&key) {
                return Some((stored_name.as_str(), info.access_flags, m_acc));
            }
            cur = info.super_name.as_deref();
        }

        let mut queue = VecDeque::from([start_external]);
        let mut visited: FxHashSet<&str> = FxHashSet::default();
        while let Some(c) = queue.pop_front() {
            if !visited.insert(c) {
                continue;
            }
            let Some((stored_name, info)) = self.classes.get_key_value(c) else {
                continue;
            };
            if let Some(&m_acc) = info.methods.get(&key) {
                return Some((stored_name.as_str(), info.access_flags, m_acc));
            }
            if let Some(sup) = &info.super_name {
                queue.push_back(sup.as_str());
            }
            for iface in &info.interfaces {
                queue.push_back(iface.as_str());
            }
        }
        None
    }

    /// Returns `true` if `sub_external` is equal to or inherits/implements `target`.
    pub fn is_subtype(&self, sub_external: &str, target: &str) -> bool {
        if sub_external == target || target == "java/lang/Object" {
            return true;
        }
        let mut queue = VecDeque::from([sub_external]);
        let mut visited: FxHashSet<&str> = FxHashSet::default();
        while let Some(cur) = queue.pop_front() {
            if !visited.insert(cur) {
                continue;
            }
            if cur == target {
                return true;
            }
            if let Some(info) = self.classes.get(cur) {
                if let Some(sup) = &info.super_name {
                    queue.push_back(sup.as_str());
                }
                for iface in &info.interfaces {
                    queue.push_back(iface.as_str());
                }
            }
        }
        false
    }
}

/// IR method definition.
#[derive(Clone, Debug)]
pub struct IrMethod {
    pub access_flags: u16,
    pub name: String,
    pub descriptor: String,
    pub exceptions: Vec<String>,
    pub signature: Option<String>,
    pub annotations: Vec<RawAnnotation>,
    pub annotation_default: Option<AnnotationValue>,
    pub parameter_annotations: Vec<Vec<RawAnnotation>>,
    pub keep_flags: KeepFlags,
    pub mapped_lines: Vec<MappedLineRange>,
    pub blocks: Vec<BasicBlock>,
    pub value_types: Vec<IrType>,
    /// Number of incoming Dalvik parameter register slots (including `this` when non-static).
    pub ins_size: u16,
}

impl IrMethod {
    pub fn max_line(&self) -> u32 {
        self.blocks
            .iter()
            .flat_map(|block| {
                block.insns.iter().filter_map(|stmt| stmt.line).chain(block.terminator.line())
            })
            .chain(self.mapped_lines.iter().map(|range| range.mapped_end))
            .max()
            .unwrap_or(0)
    }
}

/// IR class definition.
#[derive(Clone, Debug)]
pub struct IrClass {
    pub access_flags: u16,
    /// Internal name (e.g. `com/example/Main`).
    pub name: String,
    pub super_name: Option<String>,
    pub interfaces: Vec<String>,
    pub source_file: Option<String>,
    pub signature: Option<String>,
    pub nest_host: Option<String>,
    pub nest_members: Vec<String>,
    pub enclosing_method: Option<EnclosingMethod>,
    pub inner_classes: Vec<InnerClassInfo>,
    pub annotations: Vec<RawAnnotation>,
    pub keep_flags: KeepFlags,
    pub fields: Vec<IrField>,
    pub methods: Vec<IrMethod>,
}

impl IrClass {
    pub(crate) fn with_synthesized_members(mut self) -> Self {
        self.keep_flags |= KeepFlags::SYNTHESIZED;
        for field in &mut self.fields {
            field.keep_flags |= KeepFlags::SYNTHESIZED;
        }
        for method in &mut self.methods {
            method.keep_flags |= KeepFlags::SYNTHESIZED;
        }
        self
    }
}

/// Whole-program IR ready for desugaring, transforms, and DEX lowering.
#[derive(Clone, Debug, Default)]
pub struct IrProgram {
    pub classes: Vec<IrClass>,
}

/// Format an internal class name (`java/lang/Object` or root-package `C`) or array descriptor
/// (`[I`) into a DEX type descriptor. Never treats single-letter class names (`I`, `C`, `V`, ...)
/// as primitives; use [`internal_to_descriptor`] only when primitive descriptors are also possible.
pub fn class_internal_to_descriptor(internal: &str) -> String {
    if internal.starts_with('[') || (internal.starts_with('L') && internal.ends_with(';')) {
        internal.to_owned()
    } else {
        format!("L{internal};")
    }
}

/// Format an internal class name (`java/lang/Object`), array descriptor (`[I`), or primitive type
/// descriptor (`I`, `V`) into a DEX type descriptor.
pub fn internal_to_descriptor(internal: &str) -> String {
    if internal.starts_with('[')
        || (internal.starts_with('L') && internal.ends_with(';'))
        || matches!(
            internal,
            "V" | "Z" | "B" | "C" | "S" | "I" | "J" | "F" | "D"
        )
    {
        internal.to_owned()
    } else {
        format!("L{internal};")
    }
}

/// Parse one JVM field/type descriptor at the start of `desc`, returning `(token, rest)`.
pub fn parse_single_type_descriptor(desc: &str) -> Option<(&str, &str)> {
    let bytes = desc.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && bytes[i] == b'[' {
        i += 1;
    }
    if i >= bytes.len() {
        return None;
    }
    let end = match bytes[i] {
        b'V' | b'Z' | b'B' | b'C' | b'S' | b'I' | b'J' | b'F' | b'D' => i + 1,
        b'L' => {
            let semi = bytes[i + 1..].iter().position(|&b| b == b';')?;
            i + 1 + semi + 1
        }
        _ => return None,
    };
    Some((&desc[..end], &desc[end..]))
}

/// Parse a JVM method descriptor `(P1P2...)R` into `(param_descriptors, return_descriptor)`.
pub fn parse_method_descriptor(desc: &str) -> Option<(Vec<&str>, &str)> {
    let mut rest = desc.strip_prefix('(')?;
    let mut params = Vec::new();
    while !rest.starts_with(')') {
        let (tok, next) = parse_single_type_descriptor(rest)?;
        params.push(tok);
        rest = next;
    }
    let ret = rest.strip_prefix(')')?;
    Some((params, ret))
}

/// Zero-allocation visit of every parameter and return type descriptor in a JVM method descriptor.
#[inline]
pub fn for_each_method_descriptor_type<'a>(desc: &'a str, mut f: impl FnMut(&'a str)) {
    let Some(mut rest) = desc.strip_prefix('(') else {
        return;
    };
    while !rest.starts_with(')') {
        let Some((tok, next)) = parse_single_type_descriptor(rest) else {
            return;
        };
        f(tok);
        rest = next;
    }
    if let Some(ret) = rest.strip_prefix(')') {
        f(ret);
    }
}
