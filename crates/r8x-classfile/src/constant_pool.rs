//! Zero-copy JVM classfile constant pool parser supporting tags 1..=20 (through Java 25).

use anyhow::{Result, bail};
use r8x_symbols::mutf8;

/// JVM `MethodHandle` `reference_kind` codes (JVMS §4.4.8).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum MethodHandleKind {
    GetField = 1,
    GetStatic = 2,
    PutField = 3,
    PutStatic = 4,
    InvokeVirtual = 5,
    InvokeStatic = 6,
    InvokeSpecial = 7,
    NewInvokeSpecial = 8,
    InvokeInterface = 9,
}

impl MethodHandleKind {
    pub fn from_u8(raw: u8) -> Result<Self> {
        Ok(match raw {
            1 => Self::GetField,
            2 => Self::GetStatic,
            3 => Self::PutField,
            4 => Self::PutStatic,
            5 => Self::InvokeVirtual,
            6 => Self::InvokeStatic,
            7 => Self::InvokeSpecial,
            8 => Self::NewInvokeSpecial,
            9 => Self::InvokeInterface,
            other => bail!("invalid MethodHandle reference_kind {other}"),
        })
    }
}

/// Resolved class member reference (`Fieldref`, `Methodref`, or `InterfaceMethodref`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MemberRef {
    pub owner: String,
    pub name: String,
    pub descriptor: String,
    pub is_interface: bool,
}

/// Resolved JVM `MethodHandle` constant pool entry.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MethodHandleRef {
    pub kind: MethodHandleKind,
    pub owner: String,
    pub name: String,
    pub descriptor: String,
    pub is_interface: bool,
}

/// Resolved JVM `InvokeDynamic` constant pool entry.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct InvokeDynamicRef {
    pub bsm_index: u16,
    pub name: String,
    pub descriptor: String,
}

/// Constant pool loadable value (`ldc` / `ldc_w` / `ldc2_w` / `ConstantValue` / BSM arg).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConstValue {
    Int(i32),
    Float(u32),
    Long(i64),
    Double(u64),
    String(String),
    Class(String),
    MethodType(String),
    MethodHandle(MethodHandleRef),
    Dynamic {
        bsm_index: u16,
        name: String,
        descriptor: String,
    },
    /// Resolved `java.lang.Enum$EnumDesc` constant dynamic (emitted by `javac` 21+ for
    /// `SwitchBootstraps.typeSwitch` enum constant pattern labels).
    EnumDesc {
        enum_class: String,
        const_name: String,
    },
}

#[derive(Clone, Copy, Debug)]
enum CpEntry<'a> {
    Empty,
    Utf8(&'a [u8]),
    Integer(i32),
    Float(u32),
    Long(i64),
    Double(u64),
    Class(u16),
    String(u16),
    Fieldref(u16, u16),
    Methodref(u16, u16),
    InterfaceMethodref(u16, u16),
    NameAndType(u16, u16),
    MethodHandle(u8, u16),
    MethodType(u16),
    Dynamic(u16, u16),
    InvokeDynamic(u16, u16),
    Module,
    Package,
}

/// Borrowed view over a JVM classfile's constant pool.
pub struct ConstantPool<'a> {
    pub minor_version: u16,
    pub major_version: u16,
    pub after_offset: usize,
    entries: Vec<CpEntry<'a>>,
}

impl<'a> ConstantPool<'a> {
    /// Parse magic, classfile version, and the constant pool from `bytes`.
    pub fn parse(bytes: &'a [u8]) -> Result<Self> {
        let mut r = Reader::new(bytes);
        let magic = r.read_u32()?;
        if magic != 0xCAFE_BABE {
            bail!("invalid classfile magic 0x{magic:08x}");
        }
        let minor_version = r.read_u16()?;
        let major_version = r.read_u16()?;
        let cp_count = r.read_u16()? as usize;
        if cp_count == 0 {
            bail!("invalid constant_pool_count 0");
        }

        let mut entries = Vec::with_capacity(cp_count);
        entries.push(CpEntry::Empty);

        let mut idx = 1usize;
        while idx < cp_count {
            let tag = r.read_u8()?;
            match tag {
                1 => {
                    let len = r.read_u16()? as usize;
                    let slice = r.read_bytes(len)?;
                    entries.push(CpEntry::Utf8(slice));
                    idx += 1;
                }
                3 => {
                    entries.push(CpEntry::Integer(r.read_u32()? as i32));
                    idx += 1;
                }
                4 => {
                    entries.push(CpEntry::Float(r.read_u32()?));
                    idx += 1;
                }
                5 => {
                    entries.push(CpEntry::Long(r.read_u64()? as i64));
                    if idx + 1 >= cp_count {
                        bail!("truncated Long constant pool slot at index {idx}");
                    }
                    entries.push(CpEntry::Empty);
                    idx += 2;
                }
                6 => {
                    entries.push(CpEntry::Double(r.read_u64()?));
                    if idx + 1 >= cp_count {
                        bail!("truncated Double constant pool slot at index {idx}");
                    }
                    entries.push(CpEntry::Empty);
                    idx += 2;
                }
                7 => {
                    entries.push(CpEntry::Class(r.read_u16()?));
                    idx += 1;
                }
                8 => {
                    entries.push(CpEntry::String(r.read_u16()?));
                    idx += 1;
                }
                9 => {
                    let c = r.read_u16()?;
                    let nt = r.read_u16()?;
                    entries.push(CpEntry::Fieldref(c, nt));
                    idx += 1;
                }
                10 => {
                    let c = r.read_u16()?;
                    let nt = r.read_u16()?;
                    entries.push(CpEntry::Methodref(c, nt));
                    idx += 1;
                }
                11 => {
                    let c = r.read_u16()?;
                    let nt = r.read_u16()?;
                    entries.push(CpEntry::InterfaceMethodref(c, nt));
                    idx += 1;
                }
                12 => {
                    let n = r.read_u16()?;
                    let d = r.read_u16()?;
                    entries.push(CpEntry::NameAndType(n, d));
                    idx += 1;
                }
                15 => {
                    let kind = r.read_u8()?;
                    let ref_idx = r.read_u16()?;
                    entries.push(CpEntry::MethodHandle(kind, ref_idx));
                    idx += 1;
                }
                16 => {
                    entries.push(CpEntry::MethodType(r.read_u16()?));
                    idx += 1;
                }
                17 => {
                    let bsm = r.read_u16()?;
                    let nt = r.read_u16()?;
                    entries.push(CpEntry::Dynamic(bsm, nt));
                    idx += 1;
                }
                18 => {
                    let bsm = r.read_u16()?;
                    let nt = r.read_u16()?;
                    entries.push(CpEntry::InvokeDynamic(bsm, nt));
                    idx += 1;
                }
                19 => {
                    let _ = r.read_u16()?;
                    entries.push(CpEntry::Module);
                    idx += 1;
                }
                20 => {
                    let _ = r.read_u16()?;
                    entries.push(CpEntry::Package);
                    idx += 1;
                }
                other => bail!("unknown constant pool tag {other} at slot {idx}"),
            }
        }

        Ok(Self {
            minor_version,
            major_version,
            after_offset: r.pos,
            entries,
        })
    }

    #[inline]
    fn get(&self, index: u16) -> Result<CpEntry<'a>> {
        self.entries
            .get(index as usize)
            .copied()
            .ok_or_else(|| anyhow::anyhow!("constant pool index {index} out of bounds"))
    }

    /// Decode a `CONSTANT_Utf8` slot as Rust UTF-8 `String`.
    pub fn utf8(&self, index: u16) -> Result<String> {
        match self.get(index)? {
            CpEntry::Utf8(raw) => Ok(mutf8::decode(raw)?),
            other => bail!("expected CONSTANT_Utf8 at #{index}, found {other:?}"),
        }
    }

    /// Resolve a `CONSTANT_Class` slot to its internal name / array descriptor.
    pub fn class_name(&self, index: u16) -> Result<String> {
        match self.get(index)? {
            CpEntry::Class(name_idx) => self.utf8(name_idx),
            other => bail!("expected CONSTANT_Class at #{index}, found {other:?}"),
        }
    }

    /// Resolve an optional `CONSTANT_Class` index (returning `None` for `0`, e.g. `java/lang/Object` super).
    pub fn optional_class_name(&self, index: u16) -> Result<Option<String>> {
        if index == 0 {
            Ok(None)
        } else {
            self.class_name(index).map(Some)
        }
    }

    /// Resolve a `CONSTANT_NameAndType` slot to `(name, descriptor)`.
    pub fn name_and_type(&self, index: u16) -> Result<(String, String)> {
        match self.get(index)? {
            CpEntry::NameAndType(name_idx, desc_idx) => {
                Ok((self.utf8(name_idx)?, self.utf8(desc_idx)?))
            }
            other => bail!("expected CONSTANT_NameAndType at #{index}, found {other:?}"),
        }
    }

    /// Resolve a `Fieldref`, `Methodref`, or `InterfaceMethodref` slot.
    pub fn member_ref(&self, index: u16) -> Result<MemberRef> {
        match self.get(index)? {
            CpEntry::Fieldref(class_idx, nt_idx) | CpEntry::Methodref(class_idx, nt_idx) => {
                let owner = self.class_name(class_idx)?;
                let (name, descriptor) = self.name_and_type(nt_idx)?;
                Ok(MemberRef {
                    owner,
                    name,
                    descriptor,
                    is_interface: false,
                })
            }
            CpEntry::InterfaceMethodref(class_idx, nt_idx) => {
                let owner = self.class_name(class_idx)?;
                let (name, descriptor) = self.name_and_type(nt_idx)?;
                Ok(MemberRef {
                    owner,
                    name,
                    descriptor,
                    is_interface: true,
                })
            }
            other => bail!("expected member ref at #{index}, found {other:?}"),
        }
    }

    /// Resolve a `CONSTANT_MethodHandle` slot.
    pub fn method_handle(&self, index: u16) -> Result<MethodHandleRef> {
        match self.get(index)? {
            CpEntry::MethodHandle(kind_raw, ref_idx) => {
                let kind = MethodHandleKind::from_u8(kind_raw)?;
                let member = self.member_ref(ref_idx)?;
                Ok(MethodHandleRef {
                    kind,
                    owner: member.owner,
                    name: member.name,
                    descriptor: member.descriptor,
                    is_interface: member.is_interface,
                })
            }
            other => bail!("expected CONSTANT_MethodHandle at #{index}, found {other:?}"),
        }
    }

    /// Resolve a `CONSTANT_InvokeDynamic` slot.
    pub fn invoke_dynamic(&self, index: u16) -> Result<InvokeDynamicRef> {
        match self.get(index)? {
            CpEntry::InvokeDynamic(bsm_index, nt_idx) => {
                let (name, descriptor) = self.name_and_type(nt_idx)?;
                Ok(InvokeDynamicRef {
                    bsm_index,
                    name,
                    descriptor,
                })
            }
            other => bail!("expected CONSTANT_InvokeDynamic at #{index}, found {other:?}"),
        }
    }

    /// Resolve a loadable constant (`Integer`, `Float`, `Long`, `Double`, `String`, `Class`,
    /// `MethodType`, `MethodHandle`, `Dynamic`, or raw `Utf8` when referenced by `ConstantValue` invalidly).
    pub fn const_value(&self, index: u16) -> Result<ConstValue> {
        match self.get(index)? {
            CpEntry::Integer(v) => Ok(ConstValue::Int(v)),
            CpEntry::Float(bits) => Ok(ConstValue::Float(bits)),
            CpEntry::Long(v) => Ok(ConstValue::Long(v)),
            CpEntry::Double(bits) => Ok(ConstValue::Double(bits)),
            CpEntry::String(utf8_idx) => Ok(ConstValue::String(self.utf8(utf8_idx)?)),
            CpEntry::Class(name_idx) => Ok(ConstValue::Class(self.utf8(name_idx)?)),
            CpEntry::MethodType(desc_idx) => Ok(ConstValue::MethodType(self.utf8(desc_idx)?)),
            CpEntry::MethodHandle(_, _) => Ok(ConstValue::MethodHandle(self.method_handle(index)?)),
            CpEntry::Dynamic(bsm_index, nt_idx) => {
                let (name, descriptor) = self.name_and_type(nt_idx)?;
                Ok(ConstValue::Dynamic {
                    bsm_index,
                    name,
                    descriptor,
                })
            }
            other => bail!("expected constant value at #{index}, found {other:?}"),
        }
    }

    /// Inspect what class name (if any) a `ldc` / `ldc_w` / `ldc2_w` slot directly references.
    pub fn ldc_referenced_class(&self, index: u16) -> Result<Option<String>> {
        Ok(match self.get(index)? {
            CpEntry::Class(name_idx) => Some(self.utf8(name_idx)?),
            _ => None,
        })
    }

    /// Inspect if a `ldc` / `ldc_w` slot is a `CONSTANT_String`.
    pub fn ldc_string(&self, index: u16) -> Result<Option<String>> {
        Ok(match self.get(index)? {
            CpEntry::String(utf8_idx) => Some(self.utf8(utf8_idx)?),
            _ => None,
        })
    }
}

pub(crate) struct Reader<'a> {
    pub(crate) bytes: &'a [u8],
    pub(crate) pos: usize,
}

impl<'a> Reader<'a> {
    #[inline]
    pub(crate) fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    #[inline]
    pub(crate) fn with_pos(bytes: &'a [u8], pos: usize) -> Self {
        Self { bytes, pos }
    }

    #[inline]
    pub(crate) fn read_u8(&mut self) -> Result<u8> {
        let b = *self
            .bytes
            .get(self.pos)
            .ok_or_else(|| anyhow::anyhow!("unexpected EOF reading u8 at {}", self.pos))?;
        self.pos += 1;
        Ok(b)
    }

    #[inline]
    pub(crate) fn read_u16(&mut self) -> Result<u16> {
        let end = self.pos + 2;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| anyhow::anyhow!("unexpected EOF reading u16 at {}", self.pos))?;
        self.pos = end;
        Ok(u16::from_be_bytes([slice[0], slice[1]]))
    }

    #[inline]
    pub(crate) fn read_u32(&mut self) -> Result<u32> {
        let end = self.pos + 4;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| anyhow::anyhow!("unexpected EOF reading u32 at {}", self.pos))?;
        self.pos = end;
        Ok(u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]))
    }

    #[inline]
    pub(crate) fn read_u64(&mut self) -> Result<u64> {
        let end = self.pos + 8;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| anyhow::anyhow!("unexpected EOF reading u64 at {}", self.pos))?;
        self.pos = end;
        Ok(u64::from_be_bytes([
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
        ]))
    }

    #[inline]
    pub(crate) fn read_bytes(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| anyhow::anyhow!("length overflow at {}", self.pos))?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| anyhow::anyhow!("unexpected EOF reading {len} bytes at {}", self.pos))?;
        self.pos = end;
        Ok(slice)
    }
}
