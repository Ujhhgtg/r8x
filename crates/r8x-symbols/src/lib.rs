//! Core symbol tables, dense IDs, MUTF-8 codec, and ProGuard keep bitflags.

pub mod ids;
pub mod keep_flags;
pub mod mutf8;
pub mod proto;
pub mod string_pool;

pub use ids::{ClassId, FieldId, MethodId, ProtoId, StringId, TypeId};
pub use keep_flags::KeepFlags;
pub use string_pool::StringPool;
