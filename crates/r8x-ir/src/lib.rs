//! Typed virtual-register IR, index-only tree shaking, JVM lowering, and Java 8-21 desugaring.

pub mod art_profile;
pub mod attributes;
pub mod desugar;
pub mod ir;
pub mod lower;
pub mod obfuscate;
pub mod opt;
pub mod shake;

pub use attributes::{
    apply_keep_attributes, apply_keep_attributes_with_mode, apply_keep_attributes_with_options,
};
pub use desugar::{desugar_program, desugar_program_with_min_sdk};
pub use ir::{
    AnnotationElement, AnnotationValue, AnnotationVisibility, ArrayElemKind, BasicBlock, BlockId,
    CatchHandler, CmpCond, DexInvokeKind, EnclosingMethod, ExternalClassInfo, ExternalHierarchy,
    InlineFrame, InnerClassInfo, IrClass, IrField, IrInsn, IrMethod, IrProgram, IrType,
    MappedLineRange, OutlineCallsite, PrimKind, RawAnnotation, RegKind, Stmt, Terminator, ValueId,
    class_internal_to_descriptor, internal_to_descriptor, parse_method_descriptor,
    parse_single_type_descriptor, polymorphic_erased_descriptor,
};
pub use lower::lower_shaken_program;
pub use obfuscate::{
    ClassMapping, FieldMapping, MappingReport, MethodMapping, apply_pc2pc_mappings,
    obfuscate_program, obfuscate_program_with_inputs, obfuscate_program_with_mapping,
    obfuscate_program_with_options,
};
pub use opt::{optimize_program, optimize_program_with_mode};
pub use r8x_classfile::{ConstValue, MethodHandleKind, MethodHandleRef};
pub use shake::{ShakeOptions, ShakenSet, shake_program, shake_program_with_options};
