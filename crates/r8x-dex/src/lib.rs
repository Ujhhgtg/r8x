//! DEX `039` multidex partitioner, linear-scan register allocator, and canonical table emitter.

pub mod codegen;
pub mod debug;
pub mod leb128;
pub mod partition;
pub mod regalloc;
pub mod writer;

pub use partition::{PartitionLimits, partition_program};
pub use writer::{
    Pc2PcMethodMap, dex_version_for_min_sdk, emit_dex_files, emit_dex_files_with_options,
    emit_dex_files_with_pc2pc,
};
