//! DEX `debug_info_item` encoder for source line number tables.

use crate::leb128::{write_sleb128, write_uleb128, write_uleb128p1};

const DBG_END_SEQUENCE: u8 = 0x00;
const DBG_ADVANCE_PC: u8 = 0x01;
const DBG_ADVANCE_LINE: u8 = 0x02;
const DBG_FIRST_SPECIAL: i32 = 0x0a;
const DBG_LINE_BASE: i32 = -4;
const DBG_LINE_RANGE: i32 = 15;

/// Maximum DEX PC code-unit offset eligible for shared `pc2pc` debug tables.
pub const PC2PC_MAX_PC: u32 = 16_384;

const PC2PC_BUCKETS: [u32; 11] = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16_384];

/// Return the smallest shared `pc2pc` bucket >= `last_pc`, or `None` if `last_pc > PC2PC_MAX_PC`.
#[allow(dead_code)]
#[inline]
pub fn pc2pc_bucket(last_pc: u32) -> Option<u32> {
    PC2PC_BUCKETS.iter().copied().find(|&b| last_pc <= b)
}

/// Encode a shared `pc2pc` `debug_info_item` mapping `pc -> pc + 1` up to `max_pc`.
pub fn encode_pc2pc_debug_info(param_count: usize, max_pc: u32) -> Vec<u8> {
    encode_pc2pc_debug_info_with_base(param_count, max_pc, 1)
}

/// Encode a shared `pc2pc` `debug_info_item` mapping `pc -> line_start + pc` up to `max_pc`.
pub fn encode_pc2pc_debug_info_with_base(param_count: usize, max_pc: u32, line_start: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(param_count + max_pc as usize + 8);
    write_uleb128(&mut out, line_start);
    write_uleb128(&mut out, param_count as u32);
    for _ in 0..param_count {
        write_uleb128p1(&mut out, -1); // NO_INDEX parameter name
    }
    // 0x0e: special opcode (addr_diff = 0, line_diff = 0) -> (pc=0, line=line_start).
    out.push(0x0e);
    // 0x1e: special opcode (addr_diff = 1, line_diff = +1) -> advances (pc += 1, line += 1).
    out.resize(out.len() + max_pc as usize, 0x1e);
    out.push(DBG_END_SEQUENCE);
    out
}

/// Convert `debug_entries` `(pc, ir_line)` into 1-based PC-to-PC line spans `(start, end, ir_line)`.
pub fn build_pc2pc_spans(debug_entries: &[(u32, u32)], insns_len: u32) -> Vec<(u32, u32, u32)> {
    build_pc2pc_spans_with_base(debug_entries, insns_len, 1)
}

/// Convert `debug_entries` `(pc, ir_line)` into `line_start`-based PC spans `(start, end, ir_line)`.
pub fn build_pc2pc_spans_with_base(
    debug_entries: &[(u32, u32)],
    insns_len: u32,
    line_start: u32,
) -> Vec<(u32, u32, u32)> {
    let offset = line_start.saturating_sub(1);
    if debug_entries.is_empty() || insns_len == 0 {
        return Vec::new();
    }
    let mut norm: Vec<(u32, u32)> = Vec::with_capacity(debug_entries.len());
    for &(pc, line) in debug_entries {
        if pc >= insns_len {
            continue;
        }
        if let Some(last) = norm.last_mut()
            && last.0 == pc
        {
            last.1 = line;
        } else {
            norm.push((pc, line));
        }
    }
    if norm.is_empty() {
        return Vec::new();
    }
    let mut spans: Vec<(u32, u32, u32)> = Vec::with_capacity(norm.len());
    for i in 0..norm.len() {
        let start = offset + if i == 0 { 1 } else { norm[i].0 + 1 };
        let end = offset
            + if i + 1 < norm.len() {
                norm[i + 1].0
            } else {
                insns_len
            };
        let line = norm[i].1;
        if start <= end {
            if let Some(last) = spans.last_mut()
                && last.1 + 1 == start
                && last.2 == line
            {
                last.1 = end;
            } else {
                spans.push((start, end, line));
            }
        }
    }
    spans
}

/// Encode `(pc_code_units, line_number)` pairs into a DEX `debug_info_item`.
pub fn encode_debug_info(param_count: usize, entries: &[(u32, u32)]) -> Option<Vec<u8>> {
    if entries.is_empty() {
        return None;
    }

    let first_line = entries[0].1;
    let mut out = Vec::with_capacity(entries.len() * 2 + param_count + 8);
    write_uleb128(&mut out, first_line);
    write_uleb128(&mut out, param_count as u32);
    for _ in 0..param_count {
        write_uleb128p1(&mut out, -1); // NO_INDEX parameter name
    }

    let mut cur_pc = 0i32;
    let mut cur_line = first_line as i32;

    for &(pc, line) in entries {
        let addr_diff = (pc as i32) - cur_pc;
        let line_diff = (line as i32) - cur_line;
        if addr_diff < 0 {
            continue;
        }
        if addr_diff == 0 && line_diff == 0 && cur_pc != 0 {
            continue;
        }

        // Check if special opcode can encode both deltas in 1 byte.
        let adj_line = line_diff - DBG_LINE_BASE;
        if (0..DBG_LINE_RANGE).contains(&adj_line) {
            let opcode = DBG_FIRST_SPECIAL + adj_line + addr_diff * DBG_LINE_RANGE;
            if (DBG_FIRST_SPECIAL..=0xff).contains(&opcode) {
                out.push(opcode as u8);
                cur_pc = pc as i32;
                cur_line = line as i32;
                continue;
            }
        }

        if addr_diff > 0 {
            out.push(DBG_ADVANCE_PC);
            write_uleb128(&mut out, addr_diff as u32);
            cur_pc = pc as i32;
        }
        if line_diff != 0 {
            out.push(DBG_ADVANCE_LINE);
            write_sleb128(&mut out, line_diff);
            cur_line = line as i32;
        }
        // Emit special opcode for (addr_diff=0, line_diff=0) to record the pc/line position.
        out.push((DBG_FIRST_SPECIAL - DBG_LINE_BASE) as u8);
    }

    out.push(DBG_END_SEQUENCE);
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_shared_pc2pc_debug_info_and_builds_spans() {
        assert_eq!(pc2pc_bucket(0), Some(16));
        assert_eq!(pc2pc_bucket(19), Some(32));
        assert_eq!(pc2pc_bucket(2048), Some(2048));
        assert_eq!(pc2pc_bucket(2049), Some(4096));
        assert_eq!(pc2pc_bucket(16_384), Some(16_384));
        assert_eq!(pc2pc_bucket(16_385), None);

        let bytes = encode_pc2pc_debug_info(0, 19);
        assert_eq!(bytes.len(), 23);
        assert_eq!(bytes[0], 1);
        assert_eq!(bytes[1], 0);
        assert_eq!(bytes[2], 14);
        assert!(bytes[3..22].iter().all(|&b| b == 30));
        assert_eq!(bytes[22], 0);

        let spans = build_pc2pc_spans(&[(0, 115), (8, 114)], 13);
        assert_eq!(spans, vec![(1, 8, 115), (9, 13, 114)]);

        let dedup_spans = build_pc2pc_spans(&[(0, 40), (2, 40), (5, 42)], 7);
        assert_eq!(dedup_spans, vec![(1, 5, 40), (6, 7, 42)]);

        let ranked_bytes = encode_pc2pc_debug_info_with_base(1, 4, 513);
        assert_eq!(ranked_bytes[0], 0x81);
        assert_eq!(ranked_bytes[1], 0x04);
        let ranked_spans = build_pc2pc_spans_with_base(&[(0, 10), (2, 20)], 5, 513);
        assert_eq!(ranked_spans, vec![(513, 514, 10), (515, 517, 20)]);
    }
}
