//! ULEB128, ULEB128p1, and SLEB128 encoders for Android DEX tables and bytecode metadata.

/// Encode an unsigned 32-bit integer as ULEB128.
#[inline]
pub fn write_uleb128(out: &mut Vec<u8>, mut val: u32) {
    loop {
        let mut byte = (val & 0x7f) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if val == 0 {
            break;
        }
    }
}

/// Return the encoded byte length of `val` as ULEB128 (`1..=5`).
#[inline]
pub fn uleb128_size(mut val: u32) -> usize {
    let mut bytes = 1usize;
    while val >= 0x80 {
        val >>= 7;
        bytes += 1;
    }
    bytes
}

/// Encode `val + 1` as ULEB128 (`NO_INDEX = -1` encodes as `0`).
#[inline]
pub fn write_uleb128p1(out: &mut Vec<u8>, val: i32) {
    write_uleb128(out, (val + 1) as u32);
}

/// Encode a signed 32-bit integer as SLEB128.
#[inline]
pub fn write_sleb128(out: &mut Vec<u8>, mut val: i32) {
    loop {
        let byte = (val & 0x7f) as u8;
        val >>= 7;
        let sign_bit = (byte & 0x40) != 0;
        let done = (val == 0 && !sign_bit) || (val == -1 && sign_bit);
        if done {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_canonical_leb128_vectors() {
        let mut buf = Vec::new();
        write_uleb128(&mut buf, 0);
        write_uleb128(&mut buf, 127);
        write_uleb128(&mut buf, 128);
        write_uleb128(&mut buf, 16_256);
        assert_eq!(buf, vec![0x00, 0x7f, 0x80, 0x01, 0x80, 0x7f]);

        buf.clear();
        write_uleb128p1(&mut buf, -1);
        write_uleb128p1(&mut buf, 0);
        assert_eq!(buf, vec![0x00, 0x01]);

        buf.clear();
        write_sleb128(&mut buf, -1);
        write_sleb128(&mut buf, -128);
        write_sleb128(&mut buf, 127);
        assert_eq!(buf, vec![0x7f, 0x80, 0x7f, 0xff, 0x00]);
    }
}
