//! Modified UTF-8 (MUTF-8) codec and UTF-16 ordering for JVM classfiles and Android DEX.

use std::cmp::Ordering;

/// Errors returned while decoding Modified UTF-8 bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecodeError {
    Truncated,
    InvalidLead(u8),
    InvalidContinuation(u8),
}

impl std::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Truncated => f.write_str("truncated modified UTF-8 sequence"),
            Self::InvalidLead(b) => write!(f, "invalid modified UTF-8 lead byte 0x{b:02x}"),
            Self::InvalidContinuation(b) => {
                write!(f, "invalid modified UTF-8 continuation byte 0x{b:02x}")
            }
        }
    }
}

impl std::error::Error for DecodeError {}

/// Result of encoding a UTF-8 string into Modified UTF-8.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedMutf8 {
    /// Modified UTF-8 bytes (without a trailing NUL byte).
    pub bytes: Vec<u8>,
    /// Number of UTF-16 code units (used by DEX `string_data_item` ULEB128 header).
    pub utf16_len: u32,
}

/// Noncharacter sentinel used to losslessly represent unpaired UTF-16 surrogates
/// (`0xD800..=0xDFFF`) inside a valid Rust UTF-8 `String`:
/// - `\u{FDD0}` + `U+E000..=U+E7FF` encodes unpaired surrogate `0xD800 + (c - 0xE000)`.
/// - `\u{FDD0}` + `\u{E800}` escapes a literal `0xFDD0` code unit when followed by
///   `0xE000..=0xE800` or at string end (to stay safe across concatenation).
const SURROGATE_SENTINEL: char = '\u{FDD0}';
const SURROGATE_BASE: u32 = 0xE000;
const SURROGATE_END: u32 = 0xE7FF;
const SENTINEL_ESCAPE: char = '\u{E800}';

/// Iterate over the exact UTF-16 code units represented by `value`,
/// decoding any sentinel-escaped unpaired surrogates back to `0xD800..=0xDFFF`.
pub fn utf16_units(value: &str) -> Utf16Units<'_> {
    Utf16Units {
        chars: value.chars(),
        pending: None,
    }
}

/// Iterator over UTF-16 code units of a sentinel-encoded string.
pub struct Utf16Units<'a> {
    chars: std::str::Chars<'a>,
    pending: Option<u16>,
}

impl Iterator for Utf16Units<'_> {
    type Item = u16;

    #[inline]
    fn next(&mut self) -> Option<u16> {
        if let Some(u) = self.pending.take() {
            return Some(u);
        }
        let c = self.chars.next()?;
        if c == SURROGATE_SENTINEL {
            let mut lookahead = self.chars.clone();
            if let Some(next_c) = lookahead.next() {
                let code = next_c as u32;
                if (SURROGATE_BASE..=SURROGATE_END).contains(&code) {
                    self.chars = lookahead;
                    return Some((0xD800 + (code - SURROGATE_BASE)) as u16);
                }
                if next_c == SENTINEL_ESCAPE {
                    self.chars = lookahead;
                    return Some(SURROGATE_SENTINEL as u16);
                }
            }
            return Some(SURROGATE_SENTINEL as u16);
        }
        let code = c as u32;
        if code <= 0xFFFF {
            Some(code as u16)
        } else {
            let v = code - 0x1_0000;
            let hi = (0xD800 + (v >> 10)) as u16;
            let lo = (0xDC00 + (v & 0x3FF)) as u16;
            self.pending = Some(lo);
            Some(hi)
        }
    }
}

/// Compare two strings in DEX canonical unsigned UTF-16 code-unit order.
#[inline]
pub fn utf16_cmp(a: &str, b: &str) -> Ordering {
    utf16_units(a).cmp(utf16_units(b))
}

/// Encode a Rust UTF-8 string into Modified UTF-8 bytes and its UTF-16 code-unit length.
pub fn encode(value: &str) -> EncodedMutf8 {
    if value.bytes().all(|b| b.is_ascii() && b != 0) {
        return EncodedMutf8 {
            bytes: value.as_bytes().to_vec(),
            utf16_len: u32::try_from(value.len()).expect("string exceeds u32 length"),
        };
    }

    let mut bytes = Vec::with_capacity(value.len() + 4);
    let mut utf16_len = 0u32;
    for unit in utf16_units(value) {
        utf16_len = utf16_len
            .checked_add(1)
            .expect("UTF-16 string length exceeds u32");
        match unit {
            0x0000 => {
                bytes.push(0xc0);
                bytes.push(0x80);
            }
            0x0001..=0x007f => bytes.push(unit as u8),
            0x0080..=0x07ff => {
                bytes.push(0xc0 | ((unit >> 6) as u8));
                bytes.push(0x80 | ((unit & 0x3f) as u8));
            }
            0x0800..=0xffff => {
                bytes.push(0xe0 | ((unit >> 12) as u8));
                bytes.push(0x80 | (((unit >> 6) & 0x3f) as u8));
                bytes.push(0x80 | ((unit & 0x3f) as u8));
            }
        }
    }

    EncodedMutf8 { bytes, utf16_len }
}

/// Decode Modified UTF-8 bytes up to (but not including) an optional unencoded NUL terminator.
pub fn decode(bytes: &[u8]) -> Result<String, DecodeError> {
    if bytes.iter().all(|&byte| byte.is_ascii() && byte != 0) {
        // SAFETY: checked that every byte is non-zero ASCII.
        return Ok(unsafe { std::str::from_utf8_unchecked(bytes) }.to_owned());
    }

    let mut units = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == 0 {
            break;
        }
        let (unit, width) = match b {
            0x01..=0x7f => (b as u16, 1),
            0xc0..=0xdf => {
                let b1 = *bytes.get(i + 1).ok_or(DecodeError::Truncated)?;
                if b1 & 0xc0 != 0x80 {
                    return Err(DecodeError::InvalidContinuation(b1));
                }
                ((((b & 0x1f) as u16) << 6) | (b1 & 0x3f) as u16, 2)
            }
            0xe0..=0xef => {
                let b1 = *bytes.get(i + 1).ok_or(DecodeError::Truncated)?;
                let b2 = *bytes.get(i + 2).ok_or(DecodeError::Truncated)?;
                if b1 & 0xc0 != 0x80 {
                    return Err(DecodeError::InvalidContinuation(b1));
                }
                if b2 & 0xc0 != 0x80 {
                    return Err(DecodeError::InvalidContinuation(b2));
                }
                (
                    (((b & 0x0f) as u16) << 12) | (((b1 & 0x3f) as u16) << 6) | (b2 & 0x3f) as u16,
                    3,
                )
            }
            _ => return Err(DecodeError::InvalidLead(b)),
        };
        units.push(unit);
        i += width;
    }

    let mut out = String::with_capacity(units.len());
    let mut idx = 0;
    while idx < units.len() {
        let unit = units[idx];
        if (0xd800..=0xdbff).contains(&unit) {
            if let Some(&next) = units.get(idx + 1)
                && (0xdc00..=0xdfff).contains(&next)
            {
                let scalar = 0x1_0000 + (((unit as u32 - 0xd800) << 10) | (next as u32 - 0xdc00));
                out.push(char::from_u32(scalar).expect("valid surrogate pair"));
                idx += 2;
                continue;
            }
            out.push(SURROGATE_SENTINEL);
            out.push(
                char::from_u32(SURROGATE_BASE + (unit as u32 - 0xd800))
                    .expect("valid surrogate escape"),
            );
            idx += 1;
        } else if (0xdc00..=0xdfff).contains(&unit) {
            out.push(SURROGATE_SENTINEL);
            out.push(
                char::from_u32(SURROGATE_BASE + (unit as u32 - 0xd800))
                    .expect("valid surrogate escape"),
            );
            idx += 1;
        } else if unit == SURROGATE_SENTINEL as u16 {
            let needs_escape = match units.get(idx + 1).copied() {
                None => true,
                Some(next) => (SURROGATE_BASE..=SENTINEL_ESCAPE as u32).contains(&(next as u32)),
            };
            out.push(SURROGATE_SENTINEL);
            if needs_escape {
                out.push(SENTINEL_ESCAPE);
            }
            idx += 1;
        } else {
            out.push(char::from_u32(unit as u32).expect("valid UTF-16 unit"));
            idx += 1;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrips_ascii_nul_cjk_and_surrogate_pairs() {
        for sample in ["", "Lcom/example/Foo;", "a\0b", "你好世界", "😀🎉", "a\0你好😀"] {
            let encoded = encode(sample);
            let decoded = decode(&encoded.bytes).unwrap();
            assert_eq!(decoded, sample);
            assert_eq!(encoded.utf16_len as usize, sample.encode_utf16().count());
        }
    }

    #[test]
    fn decodes_explicit_mutf8_sequences() {
        assert_eq!(decode(b"a\xc0\x80b\0ignored").unwrap(), "a\0b");
        assert_eq!(decode(b"\xed\xa0\xbd\xed\xb8\x80").unwrap(), "😀");
    }

    #[test]
    fn roundtrips_unpaired_surrogates_and_sentinel_losslessly() {
        // High surrogate U+D800: ed a0 80; Low surrogate U+DC00: ed b0 80
        let raw_hi: &[u8] = b"x\xed\xa0\x80y";
        let raw_lo: &[u8] = b"x\xed\xb0\x80y";
        let raw_rev: &[u8] = b"\xed\xb0\x80\xed\xa0\x80";
        let dec_hi = decode(raw_hi).unwrap();
        let dec_lo = decode(raw_lo).unwrap();
        let dec_rev = decode(raw_rev).unwrap();
        assert_ne!(dec_hi, dec_lo);

        let enc_hi = encode(&dec_hi);
        let enc_lo = encode(&dec_lo);
        let enc_rev = encode(&dec_rev);
        assert_eq!(enc_hi.bytes, raw_hi);
        assert_eq!(enc_hi.utf16_len, 3);
        assert_eq!(enc_lo.bytes, raw_lo);
        assert_eq!(enc_lo.utf16_len, 3);
        assert_eq!(enc_rev.bytes, raw_rev);
        assert_eq!(enc_rev.utf16_len, 2);
        assert_eq!(utf16_cmp(&dec_hi, &dec_lo), Ordering::Less);

        // Literal MUTF-8 U+FDD0 followed by PUA U+E000 must also round-trip losslessly.
        let raw_lit: &[u8] = b"\xef\xb7\x90\xee\x80\x80";
        let dec_lit = decode(raw_lit).unwrap();
        let enc_lit = encode(&dec_lit);
        assert_eq!(enc_lit.bytes, raw_lit);
        assert_eq!(enc_lit.utf16_len, 2);
    }

    #[test]
    fn utf16_cmp_differs_from_utf8_for_supplementary_vs_private_use() {
        let supp = "\u{10000}";
        let pua = "\u{e000}";
        assert_eq!(utf16_cmp(supp, pua), Ordering::Less);
        assert_eq!(supp.cmp(pua), Ordering::Greater);
    }
}
