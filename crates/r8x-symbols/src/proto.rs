//! Ordered protobuf wire fields for rewriting selected parts of Android and Kotlin metadata.

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Wire {
    Var(u64),
    Fixed64(u64),
    Bytes(Vec<u8>),
    Fixed32(u32),
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Message {
    pub fields: Vec<(u32, Wire)>,
}

pub fn read_varint(input: &mut &[u8]) -> Option<u64> {
    let mut value = 0;
    for shift in (0..64).step_by(7) {
        let (&byte, rest) = input.split_first()?;
        *input = rest;
        if shift == 63 && byte > 1 {
            return None;
        }
        value |= u64::from(byte & 0x7f) << shift;
        if byte < 0x80 {
            return Some(value);
        }
    }
    None
}

pub fn write_varint(output: &mut Vec<u8>, mut value: u64) {
    while value >= 0x80 {
        output.push(value as u8 | 0x80);
        value >>= 7;
    }
    output.push(value as u8);
}

impl Message {
    pub fn decode(mut input: &[u8]) -> Option<Self> {
        let mut fields = Vec::new();
        while !input.is_empty() {
            let tag = read_varint(&mut input)?;
            let number = u32::try_from(tag >> 3).ok()?;
            if !(1..1 << 29).contains(&number) {
                return None;
            }
            let value = match tag & 7 {
                0 => Wire::Var(read_varint(&mut input)?),
                1 => {
                    let (bytes, rest) = input.split_at_checked(8)?;
                    input = rest;
                    Wire::Fixed64(u64::from_le_bytes(bytes.try_into().ok()?))
                }
                2 => {
                    let len = usize::try_from(read_varint(&mut input)?).ok()?;
                    let (bytes, rest) = input.split_at_checked(len)?;
                    input = rest;
                    Wire::Bytes(bytes.to_owned())
                }
                5 => {
                    let (bytes, rest) = input.split_at_checked(4)?;
                    input = rest;
                    Wire::Fixed32(u32::from_le_bytes(bytes.try_into().ok()?))
                }
                _ => return None,
            };
            fields.push((number, value));
        }
        Some(Self { fields })
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut output = Vec::new();
        for (number, value) in &self.fields {
            let kind = match value {
                Wire::Var(_) => 0,
                Wire::Fixed64(_) => 1,
                Wire::Bytes(_) => 2,
                Wire::Fixed32(_) => 5,
            };
            write_varint(&mut output, (u64::from(*number) << 3) | kind);
            match value {
                Wire::Var(value) => write_varint(&mut output, *value),
                Wire::Fixed64(value) => output.extend(value.to_le_bytes()),
                Wire::Bytes(bytes) => {
                    write_varint(&mut output, bytes.len() as u64);
                    output.extend(bytes);
                }
                Wire::Fixed32(value) => output.extend(value.to_le_bytes()),
            }
        }
        output
    }

    pub fn var(&self, number: u32) -> Option<u64> {
        self.fields.iter().rev().find_map(|(tag, value)| match value {
            Wire::Var(value) if *tag == number => Some(*value),
            _ => None,
        })
    }

    pub fn bytes(&self, number: u32) -> Option<&[u8]> {
        self.fields.iter().rev().find_map(|(tag, value)| match value {
            Wire::Bytes(bytes) if *tag == number => Some(bytes.as_slice()),
            _ => None,
        })
    }

    pub fn set_var(&mut self, number: u32, value: u64) {
        if let Some((_, Wire::Var(old))) = self.fields.iter_mut().rev().find(|(tag, wire)| {
            *tag == number && matches!(wire, Wire::Var(_))
        }) {
            *old = value;
        } else {
            self.fields.push((number, Wire::Var(value)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_field_order_and_unknown_fixed_width_values() {
        let message = Message {
            fields: vec![
                (1, Wire::Var(1)),
                (4, Wire::Fixed64(u64::MAX)),
                (1, Wire::Var(2)),
                (3, Wire::Bytes(vec![0; 130])),
                (7, Wire::Fixed32(u32::MAX)),
            ],
        };
        assert_eq!(Message::decode(&message.encode()), Some(message.clone()));
        assert_eq!(message.var(1), Some(2));
    }

    #[test]
    fn rejects_truncation_and_overflow() {
        assert!(Message::decode(&[0]).is_none());
        assert!(Message::decode(&[10, 2, 1]).is_none());
        assert!(Message::decode(&[13, 1, 2]).is_none());
        assert!(read_varint(&mut &[0xff; 10][..]).is_none());
    }
}
