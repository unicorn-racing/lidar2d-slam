//! Minimal protobuf wire-format reader (no code generation, bounds checked) and writer.

#[derive(Debug, Clone, Copy)]
pub enum Value<'a> {
    Varint(u64),
    Fixed64(u64),
    Bytes(&'a [u8]),
    Fixed32(u32),
}

#[derive(Debug)]
pub struct WireError(pub &'static str);

impl std::fmt::Display for WireError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "protobuf: {}", self.0)
    }
}
impl std::error::Error for WireError {}

pub fn varint(buf: &[u8], pos: &mut usize) -> Result<u64, WireError> {
    let mut v = 0u64;
    for shift in (0..64).step_by(7) {
        let b = *buf.get(*pos).ok_or(WireError("truncated varint"))?;
        *pos += 1;
        v |= ((b & 0x7f) as u64) << shift;
        if b & 0x80 == 0 {
            return Ok(v);
        }
    }
    Err(WireError("varint too long"))
}

/// Iterates over `(field number, value)` of one message.
pub struct Fields<'a> {
    buf: &'a [u8],
    pos: usize,
}

pub fn fields(buf: &[u8]) -> Fields<'_> {
    Fields { buf, pos: 0 }
}

impl<'a> Iterator for Fields<'a> {
    type Item = Result<(u32, Value<'a>), WireError>;
    fn next(&mut self) -> Option<Self::Item> {
        if self.pos >= self.buf.len() {
            return None;
        }
        Some((|| {
            let key = varint(self.buf, &mut self.pos)?;
            let field = (key >> 3) as u32;
            let v = match key & 7 {
                0 => Value::Varint(varint(self.buf, &mut self.pos)?),
                1 => {
                    let b = self
                        .buf
                        .get(self.pos..self.pos + 8)
                        .ok_or(WireError("truncated fixed64"))?;
                    self.pos += 8;
                    Value::Fixed64(u64::from_le_bytes(b.try_into().unwrap()))
                }
                2 => {
                    let n = varint(self.buf, &mut self.pos)? as usize;
                    let end = self
                        .pos
                        .checked_add(n)
                        .ok_or(WireError("length overflow"))?;
                    let b = self
                        .buf
                        .get(self.pos..end)
                        .ok_or(WireError("truncated bytes"))?;
                    self.pos = end;
                    Value::Bytes(b)
                }
                5 => {
                    let b = self
                        .buf
                        .get(self.pos..self.pos + 4)
                        .ok_or(WireError("truncated fixed32"))?;
                    self.pos += 4;
                    Value::Fixed32(u32::from_le_bytes(b.try_into().unwrap()))
                }
                _ => return Err(WireError("unsupported wire type")),
            };
            Ok((field, v))
        })())
    }
}

impl<'a> Value<'a> {
    pub fn f64(&self) -> f64 {
        match *self {
            Value::Fixed64(b) => f64::from_bits(b),
            _ => 0.0,
        }
    }
    pub fn f32(&self) -> f32 {
        match *self {
            Value::Fixed32(b) => f32::from_bits(b),
            _ => 0.0,
        }
    }
    pub fn i64(&self) -> i64 {
        match *self {
            Value::Varint(v) => v as i64,
            _ => 0,
        }
    }
    pub fn bytes(&self) -> &'a [u8] {
        match *self {
            Value::Bytes(b) => b,
            _ => &[],
        }
    }
}

/// Appends a repeated varint field (packed or not) to `out`.
pub fn push_repeated_varint(v: &Value, out: &mut Vec<i64>) -> Result<(), WireError> {
    match *v {
        Value::Varint(x) => out.push(x as i64),
        Value::Bytes(b) => {
            let mut p = 0;
            while p < b.len() {
                out.push(varint(b, &mut p)? as i64);
            }
        }
        _ => return Err(WireError("bad repeated varint")),
    }
    Ok(())
}

/// Protobuf writer: appends fields to a byte buffer (proto3 encoding; callers skip default
/// values where Cartographer's serializer would).
#[derive(Debug, Default, Clone)]
pub struct Writer {
    pub buf: Vec<u8>,
}

pub fn put_varint(buf: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        buf.push((v as u8) | 0x80);
        v >>= 7;
    }
    buf.push(v as u8);
}

impl Writer {
    pub fn new() -> Self {
        Self::default()
    }
    fn key(&mut self, field: u32, wire: u8) {
        put_varint(&mut self.buf, ((field as u64) << 3) | wire as u64);
    }
    /// int32/int64/uint/bool/enum (negative values as 10-byte two's complement, as protobuf).
    pub fn varint(&mut self, field: u32, v: i64) -> &mut Self {
        self.key(field, 0);
        put_varint(&mut self.buf, v as u64);
        self
    }
    pub fn f64(&mut self, field: u32, v: f64) -> &mut Self {
        self.key(field, 1);
        self.buf.extend_from_slice(&v.to_bits().to_le_bytes());
        self
    }
    pub fn f32(&mut self, field: u32, v: f32) -> &mut Self {
        self.key(field, 5);
        self.buf.extend_from_slice(&v.to_bits().to_le_bytes());
        self
    }
    pub fn bytes(&mut self, field: u32, b: &[u8]) -> &mut Self {
        self.key(field, 2);
        put_varint(&mut self.buf, b.len() as u64);
        self.buf.extend_from_slice(b);
        self
    }
    /// A sub-message (also an empty one: its presence is what proto3 `has_` reports).
    pub fn message(&mut self, field: u32, m: &Writer) -> &mut Self {
        self.bytes(field, &m.buf)
    }
    /// A packed repeated varint field (int32 values sign-extended, as protobuf).
    pub fn packed_varints(&mut self, field: u32, vals: impl IntoIterator<Item = i64>) -> &mut Self {
        let mut b = Vec::new();
        for v in vals {
            put_varint(&mut b, v as u64);
        }
        self.bytes(field, &b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writer_round_trips_through_reader() {
        let mut sub = Writer::new();
        sub.f64(1, -2.5).f32(2, 0.25);
        let mut w = Writer::new();
        w.varint(1, 300)
            .varint(2, -7)
            .message(3, &sub)
            .message(4, &Writer::new())
            .packed_varints(5, [0, 1, 65535, -3]);
        let f: Vec<_> = fields(&w.buf).collect::<Result<_, _>>().unwrap();
        assert_eq!(f.len(), 5);
        assert_eq!(f[0].1.i64(), 300);
        assert_eq!(f[1].1.i64() as i32, -7);
        let s: Vec<_> = fields(f[2].1.bytes()).collect::<Result<_, _>>().unwrap();
        assert_eq!(s[0].1.f64(), -2.5);
        assert_eq!(s[1].1.f32(), 0.25);
        assert!(f[3].1.bytes().is_empty());
        let mut v = Vec::new();
        push_repeated_varint(&f[4].1, &mut v).unwrap();
        assert_eq!(v.iter().map(|x| *x as i32).collect::<Vec<_>>(), vec![0, 1, 65535, -3]);
    }
}
