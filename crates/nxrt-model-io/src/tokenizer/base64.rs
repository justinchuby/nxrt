const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub(super) fn encode(input: &[u8]) -> String {
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let a = chunk[0];
        let b = chunk.get(1).copied().unwrap_or(0);
        let c = chunk.get(2).copied().unwrap_or(0);
        out.push(char::from(TABLE[usize::from(a >> 2)]));
        out.push(char::from(TABLE[usize::from((a & 3) << 4 | b >> 4)]));
        out.push(if chunk.len() > 1 {
            char::from(TABLE[usize::from((b & 15) << 2 | c >> 6)])
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            char::from(TABLE[usize::from(c & 63)])
        } else {
            '='
        });
    }
    out
}

pub(super) fn decode(input: &str) -> Option<Vec<u8>> {
    const REVERSE: [u8; 256] = {
        let mut reverse = [u8::MAX; 256];
        let mut i = 0;
        while i < TABLE.len() {
            reverse[TABLE[i] as usize] = i as u8;
            i += 1;
        }
        reverse
    };
    let digit = |byte: u8| {
        let value = REVERSE[usize::from(byte)];
        (value < 64).then_some(value)
    };
    let mut chunks = input.as_bytes().chunks_exact(4);
    if !chunks.remainder().is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(chunks.len() * 3);
    while let Some(chunk) = chunks.next() {
        let a = digit(chunk[0])?;
        let b = digit(chunk[1])?;
        out.push(a << 2 | b >> 4);
        match (chunk[2], chunk[3]) {
            (b'=', b'=') if chunks.len() == 0 && b & 15 == 0 => {}
            (c, b'=') if chunks.len() == 0 => {
                let c = digit(c)?;
                if c & 3 != 0 {
                    return None;
                }
                out.push(b << 4 | c >> 2);
            }
            (c, d) => {
                let c = digit(c)?;
                let d = digit(d)?;
                out.push(b << 4 | c >> 2);
                out.push(c << 6 | d);
            }
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standard_padding_and_invalid_tail_bits() {
        for (plain, encoded) in [(b"f".as_slice(), "Zg=="), (b"fo", "Zm8="), (b"foo", "Zm9v")] {
            assert_eq!(encode(plain), encoded);
            assert_eq!(decode(encoded).unwrap(), plain);
        }
        for invalid in ["Zg=", "Zh==", "Zm9=", "Zg==AAAA", "Zg=Z", "Zg-_"] {
            assert!(decode(invalid).is_none(), "{invalid}");
        }
    }
}
