// The generated data contains literal runs and back-references. Decoding
// happens once per immutable table or straight-line plan, never per lookup.
fn unpack(hex: &[u8]) -> Vec<u8> {
    let digit = |byte: u8| match byte {
        b'0'..=b'9' => byte - b'0',
        b'a'..=b'f' => byte - b'a' + 10,
        _ => unreachable!("invalid generated hexadecimal digit"),
    };
    let mut encoded = hex
        .chunks_exact(2)
        .map(|pair| digit(pair[0]) << 4 | digit(pair[1]));
    let mut bytes = Vec::new();

    while let Some(header) = encoded.next() {
        let length = usize::from(header & 0x7f);

        if header < 128 {
            bytes.extend(encoded.by_ref().take(length + 1));
            continue;
        }

        let mut field = || {
            let raw = std::array::from_fn(|_| encoded.next().expect("back-reference"));

            u32::from_le_bytes(raw) as usize
        };
        let count = match header {
            u8::MAX => field(),
            _ => length + 4,
        };
        let start = bytes.len() - field();

        for index in start..start + count {
            bytes.push(bytes[index]);
        }
    }

    bytes
}
