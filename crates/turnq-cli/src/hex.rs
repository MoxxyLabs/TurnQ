use std::fmt::Write as _;

/// Lowercase hexadecimal, the form digests are stored and compared in.
pub(crate) fn encode(bytes: &[u8]) -> String {
    let mut text = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        let _ = write!(text, "{byte:02x}");
    }
    text
}
