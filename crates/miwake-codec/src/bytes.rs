//! ファイルの中の数値の読み取り。位置と長さを確かめ、足りなければ `None` を返す。

/// `at` から始まるリトルエンディアンの u16。
pub(crate) fn u16_le(b: &[u8], at: usize) -> Option<u16> {
    let s = b.get(at..at.checked_add(2)?)?;
    Some(u16::from_le_bytes([s[0], s[1]]))
}

/// `at` から始まるリトルエンディアンの u32。
pub(crate) fn u32_le(b: &[u8], at: usize) -> Option<u32> {
    let s = b.get(at..at.checked_add(4)?)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_inside_and_rejects_outside() {
        let b = [0x01, 0x02, 0x03, 0x04, 0x05];
        assert_eq!(u16_le(&b, 0), Some(0x0201));
        assert_eq!(u16_le(&b, 3), Some(0x0504));
        assert_eq!(u16_le(&b, 4), None);
        assert_eq!(u32_le(&b, 1), Some(0x0504_0302));
        assert_eq!(u32_le(&b, 2), None);
        // 位置が大きくても桁あふれせずに None
        assert_eq!(u16_le(&b, usize::MAX), None);
        assert_eq!(u32_le(&b, usize::MAX - 1), None);
    }
}
