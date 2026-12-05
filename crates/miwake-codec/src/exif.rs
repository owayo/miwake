//! EXIF の Orientation の読み取り。

/// Orientation のタグ。
const ORIENTATION: u16 = 0x0112;

/// EXIF (TIFF の形) から Orientation (1〜8) を読む。先頭の `Exif\0\0` はあってもなくてもよい。
///
/// 読めないときや 1〜8 の外の値は 1 (そのまま) とする。
pub(crate) fn orientation(data: &[u8]) -> u8 {
    let tiff = data.strip_prefix(b"Exif\0\0").unwrap_or(data);
    read_orientation(tiff).unwrap_or(1)
}

/// TIFF の先頭の IFD から Orientation を探す。
fn read_orientation(t: &[u8]) -> Option<u8> {
    let little = match t.get(0..2)? {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    let u16_at = |p: usize| -> Option<u16> {
        let b: [u8; 2] = t.get(p..p.checked_add(2)?)?.try_into().ok()?;
        Some(if little {
            u16::from_le_bytes(b)
        } else {
            u16::from_be_bytes(b)
        })
    };
    let u32_at = |p: usize| -> Option<u32> {
        let b: [u8; 4] = t.get(p..p.checked_add(4)?)?.try_into().ok()?;
        Some(if little {
            u32::from_le_bytes(b)
        } else {
            u32::from_be_bytes(b)
        })
    };
    if u16_at(2)? != 42 {
        return None;
    }
    let ifd = u32_at(4)? as usize;
    let count = u16_at(ifd)? as usize;
    for i in 0..count {
        let entry = ifd.checked_add(2 + i * 12)?;
        if u16_at(entry)? != ORIENTATION {
            continue;
        }
        let value = match u16_at(entry + 2)? {
            // SHORT。値は値の欄の先頭 2 バイト
            3 => u32::from(u16_at(entry + 8)?),
            // LONG
            4 => u32_at(entry + 8)?,
            _ => return None,
        };
        return (1..=8).contains(&value).then_some(value as u8);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiff(little: bool, tag: u16, ty: u16, value: u32) -> Vec<u8> {
        let mut v = Vec::new();
        let u16b = |x: u16| {
            if little {
                x.to_le_bytes()
            } else {
                x.to_be_bytes()
            }
        };
        let u32b = |x: u32| {
            if little {
                x.to_le_bytes()
            } else {
                x.to_be_bytes()
            }
        };
        v.extend_from_slice(if little { b"II" } else { b"MM" });
        v.extend_from_slice(&u16b(42));
        v.extend_from_slice(&u32b(8));
        v.extend_from_slice(&u16b(2));
        // ほかのタグを先に置く
        v.extend_from_slice(&u16b(0x010F));
        v.extend_from_slice(&u16b(2));
        v.extend_from_slice(&u32b(4));
        v.extend_from_slice(&u32b(0));
        v.extend_from_slice(&u16b(tag));
        v.extend_from_slice(&u16b(ty));
        v.extend_from_slice(&u32b(1));
        if ty == 3 {
            v.extend_from_slice(&u16b(value as u16));
            v.extend_from_slice(&[0, 0]);
        } else {
            v.extend_from_slice(&u32b(value));
        }
        v.extend_from_slice(&u32b(0));
        v
    }

    #[test]
    fn reads_both_byte_orders_and_types() {
        assert_eq!(orientation(&tiff(true, ORIENTATION, 3, 6)), 6);
        assert_eq!(orientation(&tiff(false, ORIENTATION, 3, 8)), 8);
        assert_eq!(orientation(&tiff(false, ORIENTATION, 4, 3)), 3);
        let mut prefixed = b"Exif\0\0".to_vec();
        prefixed.extend(tiff(true, ORIENTATION, 3, 5));
        assert_eq!(orientation(&prefixed), 5);
    }

    #[test]
    fn falls_back_to_one() {
        assert_eq!(orientation(&tiff(true, ORIENTATION, 3, 9)), 1);
        assert_eq!(orientation(&tiff(true, ORIENTATION, 3, 0)), 1);
        assert_eq!(orientation(&tiff(true, 0x0110, 3, 6)), 1);
        assert_eq!(orientation(&tiff(true, ORIENTATION, 2, 6)), 1);
        assert_eq!(orientation(b""), 1);
        assert_eq!(orientation(b"II*\0\xff\xff\xff\xff"), 1);
        let t = tiff(true, ORIENTATION, 3, 6);
        for n in 0..t.len() {
            let _ = orientation(&t[..n]);
        }
    }
}
