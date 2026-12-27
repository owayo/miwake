//! 同じチャネルに続けて当てる階調操作の対応表を合成する。

use miwake_core::{Image, Result, SampleType};
use miwake_ops::Channels;
use miwake_ops::tone::{PointOp, lut_u8};

use super::{Op, at_op};

/// 1 つのサンプルだけで結果が決まる操作。ここでは引数を検査しない。
fn point_op(op: &Op) -> Option<(Channels, PointOp<'_>)> {
    Some(match op {
        Op::Levels { levels, channels } => (*channels, PointOp::Levels(levels)),
        Op::Gamma { g, channels } => (*channels, PointOp::Gamma(*g)),
        Op::BrightnessContrast {
            brightness,
            contrast,
            channels,
        } => (
            *channels,
            PointOp::BrightnessContrast(*brightness, *contrast),
        ),
        Op::Curves { points, channels } => (*channels, PointOp::Curves(points)),
        Op::Invert { channels } => (*channels, PointOp::Invert),
        Op::Threshold { value, channels } => (*channels, PointOp::Threshold(*value)),
        Op::Posterize { levels, channels } => (*channels, PointOp::Posterize(*levels)),
        Op::Lut { table, channels } => (*channels, PointOp::Lut(table)),
        _ => return None,
    })
}

/// 先頭から 2 段以上まとめられるときだけ、出力と処理した操作数を返す。
pub(super) fn run(img: &Image, ops: &[Op], start: usize) -> Result<Option<(Image, usize)>> {
    // 乗算済みなら各段の非乗算・再乗算の丸めがあるので、1 段ずつ実行する。
    if ops.len() < 2 || img.sample_type() != SampleType::U8 || img.format().premultiplied {
        return Ok(None);
    }
    let Some((channels, first)) = point_op(&ops[0]) else {
        return Ok(None);
    };
    let mut rest = ops[1..]
        .iter()
        .map_while(|op| {
            let (ch, point) = point_op(op)?;
            (ch == channels).then_some(point)
        })
        .peekable();
    if rest.peek().is_none() {
        return Ok(None);
    }

    let mut table = first.table_u8().map_err(at_op(start, &ops[0]))?;
    // 即時の操作と同じく、先頭の引数検査の後、次の操作の前にチャネルを検査する。
    channels
        .mask_for(img.layout())
        .map_err(at_op(start, &ops[0]))?;
    let mut count = 1;
    for point in rest {
        let next = point
            .table_u8()
            .map_err(at_op(start + count, &ops[count]))?;
        for value in &mut table {
            *value = next[*value as usize];
        }
        count += 1;
    }
    let out = lut_u8(img, &table, channels).map_err(at_op(start, &ops[0]))?;
    Ok(Some((out, count)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Layout, Pipeline};

    #[test]
    fn only_combine_consecutive_straight_u8_tones_on_the_same_channels() {
        let img = Image::from_fn_u8(1, 1, Layout::Rgba, |_, _, c| c as u8).unwrap();
        let p = Pipeline::new()
            .gamma(2.2)
            .invert()
            .threshold(0.5)
            .invert_with(Channels::Alpha)
            .normalize()
            .invert();
        let ops = p.ops();
        assert_eq!(run(&img, ops, 0).unwrap().unwrap().1, 3);
        assert_eq!(run(&img, &ops[1..], 1).unwrap().unwrap().1, 2);
        for i in 2..ops.len() {
            assert!(run(&img, &ops[i..], i).unwrap().is_none());
        }
        let pm = img.with_premultiplied(true);
        assert!(run(&pm, ops, 0).unwrap().is_none());
    }
}
