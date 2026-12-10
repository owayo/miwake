//! 色面 (彩度のある面) の上の明るいラベル。

use miwake_core::{Rect, Result};
use miwake_ops::components::{Connectivity, Labels, connected_components};

use super::geometry::{is_label_sized, page_rect};
use super::input::label_input;
use super::planes::{BandPlanes, toward_white};
use super::rows::{PanelInk, enclosure, page_ink};
use super::{Mark, PanelLabels};
use crate::layout::Candidate;
use crate::plane::{Plane, value_at_rank};
use crate::profile::{extent, runs};

/// 面の地と同じ色と見る、地の明るさとの差の上限。
const BACKGROUND_TOLERANCE: u8 = 24;

/// 彩度のある画素の連結成分 (4 近傍) を色面として、面ごとのラベルを 1 つのグループにして足す。
/// `marks` と `inks` には、グループと同じ並びで、ラベルごとの印と、面のラベルにする前のインクを足す。
pub(super) fn collect(
    planes: &BandPlanes,
    band: Rect,
    groups: &mut Vec<Vec<Candidate>>,
    marks: &mut Vec<Vec<Mark>>,
    inks: &mut Vec<Option<PanelInk>>,
) -> Result<()> {
    let components = connected_components(&planes.saturated.to_image()?, Connectivity::Four)?;
    for (index, component) in components.components().iter().enumerate() {
        let panel = component.bounds;
        // 細い罫線、アイコン、色の付いた絵のまばらな集まりは面にしない
        if panel.height < 12
            || panel.width / 2 < panel.height
            || component.pixels * 5 < panel.area() * 4
        {
            continue;
        }
        let Some((labels, ink)) = panel_labels(
            &planes.light,
            &planes.luma,
            &components,
            index as u32 + 1,
            panel,
            band,
        )?
        else {
            continue;
        };
        let (labels, label_marks): (Vec<_>, Vec<_>) = labels.into_iter().unzip();
        if !labels.is_empty() {
            groups.push(labels);
            marks.push(label_marks);
            inks.push(Some(ink));
        }
    }
    Ok(())
}

/// 色面 `panel` (帯の中の矩形。`surfaces` の番号 `id` の成分) の上のラベルとその印、ラベルにする前の
/// 面のインク。面を読まないときは `None`。
///
/// 面の地は、内側の明るさの下側の中央値。地が明るすぎる面と、地に近い画素が内側の 2/3 に満たない
/// 面は読まない。地から白までの半分より明るい画素がインク。
///
/// ラベルは、面の上下の 1/5 と左右の端 (角の縁取りとハイライト) を除いた内側から探す。面のインク
/// (行の親子の判定に使う) は、除いた範囲も含めて、面の地の内側 ([`enclosure`]) の画素のうち、インクか、
/// 輝度 `luma` でページの二値化に見える画素 ([`page_ink`]。地の輝度は内側の中央値) を全部持つ。
/// 走査の端で切れたラベルも、面のインクの射影の行では字の高さになるので、切れた印は付けない。
fn panel_labels(
    light: &Plane,
    luma: &Plane,
    surfaces: &Labels,
    id: u32,
    panel: Rect,
    band: Rect,
) -> Result<Option<PanelLabels>> {
    // 角の縁取りとハイライトを外す
    let inset = (panel.height / 5) as usize;
    let side = (panel.height / 8).max(2) as usize;
    let xs = panel.x as usize + side..panel.right() as usize - side;
    let ys = panel.y as usize + inset..panel.bottom() as usize - inset;
    let area = xs.len() * ys.len();
    let histogram = light.histogram(xs.clone(), ys.clone());
    let background = value_at_rank(&histogram, area.div_ceil(2)).unwrap_or(255);
    let similar = &histogram[usize::from(background.saturating_sub(BACKGROUND_TOLERANCE))
        ..=usize::from(background.saturating_add(BACKGROUND_TOLERANCE))];
    if background > 207 || similar.iter().sum::<usize>() * 3 < area * 2 {
        return Ok(None);
    }
    let threshold = toward_white(background, 2);
    let ink = |x, y| light.at(x, y) > threshold;
    let luma_ground =
        value_at_rank(&luma.histogram(xs.clone(), ys.clone()), area.div_ceil(2)).unwrap_or(0);
    let enclosed = enclosure(surfaces, id, panel);
    let (left, top, width) = (panel.x as usize, panel.y as usize, panel.width as usize);
    let seen = page_ink(
        width,
        panel.height as usize,
        |x, y| luma.at(left + x, top + y),
        &enclosed,
        luma_ground,
        true,
    );
    let panel_ink = PanelInk::new(page_rect(band, panel), |x, y| {
        enclosed(x, y) && (ink(left + x, top + y) || seen[y * width + x])
    });
    let mut labels = Vec::new();
    for block in runs(xs, ys.len() / 2, |x| ys.clone().any(|y| ink(x, y))) {
        // 行はインクのある行の連なりなので、上下は切り詰めずに左右の端だけを探す
        for row in runs(ys.clone(), 0, |y| block.clone().any(|x| ink(x, y))) {
            let Some(columns) = extent(block.clone(), |x| row.clone().any(|y| ink(x, y))) else {
                continue;
            };
            if !is_label_sized(columns.len(), row.len()) {
                continue;
            }
            // 左右の空きには面の地が見えているはず。そうでなければ、絵の中の明るい部分が離れた
            // 1 字に見えているだけ
            let surround = row
                .clone()
                .flat_map(|y| {
                    [
                        columns.start - 2,
                        columns.start - 1,
                        columns.end,
                        columns.end + 1,
                    ]
                    .map(|x| light.at(x, y))
                })
                .filter(|v| v.abs_diff(background) <= BACKGROUND_TOLERANCE)
                .count();
            if surround < row.len() * 2 {
                continue;
            }
            let rect = page_rect(
                band,
                Rect::new(
                    columns.start as u32,
                    row.start as u32,
                    columns.len() as u32,
                    row.len() as u32,
                ),
            );
            let input = label_input(light, columns, row, background)?;
            labels.push((Candidate::label(rect, input), Mark::default()));
        }
    }
    Ok(Some((labels, panel_ink)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{plane, seen};

    /// 色面の内側 (90 × 24) の先頭から `low` 画素が 26、残りが 40。40 の側に 145 の縦線の列がある。
    fn split_surface(low: usize) -> Plane {
        plane(108, 48, |x, y| {
            if !(9..99).contains(&x) || !(12..36).contains(&y) {
                200
            } else if (60..87).contains(&x) && (x - 60) % 6 < 3 && (26..34).contains(&y) {
                145
            } else if (y - 12) * 90 + (x - 9) < low {
                26
            } else {
                40
            }
        })
    }

    #[test]
    fn the_background_of_a_colored_panel_is_its_lower_median() {
        // 面は、矩形 (4, 4, 100, 40) を埋める 1 つの成分
        let panel = Rect::new(4, 4, 100, 40);
        let mask = plane(108, 48, |x, y| {
            let inside = (4..104).contains(&x) && (4..44).contains(&y);
            if inside { 255 } else { 0 }
        });
        let surfaces = connected_components(&mask.to_image().unwrap(), Connectivity::Four).unwrap();
        let read = |low| {
            let plane = split_surface(low);
            let (labels, _) = panel_labels(
                &plane,
                &plane,
                &surfaces,
                1,
                panel,
                Rect::new(7, 3, 108, 48),
            )
            .unwrap()
            .unwrap();
            labels
                .iter()
                .map(|(label, _)| seen(label))
                .collect::<Vec<_>>()
        };
        // 内側は 2160 画素。小さい方から 1080 番目が 26 なら、145 の線は面から白までの半分より明るい
        assert_eq!(
            read(1080),
            [((67, 29, 27, 8), (99, 36, 0xc03a_6012_c298_7f7d))]
        );
        // 1080 番目が 40 なら、線は半分に届かない
        assert!(read(1079).is_empty());
    }
}
