//! 操作を当てるチャネルの選び方。

use miwake_core::{Error, Layout, Result};

use crate::pixel;

/// 階調などの操作を当てるチャネル。
///
/// 既定は色のチャネル ([`Channels::Color`]) で、アルファは変えない。
/// 文字で選んだ場合 ([`Channels::Named`]) と番号で選んだ場合 ([`Channels::Mask`]) は、
/// [`Channels::mask_for`] で画像の並びに当てはめて、メモリ上のチャネル番号のビットに直す。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Channels {
    /// 色のチャネル (グレーなら 1 つ、カラーなら 3 つ)。アルファは含まない。
    #[default]
    Color,
    /// アルファを含むすべてのチャネル。
    All,
    /// アルファだけ。アルファの無い並びではエラーになる。
    Alpha,
    /// メモリ上のチャネル番号のビット (ビット 0 がメモリで最初のチャネル)。
    /// 並びに無い番号のビットと、空のマスクはエラーになる。
    Mask(u8),
    /// 名前 (`r`、`g`、`b`、`a`、`y`) で選んだチャネル。番号は並びに応じて決まる
    /// (RGB の `r` は 0 番、BGR の `r` は 2 番)。
    Named(NamedChannels),
}

/// 名前で選んだチャネルの集合 (赤、緑、青、アルファ、グレー)。
///
/// メモリ上の番号ではなく、意味で選ぶ。`|` で組み合わせる。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct NamedChannels(u8);

impl NamedChannels {
    /// 赤 (`r`)。
    pub const R: NamedChannels = NamedChannels(1);
    /// 緑 (`g`)。
    pub const G: NamedChannels = NamedChannels(1 << 1);
    /// 青 (`b`)。
    pub const B: NamedChannels = NamedChannels(1 << 2);
    /// アルファ (`a`)。
    pub const A: NamedChannels = NamedChannels(1 << 3);
    /// グレー (`y`)。グレーの並び (`Gray`/`GrayA`) にだけある。
    pub const Y: NamedChannels = NamedChannels(1 << 4);

    /// 何も選んでいない集合。
    pub const EMPTY: NamedChannels = NamedChannels(0);

    /// 名前と文字の対応 (文字列に書くときの順)。
    const LETTERS: [(NamedChannels, char); 5] = [
        (NamedChannels::R, 'r'),
        (NamedChannels::G, 'g'),
        (NamedChannels::B, 'b'),
        (NamedChannels::A, 'a'),
        (NamedChannels::Y, 'y'),
    ];

    /// `r`、`g`、`b`、`a`、`y` を並べた文字列から作る (小文字だけ。順は問わず、同じ文字が何度
    /// あってもよい)。ほかの文字があれば `None`。空の文字列は [`NamedChannels::EMPTY`]。
    fn from_letters(s: &str) -> Option<NamedChannels> {
        let mut names = NamedChannels::EMPTY;
        for c in s.chars() {
            names |= NamedChannels::LETTERS.iter().find(|&&(_, l)| l == c)?.0;
        }
        Some(names)
    }

    /// 選んだチャネルの文字を `r`、`g`、`b`、`a`、`y` の順に並べた文字列。空の集合でなければ、
    /// [`Channels::parse_exact`] が同じ集合として読める。
    pub fn letters(self) -> String {
        NamedChannels::LETTERS
            .iter()
            .filter(|&&(name, _)| self.contains(name))
            .map(|&(_, letter)| letter)
            .collect()
    }

    /// `other` をすべて含むかどうか。
    pub const fn contains(self, other: NamedChannels) -> bool {
        self.0 & other.0 == other.0
    }

    /// 空かどうか。
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

impl std::ops::BitOr for NamedChannels {
    type Output = NamedChannels;

    fn bitor(self, rhs: NamedChannels) -> NamedChannels {
        NamedChannels(self.0 | rhs.0)
    }
}

impl std::ops::BitOrAssign for NamedChannels {
    fn bitor_assign(&mut self, rhs: NamedChannels) {
        self.0 |= rhs.0;
    }
}

impl Channels {
    /// 名前から作る。Pipeline の JSON、コマンドライン、Python の拡張が受ける形で、小文字だけを
    /// 受ける (前後の空白や別のつづりは受けない)。
    ///
    /// `"color"`、`"all"`、`"alpha"`、`"gray"`、または `r`、`g`、`b`、`a`、`y` の組み合わせ (`"r"`、
    /// `"rg"`、`"rgba"` など。`y` はグレー。順は問わず、同じ文字が何度あってもよい)。初めの 4 語を
    /// 先に解釈するので、`"gray"` は文字の組み合わせではなくグレーのチャネル。文字は並びが分かる
    /// まで番号に直さないので、BGR の画像でも `"r"` は赤を指す。当てはまらない文字列と空の文字列は
    /// `None`。
    pub fn parse_exact(s: &str) -> Option<Channels> {
        match s {
            "color" => Some(Channels::Color),
            "all" => Some(Channels::All),
            "alpha" => Some(Channels::Alpha),
            "gray" => Some(Channels::Named(NamedChannels::Y)),
            "" => None,
            _ => NamedChannels::from_letters(s).map(Channels::Named),
        }
    }

    /// 文字列から作る。[`Channels::parse_exact`] の形に加えて、大文字、前後の空白、別のつづり
    /// (`"colour"`、`"grey"`) を受ける。
    pub fn parse(s: &str) -> Result<Channels> {
        let lower = s.trim().to_ascii_lowercase();
        match lower.as_str() {
            "" => Err(Error::invalid("channel specification is empty")),
            "colour" => Ok(Channels::Color),
            "grey" => Ok(Channels::Named(NamedChannels::Y)),
            name => Channels::parse_exact(name).ok_or_else(|| {
                Error::invalid(format!(
                    "unknown channel specification {s:?} (expected color, all, alpha, gray or \
                     letters from r, g, b, a, y)"
                ))
            }),
        }
    }

    /// 並び `layout` で対象になるチャネルの、メモリ上の番号のビット (ビット 0 が最初のチャネル)。
    ///
    /// 並びに無いチャネル (グレーの `r`、アルファの無い並びの `a` や [`Channels::Alpha`]、
    /// チャネル数を超える番号) と、何も選ばない指定はエラーになる。
    pub fn mask_for(&self, layout: Layout) -> Result<u8> {
        let all = pixel::all_bits(layout);
        match *self {
            Channels::Color => Ok(all & !pixel::alpha_bit(layout)),
            Channels::All => Ok(all),
            Channels::Alpha => layout.alpha_index().map(|i| 1 << i).ok_or_else(|| {
                Error::invalid(format!("a {} image has no alpha channel", layout.name()))
            }),
            Channels::Mask(mask) => {
                if mask == 0 {
                    return Err(Error::invalid("channel mask selects no channels"));
                }
                if mask & !all != 0 {
                    return Err(Error::invalid(format!(
                        "channel mask {mask:#06b} selects channels beyond the {} channels of a {} image",
                        layout.channels(),
                        layout.name()
                    )));
                }
                Ok(mask)
            }
            Channels::Named(names) => named_mask(names, layout),
        }
    }
}

/// 名前の集合を、並び `layout` のメモリ上の番号のビットに直す。
fn named_mask(names: NamedChannels, layout: Layout) -> Result<u8> {
    if names.is_empty() {
        return Err(Error::invalid("channel specification selects no channels"));
    }
    let missing =
        |name: &str| Error::invalid(format!("a {} image has no {name} channel", layout.name()));
    let mut mask = 0u8;
    let rgb = layout.rgb_indices();
    for (bit, k, name) in [
        (NamedChannels::R, 0, "red"),
        (NamedChannels::G, 1, "green"),
        (NamedChannels::B, 2, "blue"),
    ] {
        if names.contains(bit) {
            let index = rgb.map(|idx| idx[k]).ok_or_else(|| missing(name))?;
            mask |= 1 << index;
        }
    }
    if names.contains(NamedChannels::A) {
        let index = layout.alpha_index().ok_or_else(|| missing("alpha"))?;
        mask |= 1 << index;
    }
    if names.contains(NamedChannels::Y) {
        if !layout.is_gray() {
            return Err(missing("gray"));
        }
        mask |= 1;
    }
    Ok(mask)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_words_and_letters() {
        assert_eq!(Channels::parse("color").unwrap(), Channels::Color);
        assert_eq!(Channels::parse(" ALL ").unwrap(), Channels::All);
        assert_eq!(Channels::parse("alpha").unwrap(), Channels::Alpha);
        assert_eq!(
            Channels::parse("gray").unwrap(),
            Channels::Named(NamedChannels::Y)
        );
        assert_eq!(
            Channels::parse("rG").unwrap(),
            Channels::Named(NamedChannels::R | NamedChannels::G)
        );
        assert!(Channels::parse("").is_err());
        assert!(Channels::parse("rx").is_err());
        assert!(Channels::parse("0").is_err());
        // 別のつづりと、エラーの文 (渡した文字列をそのまま示す)
        assert_eq!(Channels::parse("Colour").unwrap(), Channels::Color);
        assert_eq!(
            Channels::parse("grey").unwrap(),
            Channels::Named(NamedChannels::Y)
        );
        assert_eq!(
            Channels::parse("  ").unwrap_err().to_string(),
            "channel specification is empty"
        );
        assert_eq!(
            Channels::parse(" Rx ").unwrap_err().to_string(),
            "unknown channel specification \" Rx \" (expected color, all, alpha, gray or letters \
             from r, g, b, a, y)"
        );
    }

    #[test]
    fn names_are_read_strictly() {
        assert_eq!(Channels::parse_exact("color"), Some(Channels::Color));
        assert_eq!(Channels::parse_exact("all"), Some(Channels::All));
        assert_eq!(Channels::parse_exact("alpha"), Some(Channels::Alpha));
        // 予約語が先: g、r、a、y の組み合わせではない
        assert_eq!(
            Channels::parse_exact("gray"),
            Some(Channels::Named(NamedChannels::Y))
        );
        assert_eq!(
            Channels::parse_exact("yarg"),
            Some(Channels::Named(
                NamedChannels::R | NamedChannels::G | NamedChannels::A | NamedChannels::Y
            ))
        );
        for bad in [
            "", "Color", "colour", "grey", " r", "r ", "R", "rx", "0", "r,g",
        ] {
            assert_eq!(Channels::parse_exact(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn letters_are_written_in_a_fixed_order_and_read_back() {
        // 5 つの名前のすべての組み合わせ
        for bits in 0u8..1 << 5 {
            let names = NamedChannels(bits);
            assert_eq!(
                NamedChannels::from_letters(&names.letters()),
                Some(names),
                "{bits:#07b}"
            );
        }
        assert_eq!(
            (NamedChannels::B | NamedChannels::R | NamedChannels::A).letters(),
            "rba"
        );
        assert_eq!((NamedChannels::Y | NamedChannels::G).letters(), "gy");
        assert_eq!(NamedChannels::EMPTY.letters(), "");
        assert_eq!(
            NamedChannels::from_letters("ggr"),
            Some(NamedChannels::R | NamedChannels::G)
        );
        assert_eq!(NamedChannels::from_letters(""), Some(NamedChannels::EMPTY));
        assert_eq!(NamedChannels::from_letters("rgbx"), None);
        assert_eq!(NamedChannels::from_letters("R"), None);
    }

    #[test]
    fn mask_follows_layout() {
        let r = Channels::parse("r").unwrap();
        assert_eq!(r.mask_for(Layout::Rgb).unwrap(), 0b001);
        assert_eq!(r.mask_for(Layout::Bgra).unwrap(), 0b100);
        assert!(r.mask_for(Layout::Gray).is_err());
        let rb = Channels::parse("rb").unwrap();
        assert_eq!(rb.mask_for(Layout::Bgr).unwrap(), 0b101);
        let ga = Channels::parse("ga").unwrap();
        assert_eq!(ga.mask_for(Layout::Bgra).unwrap(), 0b1010);
        assert!(ga.mask_for(Layout::Rgb).is_err());
        let y = Channels::parse("y").unwrap();
        assert_eq!(y.mask_for(Layout::GrayA).unwrap(), 0b01);
        assert!(y.mask_for(Layout::Rgb).is_err());
        let ya = Channels::parse("ya").unwrap();
        assert_eq!(ya.mask_for(Layout::GrayA).unwrap(), 0b11);
    }

    #[test]
    fn words_and_masks() {
        assert_eq!(Channels::Color.mask_for(Layout::Rgba).unwrap(), 0b0111);
        assert_eq!(Channels::Color.mask_for(Layout::GrayA).unwrap(), 0b01);
        assert_eq!(Channels::All.mask_for(Layout::Bgra).unwrap(), 0b1111);
        assert_eq!(Channels::Alpha.mask_for(Layout::GrayA).unwrap(), 0b10);
        assert!(Channels::Alpha.mask_for(Layout::Rgb).is_err());
        assert_eq!(Channels::Mask(0b101).mask_for(Layout::Rgb).unwrap(), 0b101);
        assert!(Channels::Mask(0b1000).mask_for(Layout::Rgb).is_err());
        assert!(Channels::Mask(0).mask_for(Layout::Rgb).is_err());
        assert!(
            Channels::Named(NamedChannels::EMPTY)
                .mask_for(Layout::Rgb)
                .is_err()
        );
        assert_eq!(Channels::default(), Channels::Color);
    }
}
