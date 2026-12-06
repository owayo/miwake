//! 試験の補助。

use std::sync::{Arc, Mutex};

use miwake_core::{ColorSpace, Image, ImageBuf, Layout, PixelFormat, Rect, SampleType};

static THREADS: Mutex<()> = Mutex::new(());

/// スレッドの数を `n` にして `f` を呼び、既定に戻す。
///
/// スレッドの数はプロセスで 1 つなので、これを使う試験どうしは直列にする。
pub(crate) fn with_threads<R>(n: usize, f: impl FnOnce() -> R) -> R {
    let _guard = THREADS.lock().unwrap_or_else(|e| e.into_inner());
    miwake_core::parallel::set_threads(n).unwrap();
    let r = f();
    miwake_core::parallel::set_threads(0).unwrap();
    r
}

/// 1 スレッドと 8 スレッドで `f` の結果が画素単位で同じことを確かめる。
pub(crate) fn assert_thread_invariant(f: impl Fn() -> Image) {
    let one = with_threads(1, &f);
    let eight = with_threads(8, &f);
    assert!(
        one.same_pixels(&eight),
        "results differ between 1 and 8 threads"
    );
}

/// 画素ごとの関数から `u16` の画像を作る。
pub(crate) fn from_fn_u16(
    width: u32,
    height: u32,
    layout: Layout,
    f: impl Fn(u32, u32, usize) -> u16,
) -> Image {
    let mut buf = ImageBuf::new(width, height, PixelFormat::new(SampleType::U16, layout)).unwrap();
    let c = layout.channels();
    for y in 0..height {
        let row = buf.row_u16_mut(y);
        for x in 0..width {
            for ch in 0..c {
                row[x as usize * c + ch] = f(x, y, ch);
            }
        }
    }
    buf.into_image()
}

/// 画素ごとの関数から `f32` の画像を作る。
pub(crate) fn from_fn_f32(
    width: u32,
    height: u32,
    layout: Layout,
    f: impl Fn(u32, u32, usize) -> f32,
) -> Image {
    let mut buf = ImageBuf::new(width, height, PixelFormat::new(SampleType::F32, layout)).unwrap();
    let c = layout.channels();
    for y in 0..height {
        let row = buf.row_f32_mut(y);
        for x in 0..width {
            for ch in 0..c {
                row[x as usize * c + ch] = f(x, y, ch);
            }
        }
    }
    buf.into_image()
}

/// 同じ画素を持つ、切り出したビュー (ストライドが行より大きい画像) を作る。
///
/// 周りには、読んではいけない値 (0xA5 の繰り返し) を置く。
pub(crate) fn strided(img: &Image) -> Image {
    let (w, h) = (img.width(), img.height());
    let mut buf = ImageBuf::new(w + 5, h + 4, img.format()).unwrap();
    buf.data_mut().fill(0xA5);
    let bpp = img.bytes_per_pixel();
    for y in 0..h {
        buf.row_mut(y + 1)[2 * bpp..(2 + w as usize) * bpp].copy_from_slice(img.row(y));
    }
    let view = buf
        .into_image()
        .crop(Rect::new(2, 1, w, h))
        .unwrap()
        .inherit_metadata(img);
    assert!(!view.is_packed() || h == 1);
    assert!(view.same_pixels(img));
    view
}

/// `u8` の画像の全画素 (行を詰めた並び)。
pub(crate) fn bytes(img: &Image) -> Vec<u8> {
    img.to_packed_vec()
}

/// `u16` の画像の全画素 (行を詰めた並び)。
pub(crate) fn values_u16(img: &Image) -> Vec<u16> {
    (0..img.height())
        .flat_map(|y| img.row_u16(y).to_vec())
        .collect()
}

/// `f32` の画像の全画素 (行を詰めた並び)。
pub(crate) fn values_f32(img: &Image) -> Vec<f32> {
    (0..img.height())
        .flat_map(|y| img.row_f32(y).to_vec())
        .collect()
}

/// 全画素 (行を詰めた並び) `values` が、どれも `px` と等しいかどうか。
pub(crate) fn every_pixel_is<T: PartialEq>(values: &[T], px: &[T]) -> bool {
    !px.is_empty()
        && values.len().is_multiple_of(px.len())
        && values.chunks_exact(px.len()).all(|p| p == px)
}

/// 試験用の、値がよく散らばった `u8` の画像。
pub(crate) fn noise_u8(width: u32, height: u32, layout: Layout, seed: u32) -> Image {
    Image::from_fn_u8(width, height, layout, |x, y, c| {
        hash(x, y, c as u32, seed) as u8
    })
    .unwrap()
}

/// 試験用の、値がよく散らばった `u16` の画像。
pub(crate) fn noise_u16(width: u32, height: u32, layout: Layout, seed: u32) -> Image {
    from_fn_u16(width, height, layout, |x, y, c| {
        hash(x, y, c as u32, seed) as u16
    })
}

/// サンプルの型と並びのすべての組 (18 通り)。
pub(crate) fn all_formats() -> Vec<PixelFormat> {
    [SampleType::U8, SampleType::U16, SampleType::F32]
        .into_iter()
        .flat_map(|sample| Layout::ALL.map(|layout| PixelFormat::new(sample, layout)))
        .collect()
}

/// 試験用の、値がよく散らばった画像 (サンプルの型と並びは `format` のもの)。
///
/// `f32` は -0.5〜1.5 の有限の値 (1000 分の 1 刻み) で、0〜1 の外と負の値を含む。
pub(crate) fn noise(width: u32, height: u32, format: PixelFormat, seed: u32) -> Image {
    match format.sample {
        SampleType::U8 => noise_u8(width, height, format.layout, seed),
        SampleType::U16 => noise_u16(width, height, format.layout, seed),
        SampleType::F32 => from_fn_f32(width, height, format.layout, |x, y, c| {
            (hash(x, y, c as u32, seed) % 2001) as f32 / 1000.0 - 0.5
        }),
    }
}

/// 試験用の、端の値を混ぜた画像 (サンプルの型と並びは `format` のもの)。
///
/// サンプルの 3 つに 1 つを端の値にし、残りは [`noise`] と同じ値にする。端の値は、整数は 0、1、
/// 最大値とその 1 つ手前、`f32` は ±0、±1、ごく小さい値、絶対値の大きい値、±∞、NaN。アルファの
/// チャネルにも置くので、透明・不透明の画素と、`f32` の負や NaN のアルファが現れる。
pub(crate) fn noise_with_edges(width: u32, height: u32, format: PixelFormat, seed: u32) -> Image {
    const U8_EDGES: [u8; 4] = [0, 1, 254, 255];
    const U16_EDGES: [u16; 4] = [0, 1, 65534, 65535];
    const F32_EDGES: [f32; 10] = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        1e-30,
        3e38,
        -3e38,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    let edge = |x: u32, y: u32, c: usize, len: usize| {
        let h = hash(x, y, c as u32, seed.wrapping_add(0x51ED));
        h.is_multiple_of(3).then_some((h / 3) as usize % len)
    };
    let layout = format.layout;
    match format.sample {
        SampleType::U8 => Image::from_fn_u8(width, height, layout, |x, y, c| {
            edge(x, y, c, U8_EDGES.len()).map_or(hash(x, y, c as u32, seed) as u8, |i| U8_EDGES[i])
        })
        .unwrap(),
        SampleType::U16 => from_fn_u16(width, height, layout, |x, y, c| {
            edge(x, y, c, U16_EDGES.len())
                .map_or(hash(x, y, c as u32, seed) as u16, |i| U16_EDGES[i])
        }),
        SampleType::F32 => from_fn_f32(width, height, layout, |x, y, c| {
            edge(x, y, c, F32_EDGES.len()).map_or(
                (hash(x, y, c as u32, seed) % 2001) as f32 / 1000.0 - 0.5,
                |i| F32_EDGES[i],
            )
        }),
    }
}

/// 形式の組 (18 通り) と乗算済みの印の有無ごとの、端の値を混ぜた画像 ([`noise_with_edges`])。
///
/// どれにも ICC プロファイルを付け、色空間の印は組ごとに変える (引き継ぐかどうかも結果に出す)。
pub(crate) fn every_kind_of_image(width: u32, height: u32, seed: u32) -> Vec<Image> {
    let icc: Arc<[u8]> = Arc::from(&[7u8, 8, 9][..]);
    let spaces = [ColorSpace::Srgb, ColorSpace::Linear, ColorSpace::Unknown];
    let mut out = Vec::new();
    for (i, format) in all_formats().into_iter().enumerate() {
        for premultiplied in [false, true] {
            let img = noise_with_edges(width, height, format, seed.wrapping_add(i as u32))
                .with_premultiplied(premultiplied)
                .with_color_space(spaces[i % spaces.len()])
                .with_icc_profile(Some(Arc::clone(&icc)));
            out.push(img);
        }
    }
    out
}

/// 画素 `(x, y)` のバイト列。
pub(crate) fn pixel_at(img: &Image, x: u32, y: u32) -> &[u8] {
    let bpp = img.bytes_per_pixel();
    &img.row(y)[x as usize * bpp..][..bpp]
}

/// 出力 `out` の各画素が、入力 `img` の画素 `from(x, y)` と同じバイト列であることを確かめる。
/// 大きさは `size`、形式は入力と同じであること。
pub(crate) fn assert_pixels_from(
    out: &Image,
    img: &Image,
    size: (u32, u32),
    from: impl Fn(u32, u32) -> (u32, u32),
    what: &str,
) {
    assert_eq!((out.width(), out.height()), size, "{what}");
    assert_eq!(out.format(), img.format(), "{what}");
    for y in 0..out.height() {
        for x in 0..out.width() {
            let (sx, sy) = from(x, y);
            assert_eq!(
                pixel_at(out, x, y),
                pixel_at(img, sx, sy),
                "{what}: ({x}, {y}) should be the input pixel ({sx}, {sy})"
            );
        }
    }
}

/// いくつもの結果をまとめて 1 つの値にする (FNV-1a の 64 ビット)。
///
/// いまの出力を丸ごと固定する試験に使う。値はビットの並びで混ぜる (`0.0` と `-0.0` も区別する) が、
/// 実行環境のバイト順にはよらない。NaN はどれも同じ値として混ぜる (演算が作る NaN の符号と
/// ペイロードは、Rust では決まっておらず、実行環境で変わりうる)。
pub(crate) struct Digest(u64);

impl Digest {
    /// NaN の代わりに混ぜる値 (`f32` と `f64` の静かな NaN の一つ)。
    const NAN_F32: u32 = 0x7FC0_0000;
    const NAN_F64: u64 = 0x7FF8_0000_0000_0000;

    /// 何も混ぜていない状態 (FNV-1a の初期値)。
    pub(crate) fn new() -> Digest {
        Digest(0xCBF2_9CE4_8422_2325)
    }

    /// バイト列をそのまま混ぜる (長さは混ぜない)。
    fn bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ b as u64).wrapping_mul(0x0000_0100_0000_01B3);
        }
    }

    /// 文字列を混ぜる (エラーの文など)。
    pub(crate) fn text(&mut self, text: &str) {
        self.count(text.len() as u64);
        self.bytes(text.as_bytes());
    }

    /// 整数を混ぜる (度数など)。
    pub(crate) fn count(&mut self, v: u64) {
        self.bytes(&v.to_le_bytes());
    }

    /// 浮動小数点数を、ビットの並びで混ぜる。
    pub(crate) fn float(&mut self, v: f64) {
        let bits = if v.is_nan() {
            Digest::NAN_F64
        } else {
            v.to_bits()
        };
        self.count(bits);
    }

    /// 画像の大きさ、形式 (乗算済みの印と色空間の印を含む)、ICC プロファイル、全サンプルの値を混ぜる。
    pub(crate) fn image(&mut self, img: &Image) {
        self.count(img.width() as u64);
        self.count(img.height() as u64);
        self.text(img.sample_type().name());
        self.text(img.layout().name());
        self.count(img.format().premultiplied as u64);
        self.text(&format!("{:?}", img.format().color_space));
        match img.icc_profile() {
            Some(icc) => {
                self.text("icc");
                self.count(icc.len() as u64);
                self.bytes(icc);
            }
            None => self.text("no icc"),
        }
        for y in 0..img.height() {
            match img.sample_type() {
                SampleType::U8 => self.bytes(img.row(y)),
                SampleType::U16 => {
                    for v in img.row_u16(y) {
                        self.bytes(&v.to_le_bytes());
                    }
                }
                SampleType::F32 => {
                    for v in img.row_f32(y) {
                        let bits = if v.is_nan() {
                            Digest::NAN_F32
                        } else {
                            v.to_bits()
                        };
                        self.bytes(&bits.to_le_bytes());
                    }
                }
            }
        }
    }

    /// 操作の結果を混ぜる。成功なら画像、失敗ならエラーの種別と文。
    pub(crate) fn result(&mut self, result: &miwake_core::Result<Image>) {
        match result {
            Ok(img) => {
                self.text("ok");
                self.image(img);
            }
            Err(e) => {
                self.text("error");
                self.text(&format!("{:?}: {e}", e.kind()));
            }
        }
    }

    /// 同じ画素を持つ 2 つの入力 (詰めた画像と、切り出したビュー) の結果が、形式・ICC・画素・
    /// エラーまで同じことを確かめて、混ぜる。
    pub(crate) fn same_results(
        &mut self,
        packed: &miwake_core::Result<Image>,
        view: &miwake_core::Result<Image>,
    ) {
        let digest_of = |result| {
            let mut d = Digest::new();
            d.result(result);
            d.finish()
        };
        assert_eq!(
            digest_of(packed),
            digest_of(view),
            "a view gives a different result: {packed:?} vs {view:?}"
        );
        self.result(packed);
    }

    /// ここまでに混ぜた値。
    pub(crate) fn finish(&self) -> u64 {
        self.0
    }
}

/// 入力の画像ごとに `op` の結果を並べ、同じ画素の切り出したビューでも同じ結果 (形式・ICC・画素・
/// エラー) になることを確かめて、すべてを 1 つのダイジェストにまとめる。
pub(crate) fn digest_results(
    inputs: &[Image],
    op: impl Fn(&Image) -> Vec<miwake_core::Result<Image>>,
) -> u64 {
    let mut d = Digest::new();
    for img in inputs {
        let packed = op(img);
        let view = op(&strided(img));
        assert_eq!(packed.len(), view.len());
        for (a, b) in packed.iter().zip(&view) {
            d.same_results(a, b);
        }
    }
    d.finish()
}

/// 名前つきのダイジェスト `got` が、固定した値 `want` と同じことを確かめる。違えば、全部の値を
/// そのまま貼れる形で示す。
pub(crate) fn assert_digests(got: &[(&str, u64)], want: &[(&str, u64)]) {
    if got != want {
        let lines: Vec<String> = got
            .iter()
            .map(|(name, d)| format!("    ({name:?}, {d:#018X}),"))
            .collect();
        panic!(
            "digests differ from the pinned values; got:\n{}",
            lines.join("\n")
        );
    }
}

/// 座標から作る擬似乱数。
pub(crate) fn hash(x: u32, y: u32, c: u32, seed: u32) -> u32 {
    let mut v = x
        .wrapping_mul(0x9E37_79B1)
        .wrapping_add(y.wrapping_mul(0x85EB_CA77))
        .wrapping_add(c.wrapping_mul(0xC2B2_AE3D))
        .wrapping_add(seed.wrapping_mul(0x27D4_EB2F));
    v ^= v >> 15;
    v = v.wrapping_mul(0x2C1B_3C6D);
    v ^= v >> 12;
    v = v.wrapping_mul(0x297A_2D39);
    v ^ (v >> 15)
}
