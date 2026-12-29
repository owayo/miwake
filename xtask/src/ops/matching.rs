//! テンプレートマッチング。画像ではない値を返すので、Pipeline には載らない。
//!
//! 設定は Rust では 1 つの `MatchOptions` にまとめ、キーワード引数では平らに並べる。

use super::{IMAGE_RESULT, METRIC, param, single};
use crate::spec::{
    Arg, Build, Call, Category, Facade, Lit, OpSpec, Param, Presence, Receiver, Returns, RustTy,
    TriState, Ty, Unit, at_least, doc,
};

const TEMPLATE: Arg = single(
    "template",
    RustTy::Ref("miwake_core::Image"),
    false,
    &[param(
        "template",
        Ty::Image,
        Presence::Required,
        doc(
            "Template to look for. It must not be larger than the image (or `roi`).",
            "探すテンプレート。画像 (roi があればその範囲) より大きくてはいけない。",
        ),
    )],
);

const METRIC_P: Param = Param {
    get: Some("options.metric"),
    ..param(
        "metric",
        Ty::Enum(&METRIC),
        Presence::Default(Lit::Str("auto")),
        doc("Metric.", "指標。"),
    )
};

const THRESHOLD_STATES: TriState = TriState {
    rust: "miwake_match::Threshold",
    omitted: doc(
        "the default of the metric: 0.8 for zncc, ncc and sad_normed, 0.95 for pixel and pixel_rms, 1 for exact; auto uses the selected metric; the other \
         metrics need a value",
        "指標の既定。zncc、ncc、sad_normed は 0.8、pixel と pixel_rms は 0.95、exact は 1、auto は選んだ指標の値、ほかの指標は指定が要る",
    ),
    omitted_rust: "miwake_match::Threshold::Default",
    null: doc(
        "no threshold: the best position is a match whatever its score",
        "しきい値なし。スコアによらず最良の位置を返す",
    ),
    null_rust: "miwake_match::Threshold::Off",
    value_rust: "miwake_match::Threshold::Value({})",
};

const THRESHOLD_P: Param = Param {
    get: Some("options.threshold"),
    ..param(
        "threshold",
        Ty::F64,
        Presence::TriState(&THRESHOLD_STATES),
        doc(
            "Score a match must reach (at least for higher-is-better metrics, at most for \
             lower-is-better ones).",
            "一致とみなすスコアの境 (大きいほど良い指標では以上、小さいほど良い指標では以下)。",
        ),
    )
};

const THRESHOLD_ALL_P: Param = Param {
    presence: Presence::TriState(&TriState {
        null: doc(
            "every position is a candidate regardless of score. Only overlap suppression and \
             `limit` restrict the results",
            "スコアによらずすべての位置を候補にし、重なりの除去と `limit` だけで絞る",
        ),
        ..THRESHOLD_STATES
    }),
    ..THRESHOLD_P
};

const TOLERANCE_P: Param = Param {
    unit: Some(Unit::Normalized),
    range: at_least(0.0),
    get: Some("options.tolerance"),
    ..param(
        "tolerance",
        Ty::F64,
        Presence::Default(Lit::Float(0.0)),
        doc(
            "Allowed difference per sample for `exact`, as a fraction of the maximum (255 for u8, \
             65535 for u16, 1 for f32): a sample matches when difference / maximum ≤ tolerance \
             (tolerance × maximum is not rounded).",
            "exact で許す、要素ごとの差 (最大値に対する比。最大値は u8 が 255、u16 が 65535、f32 が \
             1)。差 / 最大値 ≤ tolerance なら一致 (tolerance × 最大値 を丸めない)。",
        ),
    )
};

const ROI_P: Param = Param {
    get: Some("options.roi"),
    ..param(
        "roi",
        Ty::Rect,
        Presence::Optional {
            absent: doc("the whole image", "画像全体"),
        },
        doc(
            "Area to search. Results are in the coordinates of the whole image.",
            "探す範囲。結果の座標は画像全体が基準。",
        ),
    )
};

const MASK_P: Param = Param {
    get: Some("options.mask.clone()"),
    ..param(
        "mask",
        Ty::Mask,
        Presence::Default(Lit::Str("alpha")),
        doc(
            "With \"alpha\", use positive template alpha (all pixels if absent). With \"off\", use all \
             pixels. A mask image must match the template size. Use a pixel if any color or gray \
             channel is positive. Ignore the mask's alpha. NaN and negative f32 values do not count.",
            "\"alpha\" ではテンプレートのアルファが正の画素 (アルファがなければ全画素)、\"off\" では\
             全画素を使う。マスク画像はテンプレートと同じ大きさにし、グレーかいずれかの色チャネルが\
             正の画素を使う。マスク画像のアルファは無視する。f32 の負の値と NaN は条件を満たさない。",
        ),
    )
};

const DEADLINE_P: Param = Param {
    unit: Some(Unit::Second),
    range: at_least(0.0),
    get: Some("options.deadline"),
    ..param(
        "deadline",
        Ty::Seconds,
        Presence::Optional {
            absent: doc("no time limit", "制限なし"),
        },
        doc(
            "Time limit, counted from the call. When it passes, the search stops at whatever stage \
             it is in with a TimeLimit error and returns no partial result. A cancel request comes \
             first.",
            "制限時間。呼び出した時点から数える。超えたらどの段階でも止めて TimeLimit のエラーにし、\
             途中までの結果は返さない。中止の合図が立っていればそちらが先。",
        ),
    )
};

const MAX_OVERLAP_P: Param = Param {
    unit: Some(Unit::Iou),
    range: at_least(0.0),
    get: Some("options.max_overlap"),
    ..param(
        "max_overlap",
        Ty::F64,
        Presence::Default(Lit::Float(0.3)),
        doc(
            "Largest overlap kept by non-maximum suppression; 1 or more keeps every match.",
            "NMS で残す重なりの上限。1 以上なら NMS をかけない。",
        ),
    )
};

const LIMIT_P: Param = Param {
    get: Some("options.limit"),
    ..param(
        "limit",
        Ty::Usize,
        Presence::Optional {
            absent: doc("no limit", "無制限"),
        },
        doc(
            "Most matches to return, best first.",
            "返す件数の上限 (良い順)。",
        ),
    )
};

/// 探索の設定の引数。
const fn options(build: &'static str, params: &'static [Param]) -> Arg {
    Arg {
        name: "options",
        ty: RustTy::Ref("miwake_match::MatchOptions"),
        optional: true,
        default: Some("&miwake_match::MatchOptions::default()"),
        build: Build::Expr(build),
        params,
    }
}

pub(crate) const FIND: OpSpec = OpSpec {
    name: "find",
    category: Category::Matching,
    doc: doc(
        "Find the best match of a template. Returns nothing when no position reaches the \
         threshold; with no threshold (null), the best position is always returned.",
        "テンプレートの最良の 1 件を探す。しきい値を満たす位置が無ければ無し。しきい値なし \
         (null) なら最良の位置を必ず返す。",
    ),
    receiver: Receiver::Image,
    args: &[
        TEMPLATE,
        options(
            "miwake_match::MatchOptions { metric, threshold, tolerance, roi, mask, deadline, \
             ..miwake_match::MatchOptions::default() }",
            &[
                METRIC_P,
                THRESHOLD_P,
                TOLERANCE_P,
                ROI_P,
                MASK_P,
                DEADLINE_P,
            ],
        ),
    ],
    returns: Returns {
        rust: "Option<miwake_match::Match>",
        fallible: true,
        doc: doc("The best match, if any.", "最良の 1 件 (無ければ無し)。"),
    },
    call: Call::Function("miwake_match::find"),
    facade: Facade::Ext,
    pipeline: false,
    feature: Some("match"),
    any_of: &[],
    example: None,
};

pub(crate) const FIND_ALL: OpSpec = OpSpec {
    name: "find_all",
    category: Category::Matching,
    doc: doc(
        "Find every match that reaches the threshold, remove overlaps with non-maximum \
         suppression, and return them best first.",
        "しきい値を満たす全件を NMS で重なりを除き、良い順に並べて返す。",
    ),
    receiver: Receiver::Image,
    args: &[
        TEMPLATE,
        options(
            "miwake_match::MatchOptions { metric, threshold, tolerance, roi, mask, max_overlap, \
             limit, deadline, ..miwake_match::MatchOptions::default() }",
            &[
                METRIC_P,
                THRESHOLD_ALL_P,
                TOLERANCE_P,
                ROI_P,
                MASK_P,
                MAX_OVERLAP_P,
                LIMIT_P,
                DEADLINE_P,
            ],
        ),
    ],
    returns: Returns {
        rust: "Vec<miwake_match::Match>",
        fallible: true,
        doc: doc("Matches, best first.", "良い順の一致。"),
    },
    call: Call::Function("miwake_match::find_all"),
    facade: Facade::Ext,
    pipeline: false,
    feature: Some("match"),
    any_of: &[],
    example: None,
};

pub(crate) const SCORE_MAP: OpSpec = OpSpec {
    name: "score_map",
    category: Category::Matching,
    doc: doc(
        "Score of every position as a (W - w + 1) × (H - h + 1) gray f32 image (of the `roi` when \
         given).",
        "全位置のスコアを (W - w + 1) × (H - h + 1) の Gray の f32 画像で返す (roi があればその\
         範囲の大きさ)。",
    ),
    receiver: Receiver::Image,
    args: &[
        TEMPLATE,
        options(
            "miwake_match::MatchOptions { metric, tolerance, roi, mask, deadline, \
             ..miwake_match::MatchOptions::default() }",
            &[METRIC_P, TOLERANCE_P, ROI_P, MASK_P, DEADLINE_P],
        ),
    ],
    returns: IMAGE_RESULT,
    call: Call::Function("miwake_match::score_map"),
    facade: Facade::Ext,
    pipeline: false,
    feature: Some("match"),
    any_of: &[],
    example: None,
};
