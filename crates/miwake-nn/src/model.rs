//! モデルの読み込みと実行。

use std::fmt;
use std::io::Read;

use miwake_core::{Error, Execution, Result, parallel};

use crate::exec::{self, NodeTiming};
use crate::format::{self, MAX_FILE_LEN};
use crate::golden::{self, GoldenReport};
use crate::graph::Graph;
use crate::kernels::Kernel;
use crate::meta::ModelMeta;
use crate::plan::Budget;
use crate::schema;
use crate::tensor::Tensor;
use crate::workspace::Workspace;

/// 計算の経路 (カーネルの選び方)。結果のビット列は変わらず、速さだけが変わる。
///
/// 並列にするかどうかは別の軸で、[`RunOptions::execution`] の `parallelism` で選ぶ。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Path {
    /// 速いカーネルを使う。CPU が対応していれば行列の積に AVX2 を使う (`MIWAKE_SIMD` で抑えられる)。
    /// `parallelism` が `Auto` なら並列に、`Serial` なら呼んだスレッドだけで計算する。
    #[default]
    Auto,
    /// 定義どおりのスカラの実装を、`parallelism` によらず呼んだスレッドだけで動かす。試験と調査用で、遅い。
    Reference,
}

impl Path {
    /// 名前。
    pub const fn name(self) -> &'static str {
        match self {
            Path::Auto => "auto",
            Path::Reference => "reference",
        }
    }

    /// 名前から作る (大文字小文字と前後の空白は無視する)。
    pub fn parse(name: &str) -> Result<Path> {
        match name.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Path::Auto),
            "reference" => Ok(Path::Reference),
            _ => Err(Error::invalid(format!(
                "unknown path {name:?} (expected auto or reference)"
            ))),
        }
    }
}

/// 実行のオプション。
///
/// ```
/// use std::time::Duration;
/// use miwake_core::{Execution, Parallelism};
/// use miwake_nn::RunOptions;
///
/// # fn main() -> miwake_core::Result<()> {
/// // 今から 2 秒の期限で、呼んだスレッドだけで計算する
/// let options = RunOptions {
///     execution: Execution {
///         parallelism: Parallelism::Serial,
///         ..Execution::default()
///     }
///     .with_timeout(Duration::from_secs(2))?,
///     ..RunOptions::default()
/// };
/// # let _ = options;
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, Default)]
pub struct RunOptions {
    /// 計算の経路。
    pub path: Path,
    /// 中断の合図、期限、並列。
    ///
    /// 合図を立てるか期限 (時刻) になると、次のノードの境目 (大きな演算では途中の区切り) で
    /// [`Error::Cancelled`] か [`Error::TimeLimit`] を返す。期限は時刻なので、同じ `execution` を
    /// 複数の実行 (文字の検出と、行ごとの認識など) に渡すと、1 つの期限を共有する。
    pub execution: Execution,
}

/// 読み込んだモデル。
///
/// 読み込み時に、ファイルの CRC、メタデータ、グラフの参照と順序、受け付けるすべての入力の大きさでの
/// 形とメモリの量を検証する。受け付けた入力なら、実行が失敗するのは中断と期限のときだけ。
/// v2 の大きい f16 定数は使用する演算の間だけ f32 に展開する。`&Model` は複数のスレッドから同時に実行してよい。
pub struct Model {
    graph: Graph,
    meta: ModelMeta,
}

impl Model {
    /// ファイルから読み込む。
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<Model> {
        let file = std::fs::File::open(path.as_ref())?;
        let len = file.metadata()?.len();
        if len > MAX_FILE_LEN {
            return Err(too_large(len));
        }
        let mut bytes = Vec::with_capacity(len as usize);
        // 読んでいる間にファイルが伸びても、上限より多くは読まない
        file.take(MAX_FILE_LEN + 1).read_to_end(&mut bytes)?;
        Model::from_bytes(&bytes)
    }

    /// バイト列から読み込む。モデルが重みを所有するので、`bytes` は読み込みの後に捨ててよい。
    pub fn from_bytes(bytes: impl AsRef<[u8]>) -> Result<Model> {
        let bytes = bytes.as_ref();
        if bytes.len() as u64 > MAX_FILE_LEN {
            return Err(too_large(bytes.len() as u64));
        }
        let container = format::parse(bytes)?;
        let schema::Parsed { graph, meta } = schema::parse(&container)?;
        Ok(Model { graph, meta })
    }

    /// メタデータ (種類、入出力、文字認識の仕様とクラスの表、出自、golden)。
    pub fn meta(&self) -> &ModelMeta {
        &self.meta
    }

    /// 実行する。
    ///
    /// 入力の形は [`ModelMeta::input`] の宣言に合うこと。文字認識なら `[1, 3, 48, W]` で、`W` は
    /// [`crate::InputSpec::accepts_width`] を満たすこと。合わなければ [`Error::InvalidArgument`]
    /// (中断と期限より先に確かめる)。
    ///
    /// 速い経路で `parallelism` が `Auto` なら、計算は `miwake_core::parallel` のスレッドプール
    /// (Rayon のプールのスレッドの上から呼んだときはそのプール) で行う。`Serial` か基準の経路なら、
    /// 呼んだスレッドだけで計算し、どのプールにも入らない。
    ///
    /// 途中の値の領域は、この実行の中で使い回し、最後に使った後すぐに手放す。同時に持つ量は、値ごとに
    /// 確保しては捨てるときの最大を超えない。続けて何度も実行するときは、[`Model::run_with`] に
    /// 作業領域を渡すと、実行の間でも使い回す。
    pub fn run(&self, input: &Tensor, options: &RunOptions) -> Result<Tensor> {
        self.execute(input, options, None, &mut Workspace::new(), Budget::Peak)
    }

    /// [`Model::run`] と同じ計算を、作業領域 `workspace` の領域を使い回して行う。
    ///
    /// 結果は [`Model::run`] と同じビット列で、作業領域が前にどの実行で使われたかによらない。失敗した
    /// とき (宣言に合わない入力、中断、期限) も、作業領域はそのまま次の実行に使える。同時に実行する
    /// ときは、実行ごとに別の作業領域を渡す。
    pub fn run_with(
        &self,
        input: &Tensor,
        options: &RunOptions,
        workspace: &mut Workspace,
    ) -> Result<Tensor> {
        self.execute(input, options, None, workspace, Budget::Total)
    }

    /// 実行し、ノードごとの実行時間も返す (調査用)。
    pub fn run_profiled(
        &self,
        input: &Tensor,
        options: &RunOptions,
    ) -> Result<(Tensor, Vec<NodeTiming>)> {
        let mut timings = Vec::with_capacity(self.graph.nodes.len());
        let (workspace, budget) = (&mut Workspace::new(), Budget::Peak);
        let out = self.execute(input, options, Some(&mut timings), workspace, budget)?;
        Ok((out, timings))
    }

    /// [`Model::run_profiled`] と同じ計測を、作業領域 `workspace` の領域を使い回して行う。
    pub fn run_profiled_with(
        &self,
        input: &Tensor,
        options: &RunOptions,
        workspace: &mut Workspace,
    ) -> Result<(Tensor, Vec<NodeTiming>)> {
        let mut timings = Vec::with_capacity(self.graph.nodes.len());
        let out = self.execute(input, options, Some(&mut timings), workspace, Budget::Total)?;
        Ok((out, timings))
    }

    /// golden の記録 (変換時に ONNX Runtime で測った出力) と照らす。
    ///
    /// 記録ごとに、種と幅から決まる入力で実行し、フレームごとの argmax と上位 2 クラスの値を比べる。
    /// 食い違いはエラーではなく [`GoldenReport`] に入れて返す。期限はすべての記録の実行で共有する。
    pub fn verify_golden(&self, options: &RunOptions) -> Result<GoldenReport> {
        let golden = &self.meta.golden;
        let mut report = GoldenReport::default();
        // 記録ごとに入力の大きさが違い、検証は 1 度きりなので、領域を持ち続けない
        for record in &golden.records {
            // golden のあるモデルの記号は幅だけ (読み込み時に確かめてある)
            let shapes = self
                .graph
                .shapes(&[record.width as i64])
                .map_err(Error::internal)?;
            let input = golden::input(record.seed, &shapes[self.graph.input]);
            let out = self.run(&input, options)?;
            report.check(record, golden.tolerance, &out);
        }
        for record in &golden.maps {
            let [h, w] = record.size;
            let input = golden::input(record.seed, &[1, 3, h, w]);
            let out = self.run(&input, options)?;
            report.check_map(record, golden.tolerance, &out);
        }
        Ok(report)
    }

    fn execute(
        &self,
        input: &Tensor,
        options: &RunOptions,
        timings: Option<&mut Vec<NodeTiming>>,
        workspace: &mut Workspace,
        budget: Budget,
    ) -> Result<Tensor> {
        let kernel = match options.path {
            Path::Auto => Kernel::fast(),
            Path::Reference => Kernel::Reference,
        };
        let execution = &options.execution;
        // 実行全体を 1 度だけプールに渡す (ノードごとに渡し直さないように)。直列ならこのスレッドで。
        // プールの順番を待つ間も、中断と期限を確かめる
        parallel::install_checked(kernel.parallelism(execution), execution, || {
            exec::run(
                &self.graph,
                input,
                execution,
                kernel,
                timings,
                workspace,
                budget,
            )
        })?
    }
}

impl fmt::Debug for Model {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Model")
            .field("kind", &self.meta.kind())
            .field("nodes", &self.meta.node_count())
            .field("parameters", &self.meta.parameter_count())
            .finish_non_exhaustive()
    }
}

fn too_large(len: u64) -> Error {
    Error::LimitExceeded(format!(
        "the model file has {len} bytes; at most {MAX_FILE_LEN} are supported"
    ))
}
