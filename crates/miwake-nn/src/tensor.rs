//! 入出力のテンソル。

use miwake_core::{Error, Result};

/// 行優先 (最後の軸が連続) に並べた `f32` のテンソル。
///
/// 文字認識の入力は NCHW の `[1, 3, 48, W]`、出力は `[1, T, C]` (フレーム × クラス)。
#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    shape: Vec<usize>,
    data: Vec<f32>,
}

impl Tensor {
    /// 形と値から作る。値の数が形の要素数と違えば [`Error::InvalidArgument`]。
    pub fn new(shape: Vec<usize>, data: Vec<f32>) -> Result<Tensor> {
        let count = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| Error::invalid(format!("tensor shape {shape:?} overflows")))?;
        if count != data.len() {
            return Err(Error::invalid(format!(
                "tensor shape {shape:?} needs {count} values but {} were given",
                data.len()
            )));
        }
        Ok(Tensor { shape, data })
    }

    /// 検証済みの形と値から作る。
    pub(crate) fn from_parts(shape: Vec<usize>, data: Vec<f32>) -> Tensor {
        debug_assert_eq!(shape.iter().product::<usize>(), data.len());
        Tensor { shape, data }
    }

    /// 形。
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// 値 (行優先)。
    pub fn data(&self) -> &[f32] {
        &self.data
    }

    /// 値 (行優先、書き換えられる)。
    pub fn data_mut(&mut self) -> &mut [f32] {
        &mut self.data
    }

    /// 形と値に分ける。
    pub fn into_parts(self) -> (Vec<usize>, Vec<f32>) {
        (self.shape, self.data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_checks_the_element_count() {
        let t = Tensor::new(vec![2, 3], vec![0.0; 6]).unwrap();
        assert_eq!(t.shape(), &[2, 3]);
        assert_eq!(t.data().len(), 6);
        assert!(Tensor::new(vec![2, 3], vec![0.0; 5]).is_err());
        assert!(Tensor::new(vec![usize::MAX, 2], vec![]).is_err());
        // 軸のない形 (スカラ) は値 1 つ
        assert!(Tensor::new(vec![], vec![1.0]).is_ok());
    }
}
