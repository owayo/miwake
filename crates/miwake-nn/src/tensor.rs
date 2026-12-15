//! 入出力のテンソル。

use std::fmt;

use miwake_core::{Error, Result};

/// 行優先 (最後の軸が連続) に並べた `f32` のテンソル。
///
/// 文字認識の入力は NCHW の `[1, 3, 48, W]`、出力は `[1, T, C]` (フレーム × クラス)。
pub struct Tensor {
    shape: Vec<usize>,
    /// 値は先頭の `len` 要素。作業領域から借りた領域は、値より長いことがある。
    data: Vec<f32>,
    len: usize,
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
        Ok(Tensor {
            shape,
            data,
            len: count,
        })
    }

    /// 検証済みの形と値から作る。
    pub(crate) fn from_parts(shape: Vec<usize>, data: Vec<f32>) -> Tensor {
        debug_assert_eq!(shape.iter().product::<usize>(), data.len());
        let len = data.len();
        Tensor { shape, data, len }
    }

    /// 検証済みの形と、値を先頭の `len` 要素に持つ領域から作る (領域は値より長くてよい)。
    pub(crate) fn from_buffer(shape: Vec<usize>, data: Vec<f32>, len: usize) -> Tensor {
        debug_assert_eq!(shape.iter().product::<usize>(), len);
        debug_assert!(data.len() >= len);
        Tensor { shape, data, len }
    }

    /// 形。
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// 値 (行優先)。
    pub fn data(&self) -> &[f32] {
        &self.data[..self.len]
    }

    /// 値 (行優先、書き換えられる)。
    pub fn data_mut(&mut self) -> &mut [f32] {
        &mut self.data[..self.len]
    }

    /// 形と値に分ける。
    pub fn into_parts(mut self) -> (Vec<usize>, Vec<f32>) {
        self.data.truncate(self.len);
        (self.shape, self.data)
    }

    /// 値を持っていた領域の全体 (作業領域に返すため)。
    pub(crate) fn into_buffer(self) -> Vec<f32> {
        self.data
    }
}

impl Clone for Tensor {
    /// 値だけを写す (領域の余りは写さない)。
    fn clone(&self) -> Tensor {
        Tensor {
            shape: self.shape.clone(),
            data: self.data().to_vec(),
            len: self.len,
        }
    }
}

impl PartialEq for Tensor {
    fn eq(&self, other: &Tensor) -> bool {
        self.shape == other.shape && self.data() == other.data()
    }
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tensor")
            .field("shape", &self.shape)
            .field("data", &self.data())
            .finish()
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

    #[test]
    fn a_longer_buffer_shows_only_its_values() {
        let mut t = Tensor::from_buffer(vec![2], vec![1.0, 2.0, 9.0, 9.0], 2);
        assert_eq!(t.data(), [1.0, 2.0]);
        t.data_mut()[1] = 3.0;
        assert_eq!(t, Tensor::new(vec![2], vec![1.0, 3.0]).unwrap());
        // 写しと、分けた値には、領域の余りが付かない
        let copy = t.clone();
        assert_eq!(copy.clone().into_buffer(), [1.0, 3.0]);
        assert_eq!(format!("{copy:?}"), format!("{t:?}"));
        assert_eq!(t.into_parts(), (vec![2], vec![1.0, 3.0]));
    }
}
