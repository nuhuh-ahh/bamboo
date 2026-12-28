//! `bamboo-tensor` — tensor + autograd (reverse-mode) + optimizer viết tay bằng Rust thuần (0 crate).
//!
//! Thiết kế: **tape** (arena) — mỗi phép toán thêm một node vào `Tape` và trả về handle `T` (chỉ số node).
//! Gradient lưu riêng trong `Tape::grads` để lan truyền ngược không đụng borrow checker.
//!
//! Các phép toán có sẵn (đủ để dựng một decoder kiểu Llama/Qwen và ViT):
//! - phần tử: `add/sub/mul/div` (có broadcasting kiểu NumPy), `scale`, `neg`, `exp`, `log`, `sqrt`,
//!   `rsqrt`, `tanh`, `sigmoid`, `relu`, `silu`, `gelu`
//! - giảm chiều: `sum_all`, `mean_all`, `sum_axis`
//! - hình dạng: `reshape`, `transpose` (hai chiều cuối)
//! - đại số: `matmul` (theo lô + broadcasting batch, GEMM AVX2), `embedding`
//! - mất mát/chuẩn hoá: `softmax_last`, `log_softmax_last`, `cross_entropy`, `rmsnorm`, `layernorm`
//! - tối ưu: [`AdamW`] (weight decay decoupled)
//!
//! Có [`grad_check`] để so gradient giải tích với sai phân hữu hạn.

pub mod gemm;

/// Handle tới một node trong [`Tape`].
pub type T = usize;

#[derive(Clone, Debug)]
enum Op {
    Leaf,
    Add(T, T),
    Sub(T, T),
    Mul(T, T),
    Div(T, T),
    Scale(T, f32),
    Neg(T),
    Exp(T),
    Log(T),
    Sqrt(T),
    Rsqrt(T),
    Tanh(T),
    Sigmoid(T),
    Relu(T),
    Silu(T),
    Gelu(T),
    SumAll(T),
    MeanAll(T),
    SumAxis(T, usize, bool),
    Reshape(T),
    Transpose(T),
    Permute(T, Vec<usize>),
    RepeatHeads(T, usize),
    Rope { x: T, cos: T, sin: T },
    MatMul(T, T),
    SoftmaxLast(T),
    LogSoftmaxLast(T),
    CrossEntropy { logits: T, targets: Vec<u32> },
    Embedding { weight: T, indices: Vec<u32> },
    RmsNorm { x: T, w: T, eps: f32 },
    LayerNorm { x: T, w: T, b: T, eps: f32 },
}

struct Node {
    data: Vec<f32>,
    shape: Vec<usize>,
    requires_grad: bool,
    op: Op,
}

/// Đồ thị tính toán (arena). Mọi phép toán đều thêm node vào cuối; `backward` duyệt ngược chỉ số.
pub struct Tape {
    nodes: Vec<Node>,
    grads: Vec<Vec<f32>>,
}

/// Số phần tử của một shape.
pub fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

fn broadcast_shape(a: &[usize], b: &[usize]) -> Option<Vec<usize>> {
    let nd = a.len().max(b.len());
    let pa = nd - a.len();
    let pb = nd - b.len();
    let mut out = vec![0usize; nd];
    for d in 0..nd {
        let da = if d < pa { 1 } else { a[d - pa] };
        let db = if d < pb { 1 } else { b[d - pb] };
        out[d] = if da == db {
            da
        } else if da == 1 {
            db
        } else if db == 1 {
            da
        } else {
            return None;
        };
    }
    Some(out)
}

/// Stride (theo phần tử) của `s` khi được broadcast lên `nd` chiều; chiều bị broadcast có stride 0.
fn broadcast_strides(s: &[usize], nd: usize) -> Vec<usize> {
    let pad = nd - s.len();
    let mut strd = vec![0usize; nd];
    let mut acc = 1usize;
    for d in (0..s.len()).rev() {
        let dim = s[d];
        strd[pad + d] = if dim == 1 { 0 } else { acc };
        acc *= dim;
    }
    strd
}

/// Với mỗi phần tử của đầu ra, trả về chỉ số tương ứng trong `a` và trong `b`.
fn broadcast_maps(sa: &[usize], sb: &[usize], out_shape: &[usize]) -> (Vec<usize>, Vec<usize>) {
    let out_len = numel(out_shape);
    let nd = out_shape.len();
    let stra = broadcast_strides(sa, nd);
    let strb = broadcast_strides(sb, nd);
    let mut ma = Vec::with_capacity(out_len);
    let mut mb = Vec::with_capacity(out_len);
    let mut idx = vec![0usize; nd];
    let mut ia = 0usize;
    let mut ib = 0usize;
    for _ in 0..out_len {
        ma.push(ia);
        mb.push(ib);
        for d in (0..nd).rev() {
            idx[d] += 1;
            ia += stra[d];
            ib += strb[d];
            if idx[d] < out_shape[d] {
                break;
            }
            ia -= stra[d] * idx[d];
            ib -= strb[d] * idx[d];
            idx[d] = 0;
        }
    }
    (ma, mb)
}

/// Offset (theo phần tử) của từng ma trận trong batch của `batch_shape` khi broadcast lên `out_batch`.
fn batch_offsets(batch_shape: &[usize], out_batch: &[usize], mat_size: usize) -> Vec<usize> {
    let nb = numel(out_batch);
    let nd = out_batch.len();
    let pad = nd - batch_shape.len();
    let mut strides = vec![0usize; nd];
    let mut acc = 1usize;
    for d in (0..batch_shape.len()).rev() {
        let dim = batch_shape[d];
        strides[pad + d] = if dim == 1 { 0 } else { acc };
        acc *= dim;
    }
    let mut res = Vec::with_capacity(nb);
    let mut idx = vec![0usize; nd];
    let mut off = 0usize;
    for _ in 0..nb {
        res.push(off * mat_size);
        for d in (0..nd).rev() {
            idx[d] += 1;
            off += strides[d];
            if idx[d] < out_batch[d] {
                break;
            }
            off -= strides[d] * idx[d];
            idx[d] = 0;
        }
    }
    res
}

/// Bản đồ chỉ số cho phép giảm theo trục: trả về (shape đầu ra dạng keepdim, out_idx cho từng phần tử input).
fn axis_reduce_map(shape: &[usize], axis: usize) -> (Vec<usize>, Vec<usize>) {
    let nd = shape.len();
    let total = numel(shape);
    let mut strides = vec![0usize; nd];
    let mut acc = 1usize;
    for d in (0..nd).rev() {
        if d == axis {
            strides[d] = 0;
        } else {
            strides[d] = acc;
            acc *= shape[d];
        }
    }
    let mut out_shape = shape.to_vec();
    out_shape[axis] = 1;
    let mut map = Vec::with_capacity(total);
    let mut coords = vec![0usize; nd];
    for _ in 0..total {
        let mut oi = 0usize;
        for d in 0..nd {
            oi += coords[d] * strides[d];
        }
        map.push(oi);
        for d in (0..nd).rev() {
            coords[d] += 1;
            if coords[d] < shape[d] {
                break;
            }
            coords[d] = 0;
        }
    }
    (out_shape, map)
}

fn softmax_rows(x: &[f32], rows: usize, c: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; x.len()];
    for r in 0..rows {
        let row = &x[r * c..(r + 1) * c];
        let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut s = 0.0f32;
        for j in 0..c {
            let e = (row[j] - m).exp();
            y[r * c + j] = e;
            s += e;
        }
        let inv = 1.0 / s;
        for j in 0..c {
            y[r * c + j] *= inv;
        }
    }
    y
}

fn log_softmax_rows(x: &[f32], rows: usize, c: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; x.len()];
    for r in 0..rows {
        let row = &x[r * c..(r + 1) * c];
        let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut s = 0.0f32;
        for j in 0..c {
            s += (row[j] - m).exp();
        }
        let lse = m + s.ln();
        for j in 0..c {
            y[r * c + j] = row[j] - lse;
        }
    }
    y
}

fn sigmoid_f(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Đổi thứ tự trục: trả về (shape mới, dữ liệu đã hoán vị). `axes[d]` = trục gốc của trục ra `d`.
fn permute_data(data: &[f32], shape: &[usize], axes: &[usize]) -> (Vec<usize>, Vec<f32>) {
    let nd = shape.len();
    debug_assert_eq!(axes.len(), nd);
    let out_shape: Vec<usize> = axes.iter().map(|&a| shape[a]).collect();
    let total = data.len();
    let mut strd = vec![1usize; nd];
    for d in (0..nd.saturating_sub(1)).rev() {
        strd[d] = strd[d + 1] * shape[d + 1];
    }
    let mut out = vec![0.0f32; total];
    let mut coords = vec![0usize; nd];
    for k in 0..total {
        let mut ii = 0usize;
        for d in 0..nd {
            ii += coords[d] * strd[axes[d]];
        }
        out[k] = data[ii];
        for d in (0..nd).rev() {
            coords[d] += 1;
            if coords[d] < out_shape[d] {
                break;
            }
            coords[d] = 0;
        }
    }
    (out_shape, out)
}

/// Nghịch đảo của hoán vị trục `axes`.
pub fn inverse_permutation(axes: &[usize]) -> Vec<usize> {
    let mut inv = vec![0usize; axes.len()];
    for (i, &a) in axes.iter().enumerate() {
        inv[a] = i;
    }
    inv
}

#[inline]
fn add_scaled(dst: &mut [f32], src: &[f32], scale: f32) {
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        *d += *s * scale;
    }
}

#[derive(Clone, Copy)]
enum Bin {
    Add,
    Sub,
    Mul,
    Div,
}

impl Tape {
    pub fn new() -> Tape {
        Tape { nodes: Vec::new(), grads: Vec::new() }
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn shape(&self, t: T) -> &[usize] {
        &self.nodes[t].shape
    }

    pub fn data(&self, t: T) -> &[f32] {
        &self.nodes[t].data
    }

    pub fn grad(&self, t: T) -> &[f32] {
        &self.grads[t]
    }

    /// Gradient hiện tại của node (ghi được) — dùng cho gradient clipping.
    pub fn grad_mut(&mut self, t: T) -> &mut [f32] {
        &mut self.grads[t]
    }

    pub fn requires_grad(&self, t: T) -> bool {
        self.nodes[t].requires_grad
    }

    /// Giá trị của tensor 1 phần tử (loss).
    pub fn scalar_value(&self, t: T) -> f32 {
        assert_eq!(self.nodes[t].data.len(), 1, "scalar_value cần tensor 1 phần tử");
        self.nodes[t].data[0]
    }

    fn push(&mut self, shape: Vec<usize>, data: Vec<f32>, op: Op, rg: bool) -> T {
        debug_assert_eq!(numel(&shape), data.len(), "shape {:?} không khớp {} phần tử", shape, data.len());
        let id = self.nodes.len();
        self.grads.push(if rg { vec![0.0f32; data.len()] } else { Vec::new() });
        self.nodes.push(Node { data, shape, requires_grad: rg, op });
        id
    }

    /// Hằng số / input (không cần gradient).
    pub fn leaf(&mut self, shape: &[usize], data: Vec<f32>) -> T {
        self.push(shape.to_vec(), data, Op::Leaf, false)
    }

    /// Tham số (cần gradient).
    pub fn param(&mut self, shape: &[usize], data: Vec<f32>) -> T {
        self.push(shape.to_vec(), data, Op::Leaf, true)
    }

    pub fn zeros(&mut self, shape: &[usize]) -> T {
        self.leaf(shape, vec![0.0; numel(shape)])
    }

    pub fn zeros_param(&mut self, shape: &[usize]) -> T {
        self.param(shape, vec![0.0; numel(shape)])
    }

    pub fn ones(&mut self, shape: &[usize]) -> T {
        self.leaf(shape, vec![1.0; numel(shape)])
    }

    pub fn scalar(&mut self, v: f32) -> T {
        self.leaf(&[1], vec![v])
    }

    pub fn zero_grads(&mut self) {
        for g in &mut self.grads {
            g.fill(0.0);
        }
    }

    /// Mốc vị trí hiện tại của tape — dùng với [`Tape::rewind`] để cắt đồ thị sau mỗi bước học
    /// (tránh tape phình vô hạn qua nhiều bước).
    pub fn mark(&self) -> usize {
        self.nodes.len()
    }

    /// Cắt bỏ mọi node được thêm sau `mark` (tham số tạo trước mốc vẫn giữ nguyên).
    pub fn rewind(&mut self, mark: usize) {
        assert!(mark <= self.nodes.len(), "rewind: mốc {} vượt quá tape ({})", mark, self.nodes.len());
        self.nodes.truncate(mark);
        self.grads.truncate(mark);
    }

    // ---------------------------------------------------------------- phần tử

    fn binary_op(&mut self, a: T, b: T, kind: Bin) -> T {
        let sa = self.nodes[a].shape.clone();
        let sb = self.nodes[b].shape.clone();
        let out_shape = broadcast_shape(&sa, &sb)
            .unwrap_or_else(|| panic!("không broadcast được shape {:?} với {:?}", sa, sb));
        let (ma, mb) = broadcast_maps(&sa, &sb, &out_shape);
        let mut out = vec![0.0f32; ma.len()];
        {
            let da = &self.nodes[a].data;
            let db = &self.nodes[b].data;
            for k in 0..out.len() {
                let x = da[ma[k]];
                let y = db[mb[k]];
                out[k] = match kind {
                    Bin::Add => x + y,
                    Bin::Sub => x - y,
                    Bin::Mul => x * y,
                    Bin::Div => x / y,
                };
            }
        }
        let rg = self.nodes[a].requires_grad || self.nodes[b].requires_grad;
        let op = match kind {
            Bin::Add => Op::Add(a, b),
            Bin::Sub => Op::Sub(a, b),
            Bin::Mul => Op::Mul(a, b),
            Bin::Div => Op::Div(a, b),
        };
        self.push(out_shape, out, op, rg)
    }

    pub fn add(&mut self, a: T, b: T) -> T {
        self.binary_op(a, b, Bin::Add)
    }

    pub fn sub(&mut self, a: T, b: T) -> T {
        self.binary_op(a, b, Bin::Sub)
    }

    pub fn mul(&mut self, a: T, b: T) -> T {
        self.binary_op(a, b, Bin::Mul)
    }

    pub fn div(&mut self, a: T, b: T) -> T {
        self.binary_op(a, b, Bin::Div)
    }

    fn unary_op(&mut self, a: T, f: impl Fn(f32) -> f32, op: Op) -> T {
        let rg = self.nodes[a].requires_grad;
        let shape = self.nodes[a].shape.clone();
        let data: Vec<f32> = self.nodes[a].data.iter().map(|&x| f(x)).collect();
        self.push(shape, data, op, rg)
    }

    pub fn scale(&mut self, a: T, s: f32) -> T {
        self.unary_op(a, |x| x * s, Op::Scale(a, s))
    }

    pub fn neg(&mut self, a: T) -> T {
        self.unary_op(a, |x| -x, Op::Neg(a))
    }

    pub fn exp(&mut self, a: T) -> T {
        self.unary_op(a, f32::exp, Op::Exp(a))
    }

    pub fn log(&mut self, a: T) -> T {
        self.unary_op(a, f32::ln, Op::Log(a))
    }

    pub fn sqrt(&mut self, a: T) -> T {
        self.unary_op(a, f32::sqrt, Op::Sqrt(a))
    }

    pub fn rsqrt(&mut self, a: T) -> T {
        self.unary_op(a, |x| 1.0 / x.sqrt(), Op::Rsqrt(a))
    }

    pub fn tanh(&mut self, a: T) -> T {
        self.unary_op(a, f32::tanh, Op::Tanh(a))
    }

    pub fn sigmoid(&mut self, a: T) -> T {
        self.unary_op(a, sigmoid_f, Op::Sigmoid(a))
    }

    pub fn relu(&mut self, a: T) -> T {
        self.unary_op(a, |x| if x > 0.0 { x } else { 0.0 }, Op::Relu(a))
    }

    pub fn silu(&mut self, a: T) -> T {
        self.unary_op(a, |x| x * sigmoid_f(x), Op::Silu(a))
    }

    /// GELU xấp xỉ tanh (như GPT-2).
    pub fn gelu(&mut self, a: T) -> T {
        const K: f32 = 0.797_884_6; // sqrt(2/pi)
        self.unary_op(
            a,
            |x| 0.5 * x * (1.0 + (K * (x + 0.044715 * x * x * x)).tanh()),
            Op::Gelu(a),
        )
    }

    // ---------------------------------------------------------------- giảm chiều

    pub fn sum_all(&mut self, a: T) -> T {
        let rg = self.nodes[a].requires_grad;
        let s: f32 = self.nodes[a].data.iter().sum();
        self.push(vec![1], vec![s], Op::SumAll(a), rg)
    }

    pub fn mean_all(&mut self, a: T) -> T {
        let rg = self.nodes[a].requires_grad;
        let n = self.nodes[a].data.len().max(1) as f32;
        let s: f32 = self.nodes[a].data.iter().sum::<f32>() / n;
        self.push(vec![1], vec![s], Op::MeanAll(a), rg)
    }

    /// Cộng theo một trục. `keepdim=true` giữ trục với kích thước 1.
    pub fn sum_axis(&mut self, a: T, axis: usize, keepdim: bool) -> T {
        let shape = self.nodes[a].shape.clone();
        assert!(axis < shape.len(), "sum_axis: trục {} vượt quá {} chiều", axis, shape.len());
        let (mut out_shape, map) = axis_reduce_map(&shape, axis);
        if !keepdim {
            out_shape.remove(axis);
        }
        let mut out = vec![0.0f32; numel(&out_shape)];
        {
            let xd = &self.nodes[a].data;
            for (k, &oi) in map.iter().enumerate() {
                out[oi] += xd[k];
            }
        }
        let rg = self.nodes[a].requires_grad;
        self.push(out_shape, out, Op::SumAxis(a, axis, keepdim), rg)
    }

    // ---------------------------------------------------------------- hình dạng

    pub fn reshape(&mut self, a: T, shape: &[usize]) -> T {
        let cur = self.nodes[a].shape.clone();
        assert_eq!(numel(&cur), numel(shape), "reshape: {:?} → {:?} khác số phần tử", cur, shape);
        let rg = self.nodes[a].requires_grad;
        let data = self.nodes[a].data.clone();
        self.push(shape.to_vec(), data, Op::Reshape(a), rg)
    }

    /// Đảo hai chiều cuối: `[..., M, N] → [..., N, M]`.
    pub fn transpose(&mut self, a: T) -> T {
        let shape = self.nodes[a].shape.clone();
        assert!(shape.len() >= 2, "transpose cần tensor ≥ 2 chiều");
        let nd = shape.len();
        let m = shape[nd - 2];
        let n = shape[nd - 1];
        let batch = numel(&shape[..nd - 2]);
        let mut out = vec![0.0f32; self.nodes[a].data.len()];
        {
            let xd = &self.nodes[a].data;
            for b in 0..batch {
                let base = b * m * n;
                for i in 0..m {
                    for j in 0..n {
                        out[base + j * m + i] = xd[base + i * n + j];
                    }
                }
            }
        }
        let mut out_shape = shape.clone();
        out_shape[nd - 2] = n;
        out_shape[nd - 1] = m;
        let rg = self.nodes[a].requires_grad;
        self.push(out_shape, out, Op::Transpose(a), rg)
    }

    /// Đổi thứ tự trục bất kỳ: `axes[d]` = trục gốc của trục ra `d` (vd `[1, 0, 2]`).
    pub fn permute(&mut self, a: T, axes: &[usize]) -> T {
        let shape = self.nodes[a].shape.clone();
        let nd = shape.len();
        assert_eq!(axes.len(), nd, "permute: cần {} trục, nhận {}", nd, axes.len());
        let mut seen = vec![false; nd];
        for &ax in axes {
            assert!(ax < nd, "permute: trục {} vượt quá {} chiều", ax, nd);
            assert!(!seen[ax], "permute: trục {} bị lặp", ax);
            seen[ax] = true;
        }
        let (out_shape, out) = permute_data(&self.nodes[a].data, &shape, axes);
        let rg = self.nodes[a].requires_grad;
        self.push(out_shape, out, Op::Permute(a, axes.to_vec()), rg)
    }

    /// Lặp mỗi head (trục 0) `repeats` lần liên tiếp: `[Hkv, ...] → [Hkv*repeats, ...]` (cho GQA).
    pub fn repeat_heads(&mut self, a: T, repeats: usize) -> T {
        let shape = self.nodes[a].shape.clone();
        assert!(shape.len() >= 2, "repeat_heads cần tensor ≥ 2 chiều");
        assert!(repeats >= 1, "repeat_heads: repeats phải ≥ 1");
        let hkv = shape[0];
        let rest = numel(&shape[1..]);
        let mut out_shape = shape.clone();
        out_shape[0] = hkv * repeats;
        let mut out = vec![0.0f32; numel(&out_shape)];
        {
            let xd = &self.nodes[a].data;
            for h in 0..hkv {
                for r in 0..repeats {
                    let dst = (h * repeats + r) * rest;
                    out[dst..dst + rest].copy_from_slice(&xd[h * rest..(h + 1) * rest]);
                }
            }
        }
        let rg = self.nodes[a].requires_grad;
        self.push(out_shape, out, Op::RepeatHeads(a, repeats), rg)
    }

    /// Xoay RoPE (kiểu Llama, "rotate half"): `x` shape `[T, H, hd]`, `cos`/`sin` shape `[T, hd/2]`.
    ///
    /// Với mỗi cặp `(i, i + hd/2)`: `y1 = x1·cos − x2·sin`, `y2 = x2·cos + x1·sin`.
    pub fn rope(&mut self, x: T, cos: T, sin: T) -> T {
        let shape = self.nodes[x].shape.clone();
        assert_eq!(shape.len(), 3, "rope cần x shape [T, H, hd]");
        let (t_len, n_heads, hd) = (shape[0], shape[1], shape[2]);
        assert!(hd % 2 == 0, "rope: hd phải chẵn");
        let half = hd / 2;
        assert!(self.nodes[cos].data.len() >= t_len * half, "rope: cos phải có ít nhất {} phần tử [T, hd/2]", t_len * half);
        assert!(self.nodes[sin].data.len() >= t_len * half, "rope: sin phải có ít nhất {} phần tử [T, hd/2]", t_len * half);
        let mut out = vec![0.0f32; self.nodes[x].data.len()];
        {
            let xd = &self.nodes[x].data;
            let cd = &self.nodes[cos].data;
            let sd = &self.nodes[sin].data;
            for t in 0..t_len {
                for h in 0..n_heads {
                    let base = (t * n_heads + h) * hd;
                    for i in 0..half {
                        let x1 = xd[base + i];
                        let x2 = xd[base + i + half];
                        let c = cd[t * half + i];
                        let s = sd[t * half + i];
                        out[base + i] = x1 * c - x2 * s;
                        out[base + i + half] = x2 * c + x1 * s;
                    }
                }
            }
        }
        let rg = self.nodes[x].requires_grad;
        self.push(shape, out, Op::Rope { x, cos, sin }, rg)
    }

    // ---------------------------------------------------------------- đại số

    /// Nhân ma trận có batch + broadcasting batch: `[..., M, K] × [..., K, N] → [..., M, N]`.
    pub fn matmul(&mut self, a: T, b: T) -> T {
        let sa = self.nodes[a].shape.clone();
        let sb = self.nodes[b].shape.clone();
        assert!(sa.len() >= 2 && sb.len() >= 2, "matmul cần tensor ≥ 2 chiều");
        let m = sa[sa.len() - 2];
        let k = sa[sa.len() - 1];
        let k2 = sb[sb.len() - 2];
        let n = sb[sb.len() - 1];
        assert_eq!(k, k2, "matmul: số cột A ({}) phải bằng số hàng B ({})", k, k2);
        let ba = &sa[..sa.len() - 2];
        let bb = &sb[..sb.len() - 2];
        let out_batch = broadcast_shape(ba, bb)
            .unwrap_or_else(|| panic!("matmul: batch {:?} và {:?} không broadcast được", ba, bb));
        let nb = numel(&out_batch);
        let offs_a = batch_offsets(ba, &out_batch, m * k);
        let offs_b = batch_offsets(bb, &out_batch, k * n);
        let mut out = vec![0.0f32; nb * m * n];
        {
            let da = &self.nodes[a].data;
            let db = &self.nodes[b].data;
            for bi in 0..nb {
                gemm::matmul_into(
                    m,
                    n,
                    k,
                    &da[offs_a[bi]..offs_a[bi] + m * k],
                    &db[offs_b[bi]..offs_b[bi] + k * n],
                    &mut out[bi * m * n..(bi + 1) * m * n],
                );
            }
        }
        let mut out_shape = out_batch;
        out_shape.push(m);
        out_shape.push(n);
        let rg = self.nodes[a].requires_grad || self.nodes[b].requires_grad;
        self.push(out_shape, out, Op::MatMul(a, b), rg)
    }

    /// Lấy các hàng của bảng `weight [V, D]` theo `indices` → `[len(indices), D]`.
    pub fn embedding(&mut self, weight: T, indices: &[u32]) -> T {
        let ws = self.nodes[weight].shape.clone();
        assert_eq!(ws.len(), 2, "embedding: weight phải có shape [V, D]");
        let (v, d) = (ws[0], ws[1]);
        let mut out = vec![0.0f32; indices.len() * d];
        {
            let wd = &self.nodes[weight].data;
            for (i, &ix) in indices.iter().enumerate() {
                let ix = ix as usize;
                assert!(ix < v, "embedding: chỉ số {} vượt quá vocab {}", ix, v);
                out[i * d..(i + 1) * d].copy_from_slice(&wd[ix * d..(ix + 1) * d]);
            }
        }
        let rg = self.nodes[weight].requires_grad;
        self.push(vec![indices.len(), d], out, Op::Embedding { weight, indices: indices.to_vec() }, rg)
    }

    // ---------------------------------------------------------------- softmax / mất mát / chuẩn hoá

    /// Softmax ổn định theo chiều cuối.
    pub fn softmax_last(&mut self, a: T) -> T {
        let shape = self.nodes[a].shape.clone();
        let c = *shape.last().expect("softmax cần ít nhất 1 chiều");
        assert!(c > 0, "softmax: chiều cuối rỗng");
        let rows = self.nodes[a].data.len() / c;
        let y = softmax_rows(&self.nodes[a].data, rows, c);
        let rg = self.nodes[a].requires_grad;
        self.push(shape, y, Op::SoftmaxLast(a), rg)
    }

    /// Log-softmax ổn định theo chiều cuối.
    pub fn log_softmax_last(&mut self, a: T) -> T {
        let shape = self.nodes[a].shape.clone();
        let c = *shape.last().expect("log_softmax cần ít nhất 1 chiều");
        assert!(c > 0, "log_softmax: chiều cuối rỗng");
        let rows = self.nodes[a].data.len() / c;
        let y = log_softmax_rows(&self.nodes[a].data, rows, c);
        let rg = self.nodes[a].requires_grad;
        self.push(shape, y, Op::LogSoftmaxLast(a), rg)
    }

    /// Cross-entropy trung bình: `logits [N, V]`, `targets` dài `N` → loss vô hướng `[1]`.
    pub fn cross_entropy(&mut self, logits: T, targets: &[u32]) -> T {
        let shape = self.nodes[logits].shape.clone();
        assert_eq!(shape.len(), 2, "cross_entropy cần logits shape [N, V]");
        let (n, v) = (shape[0], shape[1]);
        assert_eq!(targets.len(), n, "cross_entropy: cần {} target, nhận {}", n, targets.len());
        let mut loss = 0.0f32;
        {
            let x = &self.nodes[logits].data;
            for i in 0..n {
                let row = &x[i * v..(i + 1) * v];
                let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut s = 0.0f32;
                for j in 0..v {
                    s += (row[j] - m).exp();
                }
                let lse = m + s.ln();
                let t = targets[i] as usize;
                assert!(t < v, "cross_entropy: target {} vượt quá vocab {}", t, v);
                loss += -(row[t] - lse);
            }
        }
        loss /= n.max(1) as f32;
        let rg = self.nodes[logits].requires_grad;
        self.push(vec![1], vec![loss], Op::CrossEntropy { logits, targets: targets.to_vec() }, rg)
    }

    /// RMSNorm theo chiều cuối: `y = x / sqrt(mean(x²) + eps) * w`.
    pub fn rmsnorm(&mut self, x: T, w: T, eps: f32) -> T {
        let shape = self.nodes[x].shape.clone();
        let c = *shape.last().expect("rmsnorm cần ≥ 1 chiều");
        assert!(c > 0, "rmsnorm: chiều cuối rỗng");
        assert_eq!(self.nodes[w].data.len(), c, "rmsnorm: weight phải dài bằng chiều cuối ({})", c);
        let total = self.nodes[x].data.len();
        let rows = total / c;
        let mut out = vec![0.0f32; total];
        {
            let xd = &self.nodes[x].data;
            let wd = &self.nodes[w].data;
            for r in 0..rows {
                let row = &xd[r * c..(r + 1) * c];
                let ms = row.iter().map(|&v| v * v).sum::<f32>() / c as f32;
                let inv = 1.0 / (ms + eps).sqrt();
                for j in 0..c {
                    out[r * c + j] = row[j] * inv * wd[j];
                }
            }
        }
        let rg = self.nodes[x].requires_grad || self.nodes[w].requires_grad;
        self.push(shape, out, Op::RmsNorm { x, w, eps }, rg)
    }

    /// LayerNorm theo chiều cuối: `y = (x - μ) / sqrt(σ² + eps) * w + b`.
    pub fn layernorm(&mut self, x: T, w: T, b: T, eps: f32) -> T {
        let shape = self.nodes[x].shape.clone();
        let c = *shape.last().expect("layernorm cần ≥ 1 chiều");
        assert!(c > 0, "layernorm: chiều cuối rỗng");
        assert_eq!(self.nodes[w].data.len(), c, "layernorm: weight phải dài bằng chiều cuối");
        assert_eq!(self.nodes[b].data.len(), c, "layernorm: bias phải dài bằng chiều cuối");
        let total = self.nodes[x].data.len();
        let rows = total / c;
        let mut out = vec![0.0f32; total];
        {
            let xd = &self.nodes[x].data;
            let wd = &self.nodes[w].data;
            let bd = &self.nodes[b].data;
            for r in 0..rows {
                let row = &xd[r * c..(r + 1) * c];
                let mean = row.iter().sum::<f32>() / c as f32;
                let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / c as f32;
                let inv = 1.0 / (var + eps).sqrt();
                for j in 0..c {
                    out[r * c + j] = (row[j] - mean) * inv * wd[j] + bd[j];
                }
            }
        }
        let rg = self.nodes[x].requires_grad || self.nodes[w].requires_grad || self.nodes[b].requires_grad;
        self.push(shape, out, Op::LayerNorm { x, w, b, eps }, rg)
    }

    // ---------------------------------------------------------------- lan truyền ngược

    /// Lan truyền ngược từ `loss` (tensor 1 phần tử). Gradient cộng dồn vào `grads`.
    pub fn backward(&mut self, loss: T) {
        assert_eq!(self.nodes[loss].data.len(), 1, "backward cần loss là tensor 1 phần tử");
        assert!(self.nodes[loss].requires_grad, "loss không phụ thuộc tham số nào (requires_grad = false)");
        let nodes = &self.nodes;
        let grads = &mut self.grads;
        // Xoá gradient cũ của mọi node trong đồ thị (tránh lan truyền lại gradient của bước trước).
        for i in 0..=loss {
            grads[i].fill(0.0);
        }
        grads[loss][0] = 1.0;

        for idx in (0..=loss).rev() {
            if !nodes[idx].requires_grad {
                continue;
            }
            let g = std::mem::take(&mut grads[idx]);
            match &nodes[idx].op {
                Op::Leaf => {}
                Op::Add(a, b) => {
                    let (sa, sb) = (&nodes[*a].shape, &nodes[*b].shape);
                    let (ma, mb) = broadcast_maps(sa, sb, &nodes[idx].shape);
                    for k in 0..g.len() {
                        if nodes[*a].requires_grad {
                            grads[*a][ma[k]] += g[k];
                        }
                        if nodes[*b].requires_grad {
                            grads[*b][mb[k]] += g[k];
                        }
                    }
                }
                Op::Sub(a, b) => {
                    let (sa, sb) = (&nodes[*a].shape, &nodes[*b].shape);
                    let (ma, mb) = broadcast_maps(sa, sb, &nodes[idx].shape);
                    for k in 0..g.len() {
                        if nodes[*a].requires_grad {
                            grads[*a][ma[k]] += g[k];
                        }
                        if nodes[*b].requires_grad {
                            grads[*b][mb[k]] -= g[k];
                        }
                    }
                }
                Op::Mul(a, b) => {
                    let (sa, sb) = (&nodes[*a].shape, &nodes[*b].shape);
                    let (ma, mb) = broadcast_maps(sa, sb, &nodes[idx].shape);
                    let da = &nodes[*a].data;
                    let db = &nodes[*b].data;
                    for k in 0..g.len() {
                        let ia = ma[k];
                        let ib = mb[k];
                        if nodes[*a].requires_grad {
                            grads[*a][ia] += g[k] * db[ib];
                        }
                        if nodes[*b].requires_grad {
                            grads[*b][ib] += g[k] * da[ia];
                        }
                    }
                }
                Op::Div(a, b) => {
                    let (sa, sb) = (&nodes[*a].shape, &nodes[*b].shape);
                    let (ma, mb) = broadcast_maps(sa, sb, &nodes[idx].shape);
                    let da = &nodes[*a].data;
                    let db = &nodes[*b].data;
                    for k in 0..g.len() {
                        let ia = ma[k];
                        let ib = mb[k];
                        let y = db[ib];
                        if nodes[*a].requires_grad {
                            grads[*a][ia] += g[k] / y;
                        }
                        if nodes[*b].requires_grad {
                            grads[*b][ib] += -g[k] * da[ia] / (y * y);
                        }
                    }
                }
                Op::Scale(a, s) => {
                    if nodes[*a].requires_grad {
                        add_scaled(&mut grads[*a], &g, *s);
                    }
                }
                Op::Neg(a) => {
                    if nodes[*a].requires_grad {
                        add_scaled(&mut grads[*a], &g, -1.0);
                    }
                }
                Op::Exp(a) => {
                    if nodes[*a].requires_grad {
                        let y = &nodes[idx].data;
                        for i in 0..g.len() {
                            grads[*a][i] += g[i] * y[i];
                        }
                    }
                }
                Op::Log(a) => {
                    if nodes[*a].requires_grad {
                        let x = &nodes[*a].data;
                        for i in 0..g.len() {
                            grads[*a][i] += g[i] / x[i];
                        }
                    }
                }
                Op::Sqrt(a) => {
                    if nodes[*a].requires_grad {
                        let y = &nodes[idx].data;
                        for i in 0..g.len() {
                            grads[*a][i] += g[i] * 0.5 / y[i];
                        }
                    }
                }
                Op::Rsqrt(a) => {
                    if nodes[*a].requires_grad {
                        let y = &nodes[idx].data;
                        for i in 0..g.len() {
                            grads[*a][i] += g[i] * (-0.5) * y[i] * y[i] * y[i];
                        }
                    }
                }
                Op::Tanh(a) => {
                    if nodes[*a].requires_grad {
                        let y = &nodes[idx].data;
                        for i in 0..g.len() {
                            grads[*a][i] += g[i] * (1.0 - y[i] * y[i]);
                        }
                    }
                }
                Op::Sigmoid(a) => {
                    if nodes[*a].requires_grad {
                        let y = &nodes[idx].data;
                        for i in 0..g.len() {
                            grads[*a][i] += g[i] * y[i] * (1.0 - y[i]);
                        }
                    }
                }
                Op::Relu(a) => {
                    if nodes[*a].requires_grad {
                        let x = &nodes[*a].data;
                        for i in 0..g.len() {
                            if x[i] > 0.0 {
                                grads[*a][i] += g[i];
                            }
                        }
                    }
                }
                Op::Silu(a) => {
                    if nodes[*a].requires_grad {
                        let x = &nodes[*a].data;
                        for i in 0..g.len() {
                            let s = sigmoid_f(x[i]);
                            grads[*a][i] += g[i] * s * (1.0 + x[i] * (1.0 - s));
                        }
                    }
                }
                Op::Gelu(a) => {
                    if nodes[*a].requires_grad {
                        const K: f32 = 0.797_884_6;
                        let x = &nodes[*a].data;
                        for i in 0..g.len() {
                            let v = x[i];
                            let th = (K * (v + 0.044715 * v * v * v)).tanh();
                            let dv = 0.5 * (1.0 + th) + 0.5 * v * (1.0 - th * th) * K * (1.0 + 3.0 * 0.044715 * v * v);
                            grads[*a][i] += g[i] * dv;
                        }
                    }
                }
                Op::SumAll(a) => {
                    if nodes[*a].requires_grad {
                        let g0 = g[0];
                        for d in grads[*a].iter_mut() {
                            *d += g0;
                        }
                    }
                }
                Op::MeanAll(a) => {
                    if nodes[*a].requires_grad {
                        let n = grads[*a].len().max(1) as f32;
                        let g0 = g[0] / n;
                        for d in grads[*a].iter_mut() {
                            *d += g0;
                        }
                    }
                }
                Op::SumAxis(a, axis, _keepdim) => {
                    if nodes[*a].requires_grad {
                        let (_, map) = axis_reduce_map(&nodes[*a].shape, *axis);
                        for (k, &oi) in map.iter().enumerate() {
                            grads[*a][k] += g[oi];
                        }
                    }
                }
                Op::Reshape(a) => {
                    if nodes[*a].requires_grad {
                        for i in 0..g.len() {
                            grads[*a][i] += g[i];
                        }
                    }
                }
                Op::Transpose(a) => {
                    if nodes[*a].requires_grad {
                        let sa = &nodes[*a].shape;
                        let nd = sa.len();
                        let m = sa[nd - 2];
                        let n = sa[nd - 1];
                        let batch = numel(&sa[..nd - 2]);
                        for b in 0..batch {
                            let base = b * m * n;
                            for i in 0..m {
                                for j in 0..n {
                                    grads[*a][base + i * n + j] += g[base + j * m + i];
                                }
                            }
                        }
                    }
                }
                Op::Permute(a, axes) => {
                    if nodes[*a].requires_grad {
                        let inv = inverse_permutation(axes);
                        let (_, gp) = permute_data(&g, &nodes[idx].shape, &inv);
                        add_scaled(&mut grads[*a], &gp, 1.0);
                    }
                }
                Op::RepeatHeads(a, repeats) => {
                    if nodes[*a].requires_grad {
                        let shape = &nodes[*a].shape;
                        let hkv = shape[0];
                        let rest = numel(&shape[1..]);
                        for h in 0..hkv {
                            for r in 0..*repeats {
                                let src = (h * *repeats + r) * rest;
                                let dst = h * rest;
                                add_scaled(&mut grads[*a][dst..dst + rest], &g[src..src + rest], 1.0);
                            }
                        }
                    }
                }
                Op::Rope { x, cos, sin } => {
                    if nodes[*x].requires_grad {
                        let shape = &nodes[*x].shape;
                        let (t_len, n_heads, hd) = (shape[0], shape[1], shape[2]);
                        let half = hd / 2;
                        let cd = &nodes[*cos].data;
                        let sd = &nodes[*sin].data;
                        for t in 0..t_len {
                            for h in 0..n_heads {
                                let base = (t * n_heads + h) * hd;
                                for i in 0..half {
                                    let g1 = g[base + i];
                                    let g2 = g[base + i + half];
                                    let c = cd[t * half + i];
                                    let s = sd[t * half + i];
                                    grads[*x][base + i] += g1 * c + g2 * s;
                                    grads[*x][base + i + half] += -g1 * s + g2 * c;
                                }
                            }
                        }
                    }
                }
                Op::MatMul(a, b) => {
                    let sa = &nodes[*a].shape;
                    let sb = &nodes[*b].shape;
                    let m = sa[sa.len() - 2];
                    let k = sa[sa.len() - 1];
                    let n = sb[sb.len() - 1];
                    let ba = &sa[..sa.len() - 2];
                    let bb = &sb[..sb.len() - 2];
                    let out_batch = &nodes[idx].shape[..nodes[idx].shape.len() - 2];
                    let nb = numel(out_batch);
                    let offs_a = batch_offsets(ba, out_batch, m * k);
                    let offs_b = batch_offsets(bb, out_batch, k * n);
                    let a_need = nodes[*a].requires_grad;
                    let b_need = nodes[*b].requires_grad;
                    let da = &nodes[*a].data;
                    let db = &nodes[*b].data;
                    for bi in 0..nb {
                        let go = &g[bi * m * n..(bi + 1) * m * n];
                        if a_need {
                            // dA = go [M, N] × Bᵀ [N, K]
                            let bb_slice = &db[offs_b[bi]..offs_b[bi] + k * n];
                            let mut bt = vec![0.0f32; n * k];
                            for kk in 0..k {
                                for j in 0..n {
                                    bt[j * k + kk] = bb_slice[kk * n + j];
                                }
                            }
                            let mut part = vec![0.0f32; m * k];
                            gemm::matmul_into(m, k, n, go, &bt, &mut part);
                            let ga = &mut grads[*a][offs_a[bi]..offs_a[bi] + m * k];
                            add_scaled(ga, &part, 1.0);
                        }
                        if b_need {
                            // dB = Aᵀ [K, M] × go [M, N]
                            let ab_slice = &da[offs_a[bi]..offs_a[bi] + m * k];
                            let mut at = vec![0.0f32; k * m];
                            for i2 in 0..m {
                                for kk in 0..k {
                                    at[kk * m + i2] = ab_slice[i2 * k + kk];
                                }
                            }
                            let mut part = vec![0.0f32; k * n];
                            gemm::matmul_into(k, n, m, &at, go, &mut part);
                            let gb = &mut grads[*b][offs_b[bi]..offs_b[bi] + k * n];
                            add_scaled(gb, &part, 1.0);
                        }
                    }
                }
                Op::SoftmaxLast(a) => {
                    if nodes[*a].requires_grad {
                        let c = *nodes[*a].shape.last().unwrap();
                        let y = &nodes[idx].data;
                        let rows = y.len() / c;
                        for r in 0..rows {
                            let mut dot = 0.0f32;
                            for j in 0..c {
                                dot += g[r * c + j] * y[r * c + j];
                            }
                            for j in 0..c {
                                grads[*a][r * c + j] += y[r * c + j] * (g[r * c + j] - dot);
                            }
                        }
                    }
                }
                Op::LogSoftmaxLast(a) => {
                    if nodes[*a].requires_grad {
                        let c = *nodes[*a].shape.last().unwrap();
                        let y = &nodes[idx].data;
                        let rows = y.len() / c;
                        for r in 0..rows {
                            let mut sum_g = 0.0f32;
                            for j in 0..c {
                                sum_g += g[r * c + j];
                            }
                            for j in 0..c {
                                grads[*a][r * c + j] += g[r * c + j] - y[r * c + j].exp() * sum_g;
                            }
                        }
                    }
                }
                Op::CrossEntropy { logits, targets } => {
                    if nodes[*logits].requires_grad {
                        let (n, v) = (nodes[*logits].shape[0], nodes[*logits].shape[1]);
                        let scale = g[0] / n.max(1) as f32;
                        let xd = &nodes[*logits].data;
                        let gl = &mut grads[*logits];
                        for i in 0..n {
                            let row = &xd[i * v..(i + 1) * v];
                            let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                            let mut s = 0.0f32;
                            for j in 0..v {
                                s += (row[j] - m).exp();
                            }
                            let inv = 1.0 / s;
                            let t = targets[i] as usize;
                            for j in 0..v {
                                let p = (row[j] - m).exp() * inv;
                                let d = p - if j == t { 1.0 } else { 0.0 };
                                gl[i * v + j] += d * scale;
                            }
                        }
                    }
                }
                Op::Embedding { weight, indices } => {
                    if nodes[*weight].requires_grad {
                        let d = nodes[*weight].shape[1];
                        let gw = &mut grads[*weight];
                        for (i, &ix) in indices.iter().enumerate() {
                            let ix = ix as usize;
                            for j in 0..d {
                                gw[ix * d + j] += g[i * d + j];
                            }
                        }
                    }
                }
                Op::RmsNorm { x, w, eps } => {
                    let c = nodes[*w].data.len();
                    let total = nodes[*x].data.len();
                    let rows = total / c;
                    let xd = &nodes[*x].data;
                    let wd = &nodes[*w].data;
                    let x_need = nodes[*x].requires_grad;
                    let w_need = nodes[*w].requires_grad;
                    for r in 0..rows {
                        let row = &xd[r * c..(r + 1) * c];
                        let ms = row.iter().map(|&v| v * v).sum::<f32>() / c as f32;
                        let inv = 1.0 / (ms + eps).sqrt();
                        let mut dot = 0.0f32;
                        for j in 0..c {
                            dot += wd[j] * g[r * c + j] * row[j];
                        }
                        for j in 0..c {
                            let gy = g[r * c + j];
                            if w_need {
                                grads[*w][j] += gy * row[j] * inv;
                            }
                            if x_need {
                                grads[*x][r * c + j] += inv * wd[j] * gy - (inv * inv * inv) * row[j] * dot / c as f32;
                            }
                        }
                    }
                }
                Op::LayerNorm { x, w, b, eps } => {
                    let c = nodes[*w].data.len();
                    let total = nodes[*x].data.len();
                    let rows = total / c;
                    let xd = &nodes[*x].data;
                    let wd = &nodes[*w].data;
                    let x_need = nodes[*x].requires_grad;
                    let w_need = nodes[*w].requires_grad;
                    let b_need = nodes[*b].requires_grad;
                    for r in 0..rows {
                        let row = &xd[r * c..(r + 1) * c];
                        let mean = row.iter().sum::<f32>() / c as f32;
                        let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / c as f32;
                        let inv = 1.0 / (var + eps).sqrt();
                        let mut sum_dxhat = 0.0f32;
                        let mut sum_dxhat_xhat = 0.0f32;
                        for j in 0..c {
                            let gy = g[r * c + j];
                            let xhat = (row[j] - mean) * inv;
                            let dxhat = gy * wd[j];
                            sum_dxhat += dxhat;
                            sum_dxhat_xhat += dxhat * xhat;
                            if w_need {
                                grads[*w][j] += gy * xhat;
                            }
                            if b_need {
                                grads[*b][j] += gy;
                            }
                        }
                        if x_need {
                            for j in 0..c {
                                let xhat = (row[j] - mean) * inv;
                                let dxhat = g[r * c + j] * wd[j];
                                grads[*x][r * c + j] += (inv / c as f32)
                                    * (c as f32 * dxhat - sum_dxhat - xhat * sum_dxhat_xhat);
                            }
                        }
                    }
                }
            }
            grads[idx] = g;
        }
    }
}

impl Default for Tape {
    fn default() -> Self {
        Tape::new()
    }
}

// ---------------------------------------------------------------- optimizer

/// AdamW (weight decay tách rời). Chỉ cập nhật các tham số truyền vào `new`.
pub struct AdamW {
    pub params: Vec<T>,
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub step_count: u32,
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
}

impl AdamW {
    pub fn new(tape: &Tape, params: Vec<T>, lr: f32) -> AdamW {
        let mut m = Vec::with_capacity(params.len());
        let mut v = Vec::with_capacity(params.len());
        for &p in &params {
            let n = tape.data(p).len();
            m.push(vec![0.0f32; n]);
            v.push(vec![0.0f32; n]);
        }
        AdamW { params, lr, beta1: 0.9, beta2: 0.999, eps: 1e-8, weight_decay: 0.01, step_count: 0, m, v }
    }

    pub fn zero_grad(&self, tape: &mut Tape) {
        for &p in &self.params {
            tape.grads[p].fill(0.0);
        }
    }

    /// Một bước cập nhật: `w -= lr * (m̂ / (√v̂ + eps) + wd * w)`.
    pub fn step(&mut self, tape: &mut Tape) {
        self.step_count += 1;
        let (b1, b2, lr, eps, wd) = (self.beta1, self.beta2, self.lr, self.eps, self.weight_decay);
        let bc1 = 1.0 - b1.powi(self.step_count as i32);
        let bc2 = 1.0 - b2.powi(self.step_count as i32);
        for (k, &p) in self.params.iter().enumerate() {
            if tape.grads[p].is_empty() {
                continue;
            }
            let g = &tape.grads[p];
            let w = &mut tape.nodes[p].data;
            let mk = &mut self.m[k];
            let vk = &mut self.v[k];
            for i in 0..w.len() {
                let gi = g[i];
                mk[i] = b1 * mk[i] + (1.0 - b1) * gi;
                vk[i] = b2 * vk[i] + (1.0 - b2) * gi * gi;
                let mhat = mk[i] / bc1;
                let vhat = vk[i] / bc2;
                w[i] -= lr * (mhat / (vhat.sqrt() + eps) + wd * w[i]);
            }
        }
    }
}

// ---------------------------------------------------------------- kiểm tra gradient

/// So gradient giải tích (autograd) với sai phân hữu hạn trung tâm cho mọi phần tử của `inputs`.
///
/// `build` nhận `(tape, &[handle tham số])` và trả về handle loss (1 phần tử).
/// Trả về `Ok(())` nếu mọi gradient lệch dưới `tol * (1 + |giá trị|)`.
pub fn grad_check<F>(inputs: &[(&[usize], Vec<f32>)], build: F, eps: f32, tol: f32) -> Result<(), String>
where
    F: Fn(&mut Tape, &[T]) -> T,
{
    let mut tape = Tape::new();
    let handles: Vec<T> = inputs.iter().map(|(sh, d)| tape.param(sh, d.clone())).collect();
    let loss = build(&mut tape, &handles);
    tape.backward(loss);
    let analytic: Vec<Vec<f32>> = handles.iter().map(|&h| tape.grad(h).to_vec()).collect();

    for (k, (_, data)) in inputs.iter().enumerate() {
        for i in 0..data.len() {
            let mut plus = data.clone();
            plus[i] += eps;
            let mut minus = data.clone();
            minus[i] -= eps;
            let lp = eval_loss(&build, inputs, k, plus);
            let lm = eval_loss(&build, inputs, k, minus);
            let numeric = (lp - lm) / (2.0 * eps);
            let ana = analytic[k][i];
            let diff = (numeric - ana).abs();
            let limit = tol * (1.0 + numeric.abs().max(ana.abs()));
            if diff > limit {
                return Err(format!(
                    "gradient sai tại input[{}][{}]: numeric={} analytic={} (lệch {}, ngưỡng {})",
                    k, i, numeric, ana, diff, limit
                ));
            }
        }
    }
    Ok(())
}

fn eval_loss<F>(build: &F, inputs: &[(&[usize], Vec<f32>)], replace: usize, new_data: Vec<f32>) -> f32
where
    F: Fn(&mut Tape, &[T]) -> T,
{
    let mut tape = Tape::new();
    let handles: Vec<T> = inputs
        .iter()
        .enumerate()
        .map(|(k, (sh, d))| {
            if k == replace {
                tape.leaf(sh, new_data.clone())
            } else {
                tape.leaf(sh, d.clone())
            }
        })
        .collect();
    let loss = build(&mut tape, &handles);
    tape.scalar_value(loss)
}
