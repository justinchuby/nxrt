use super::Weights;

pub(super) type Rows = Vec<Vec<f32>>;

pub(super) fn filter(w: &Weights, name: &str, x: &[Vec<f32>], dilation: usize) -> Rows {
    let taps = w[&format!("{name}.weight")].shape[2];
    filter_strided(w, name, x, dilation, 1, (taps - 1) * dilation / 2)
}

pub(super) fn filter_strided(
    w: &Weights,
    name: &str,
    x: &[Vec<f32>],
    dilation: usize,
    stride: usize,
    padding: usize,
) -> Rows {
    let kernel = &w[&format!("{name}.weight")];
    let bias = &w[&format!("{name}.bias")].values;
    let [out, input, taps]: [usize; 3] = kernel.shape.as_slice().try_into().unwrap();
    let frames = (x.len() + 2 * padding - 1 - (taps - 1) * dilation) / stride + 1;
    (0..frames)
        .map(|t| {
            (0..out)
                .map(|o| {
                    let mut value = bias[o];
                    for c in 0..input {
                        for k in 0..taps {
                            if let Some(frame) = (t * stride + k * dilation)
                                .checked_sub(padding)
                                .and_then(|n| x.get(n))
                            {
                                value += frame[c] * kernel.values[(o * input + c) * taps + k];
                            }
                        }
                    }
                    value
                })
                .collect()
        })
        .collect()
}

pub(super) fn transpose(
    w: &Weights,
    name: &str,
    x: &[Vec<f32>],
    stride: usize,
    padding: usize,
) -> Rows {
    let wgt = &w[&format!("{name}.weight")];
    let bias = &w[&format!("{name}.bias")].values;
    let [input, output, taps]: [usize; 3] = wgt.shape.as_slice().try_into().unwrap();
    let mut y = vec![bias.clone(); (x.len() - 1) * stride + taps - 2 * padding];
    for (t, row) in x.iter().enumerate() {
        for (i, &v) in row.iter().enumerate().take(input) {
            for k in 0..taps {
                if let Some(frame) = (t * stride + k)
                    .checked_sub(padding)
                    .and_then(|n| y.get_mut(n))
                {
                    for (o, sample) in frame.iter_mut().enumerate() {
                        *sample += v * wgt.values[(i * output + o) * taps + k];
                    }
                }
            }
        }
    }
    y
}
