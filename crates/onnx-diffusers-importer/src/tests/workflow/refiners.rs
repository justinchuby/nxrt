use super::distinct_weights;
pub(super) type TensorWriter<'a> = dyn FnMut(&str, &[usize]) + 'a;
pub(super) fn attention(t: &mut TensorWriter<'_>, name: &str, kv: usize) {
    for (k, w) in [("to_q", 24), ("to_k", kv), ("to_v", kv), ("to_out.0", 24)] {
        t(&format!("{name}.{k}.weight"), &[24, w]);
    }
    for k in ["q", "k"] {
        t(&format!("{name}.norm_{k}.weight"), &[8]);
    }
}
pub(super) fn ff(t: &mut TensorWriter<'_>, name: &str) {
    for (k, shape) in [(1, [64, 24]), (2, [24, 64]), (3, [64, 24])] {
        t(&format!("{name}.w{k}.weight"), &shape);
    }
}
pub(super) fn linear(t: &mut TensorWriter<'_>, name: &str, i: usize, o: usize) {
    t(&format!("{name}.weight"), &[o, i]);
    t(&format!("{name}.bias"), &[o]);
}
pub(super) fn block(t: &mut TensorWriter<'_>, n: &str, modulated: bool) {
    attention(t, &format!("{n}.attention"), 24);
    ff(t, &format!("{n}.feed_forward"));
    for k in [
        "attention_norm1",
        "attention_norm2",
        "ffn_norm1",
        "ffn_norm2",
    ] {
        t(&format!("{n}.{k}.weight"), &[24]);
    }
    if modulated {
        linear(t, &format!("{n}.adaLN_modulation.0"), 24, 96);
    }
}
pub(super) fn sample_weights(name: &str, n: usize) -> Vec<f32> {
    let mut w = distinct_weights(name, n);
    if name.starts_with("t_embedder") {
        for x in &mut w {
            *x *= 0.125;
        }
    }
    w
}
