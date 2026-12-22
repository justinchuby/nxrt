pub(crate) fn power_of_two_slopes(heads: usize) -> impl Iterator<Item = f32> {
    let power = 1usize << heads.ilog2();
    let base = (-8. / power as f64).exp2() as f32;
    let extra_base = (-4. / power as f64).exp2() as f32;
    (1..=power)
        .map(move |p| base.powf(p as f32))
        .chain((0..heads - power).map(move |p| extra_base.powf((p * 2 + 1) as f32)))
}
