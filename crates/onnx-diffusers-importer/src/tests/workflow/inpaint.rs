use super::sampler::{Request, sampler};
use super::*;

#[test]
fn inpaint_reuses_masked_context_across_steps() -> Result<()> {
    let root = image_snapshot(unet::checkpoint_channels(false, "F32", 9), false, "F32");
    let path = root.path();
    let mut index: Value = read_json(&path.join("model_index.json"), Limits::default())?;
    index["_class_name"] = json!("StableDiffusionInpaintPipeline");
    write(path, "model_index.json", index);
    let DiffusersExport::Program(model) = crate::import_token_pipeline(
        path,
        Arc::new(Admission),
        media_options(NoiseInput::Supplied, 1, 4),
    )?
    else {
        panic!("expected V3")
    };
    let mut engine = sampler(path, *model)?;
    let request = |v: f32, strength: f32| -> Result<_> {
        let source: Vec<_> = (0..180).map(|i| (i % 17) as f32 / 16.).collect();
        Ok(Request::default()
            .with_input("input_ids", Tensor::from_slice_i64(&[1, 7, 2], &[1, 3])?)
            .with_input("noise", Tensor::from_slice_f32(&data(60), &[1, 4, 3, 5])?)
            .with_input(
                "source_image",
                Tensor::from_slice_f32(&source, &[1, 3, 6, 10])?,
            )
            .with_input("mask", Tensor::from_slice_f32(&[v; 60], &[1, 1, 6, 10])?)
            .with_input("strength", Tensor::from_slice_f32(&[strength], &[])?))
    };
    let mut run = |v, strength| -> Result<_> {
        let out = engine.run(request(v, strength)?)?;
        let counts = engine.component_invocations();
        assert_eq!(counts["encoder"], if strength == 1. { 1 } else { 2 });
        assert_eq!(counts["inpaint_mask"], 1);
        assert_eq!(counts["unet"], if strength == 1. { 4 } else { 2 });
        let image = out;
        assert_eq!(image.shape(), [1, 3, 6, 10]);
        Ok(image.to_vec_f32()?)
    };
    let all = run(1., 1.)?;
    assert_eq!(all, run(0.5, 1.)?);
    assert_ne!(all, run(0.49, 1.)?);
    assert_ne!(all, run(1., 0.5)?);
    Ok(())
}

#[test]
fn inpaint_xl_uses_prompt_and_runtime_geometry() -> Result<()> {
    let root = image_snapshot(unet::checkpoint_channels(true, "F32", 9), true, "F32");
    let path = root.path();
    let mut index: Value = read_json(&path.join("model_index.json"), Limits::default())?;
    index["_class_name"] = json!("StableDiffusionXLInpaintPipeline");
    write(path, "model_index.json", index);
    write_clip_tokenizers(path)?;
    let mut options = media_options(NoiseInput::Supplied, 1, 4);
    options.max_output_pixels = 120;
    let DiffusersExport::Program(model) =
        crate::import_diffusers(path, Arc::new(Admission), options)?
    else {
        panic!("expected V3")
    };
    let mut engine = sampler(path, *model)?;
    let request = |batch: usize, rows: usize| -> Result<_> {
        let b = batch as i64;
        Ok(Request::text("ab".into())
            .with_input(
                "noise",
                Tensor::from_slice_f32(&data(batch * 60), &[b, 4, 5, 3])?,
            )
            .with_input(
                "source_image",
                Tensor::from_slice_f32(&data(batch * 180), &[b, 3, 10, 6])?,
            )
            .with_input(
                "mask",
                Tensor::from_slice_f32(&vec![1.; batch * rows * 6], &[b, 1, rows as i64, 6])?,
            ))
    };
    assert!(engine.run(request(1, 1)?).is_err());
    let out = engine.run(request(2, 10)?)?;
    assert_eq!(out.shape(), [2, 3, 10, 6]);
    assert_eq!(engine.component_invocations()["unet"], 3);
    let req = request(1, 10)?
        .with_input("strength", Tensor::from_slice_f32(&[1.], &[])?)
        .with_input("steps", Tensor::from_slice_i64(&[2], &[])?);
    engine.run(req)?;
    assert_eq!(engine.component_invocations()["unet"], 2);
    assert_eq!(engine.component_invocations()["encoder"], 1);
    Ok(())
}
