//! Opt-in CPU parity test for a physical forecast checkpoint.
use super::{ModelFormat, WeightExport, mapping_budget};
use anyhow::{Context, Result};
use nxrt_engine::application::{ApplicationModel, Argument, Fields, TensorEntry};
use nxrt_metadata::{application::Transform, schema::FieldSource};
use nxrt_session::Tensor;
use onnx_transformers_importer::{CheckpointExport, ExportTarget, import_for_export};
use std::{fs, path::Path};

fn predict(model: &mut ApplicationModel, final_only: bool) -> Result<Fields> {
    let description: serde_json::Value = serde_json::from_str(&model.describe_json()?)?;
    let Transform::RegularGrid(g) = serde_json::from_value(description["transform"].clone())?;
    let mut state = Fields::new();
    for f in g.inputs.iter().filter(|f| !f.source.forcing()) {
        let mut shape = if f.source == FieldSource::History {
            vec![1, g.history]
        } else {
            vec![]
        };
        if f.scale.len() > 1 {
            shape.push(f.scale.len());
        }
        shape.extend([g.height, g.width]);
        let data: Vec<_> = (0..shape.iter().product::<usize>())
            .map(|i| {
                let plane = i / (g.height * g.width);
                let level = plane % f.scale.len();
                f.mean[level] + 0.01 * f.scale[level] * ((plane / f.scale.len() + i % 7) as f32)
            })
            .collect();
        state.insert(f.name.clone(), Tensor::from_f32(&shape, &data)?);
    }
    let mut args = nxrt_engine::application::Inputs::from([
        ("state".into(), Argument::Fields(state)),
        (
            "seconds_since_epoch".into(),
            Argument::Tensor(Tensor::from_i64(&[1], &[1728280800])?),
        ),
        ("steps".into(), Argument::Count(2)),
        ("members".into(), Argument::Count(2)),
        ("seed".into(), Argument::Count(23)),
    ]);
    if final_only {
        args.insert(
            "outputs".into(),
            Argument::Names(vec!["temperature".into(), "2m_temperature".into()]),
        );
        args.insert("last_only".into(), Argument::Flag(true));
    }
    let out = model.run(args)?;
    assert_eq!(out.len(), if final_only { 2 } else { g.targets.len() });
    for (name, t) in &out {
        assert_eq!(&t.shape[..3], &[if final_only { 1 } else { 2 }, 1, 2]);
        let data = t.to_vec_f32();
        assert!(data.iter().all(|v| v.is_finite()), "{name}");
    }
    Ok(out)
}

#[test]
#[ignore = "supply NXRT_GRID_SOURCE with the pinned WeatherNext2 Mini checkpoint"]
fn physical_grid_direct_and_moved() -> Result<()> {
    const REOPEN: &str = "NXRT_GRID_TEST_REOPEN";
    if let Some(root) = std::env::var_os(REOPEN) {
        let root = Path::new(&root);
        let package = root.join("moved.nxrtpackage");
        let raw = ApplicationModel::open_tensors(
            &package,
            Default::default(),
            TensorEntry::Program("step".into()),
        )?;
        assert_eq!(raw.io().inputs.len(), 3);
        assert!(raw.io().outputs.contains_key("prediction"));
        drop(raw);
        let mut app = ApplicationModel::open(&package, Default::default())?;
        assert_eq!(
            app.describe_json()?,
            fs::read_to_string(root.join("description"))?
        );
        let out = predict(&mut app, true)?;
        for name in ["temperature", "2m_temperature"] {
            let values = out[name].to_vec_f32();
            let expected = fs::read(root.join(name))?;
            assert_eq!(expected.len(), values.len() * 4);
            assert!(
                values
                    .iter()
                    .zip(expected.chunks_exact(4))
                    .all(|(a, b)| a.to_le_bytes() == b),
                "{name}"
            );
        }
        return Ok(());
    }
    let source = std::env::var_os("NXRT_GRID_SOURCE").context("supply NXRT_GRID_SOURCE")?;
    let folder = tempfile::tempdir()?;
    let root = folder.path();
    let file = root.join("direct.nxrtpackage");
    let CheckpointExport::Programs(product) = import_for_export(
        Path::new(&source),
        mapping_budget(),
        ExportTarget::Package("step.onnx"),
    )?
    else {
        anyhow::bail!("supply a regular-grid checkpoint with a public step")
    };
    let mut app = ApplicationModel::from_product(&product, Default::default(), None)?;
    nxrt_model_io::program::write(&product, &file, ModelFormat::Binary, WeightExport::External)?;
    drop(product);
    fs::rename(file, root.join("moved.nxrtpackage"))?;
    fs::write(root.join("description"), app.describe_json()?)?;
    let out = predict(&mut app, false)?;
    eprintln!("direct forecast: {} fields", out.len());
    for name in ["temperature", "2m_temperature"] {
        let data = out[name].to_vec_f32();
        let last = &data[data.len() / 2..];
        assert!(
            last[..last.len() / 2] != last[last.len() / 2..],
            "{name}: members should differ"
        );
        fs::write(
            root.join(name),
            last.iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>(),
        )?;
    }
    drop(out);
    drop(app);
    let status = std::process::Command::new(std::env::current_exe()?)
        .arg("physical_grid_direct_and_moved")
        .arg("--ignored")
        .arg("--nocapture")
        .env_remove("NXRT_GRID_SOURCE")
        .env(REOPEN, root)
        .current_dir(root)
        .status()?;
    anyhow::ensure!(status.success(), "fresh process forecast failed: {status}");
    Ok(())
}
