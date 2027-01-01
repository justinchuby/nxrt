use super::*;

#[test]
fn qwen35_prepared_native_engine_zero_conv_and_mixed_state_commit_reset_retry() {
    use sha2::{Digest, Sha256};
    for (moe, merged, fused_experts, kernel, producer_sha) in [
        (
            false,
            true,
            false,
            3,
            "a81de5fbd706411996bbf75efd84e1bba7547e64757d9c09a6822a2a2e9e7a27",
        ),
        (
            false,
            false,
            false,
            3,
            "1617edc91c7f1d962bb448cd209f24f9bf4f35b4449f80143e581805d73957f4",
        ),
        (
            true,
            true,
            true,
            3,
            "7ffd68d54d8af4c98b910b3d2bd0fa101f5a42f955d8477445f7c6c57dc94753",
        ),
        (
            true,
            false,
            false,
            3,
            "b0e8826f721f5670b6aa91c902ebe045c2f347bf7ada060d571e094715bd2214",
        ),
        (
            false,
            true,
            false,
            1,
            "c5363e24263a02cec304ec86c16a41278b4f949a2398fac0f4942ebb8bf4f46d",
        ),
    ] {
        let fixture =
            hybrid_engine_source::Fixture::with_kernel(moe, merged, fused_experts, kernel);
        let original = fixture.bytes();
        let actual_sha = Sha256::digest(&original)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        assert_eq!(
            actual_sha, producer_sha,
            "default producer bytes must preserve actual R96 original-source evidence"
        );
        check_prepared_hybrid_native_engine(fixture);
    }
}

#[test]
fn qwen3next_prepared_native_engine_grouped_source_zero_conv_commit_reset_retry() {
    for (legacy, fused_experts, kernel) in [(true, false, 3), (false, true, 3), (true, true, 1)] {
        let fixture = hybrid_engine_source::Fixture::qwen3next(legacy, fused_experts, kernel);
        check_prepared_hybrid_native_engine(fixture);
    }
}

#[test]
fn paired_omni_vision_and_audio_mmproj_orchestrates_all_four_modality_combinations()
-> anyhow::Result<()> {
    fn gguf_str(s: &str) -> Vec<u8> {
        let mut out = (s.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(s.as_bytes());
        out
    }
    fn gguf_f32_arr(vals: &[f32]) -> Vec<u8> {
        let mut raw = Vec::with_capacity(12 + vals.len() * 4);
        raw.extend(6u32.to_le_bytes());
        raw.extend((vals.len() as u64).to_le_bytes());
        for v in vals {
            raw.extend(v.to_le_bytes());
        }
        raw
    }
    fn make_f32(count: usize, seed: u32, scale: f32) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(count * 4);
        let mut state = seed.wrapping_mul(0x9E37_79B9).wrapping_add(13);
        for _ in 0..count {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let v = (((state >> 8) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0) * scale;
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        bytes
    }
    fn make_ones(count: usize) -> Vec<u8> {
        (0..count).flat_map(|_| 1.0f32.to_le_bytes()).collect()
    }
    fn make_zeros(count: usize) -> Vec<u8> {
        vec![0u8; count * 4]
    }
    fn pack_gguf(
        facts: &[(String, u32, Vec<u8>)],
        tensors: &[(String, Vec<u64>, Vec<u8>)],
    ) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend((tensors.len() as u64).to_le_bytes());
        out.extend((facts.len() as u64).to_le_bytes());
        for (k, ty, v) in facts {
            out.extend(gguf_str(k));
            out.extend(ty.to_le_bytes());
            out.extend(v);
        }
        let mut payload = Vec::new();
        for (name, dims, data) in tensors {
            payload.resize(payload.len().next_multiple_of(32), 0);
            out.extend(gguf_str(name));
            out.extend((dims.len() as u32).to_le_bytes());
            for d in dims.iter().rev() {
                out.extend(d.to_le_bytes());
            }
            out.extend(0u32.to_le_bytes()); // F32
            out.extend((payload.len() as u64).to_le_bytes());
            payload.extend_from_slice(data);
        }
        out.resize(out.len().next_multiple_of(32), 0);
        out.extend(payload);
        out
    }

    let build_mmproj = |with_vision: bool, with_audio: bool| -> Vec<u8> {
        let (h, ff, proj, n_mel) = (4usize, 8usize, 4usize, 16usize);
        let mut facts: Vec<(String, u32, Vec<u8>)> = vec![
            ("general.architecture".into(), 8, gguf_str("clip")),
            ("general.name".into(), 8, gguf_str("tiny-omni-mmproj")),
            (
                "clip.has_vision_encoder".into(),
                7,
                vec![u8::from(with_vision)],
            ),
            (
                "clip.has_audio_encoder".into(),
                7,
                vec![u8::from(with_audio)],
            ),
        ];
        let mut tensors: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::new();
        if with_vision {
            facts.extend([
                ("clip.vision.projector_type".into(), 8, gguf_str("gemma3")),
                (
                    "clip.vision.image_size".into(),
                    4,
                    4u32.to_le_bytes().to_vec(),
                ),
                (
                    "clip.vision.patch_size".into(),
                    4,
                    2u32.to_le_bytes().to_vec(),
                ),
                (
                    "clip.vision.embedding_length".into(),
                    4,
                    (h as u32).to_le_bytes().to_vec(),
                ),
                (
                    "clip.vision.feed_forward_length".into(),
                    4,
                    (ff as u32).to_le_bytes().to_vec(),
                ),
                (
                    "clip.vision.projection_dim".into(),
                    4,
                    (proj as u32).to_le_bytes().to_vec(),
                ),
                (
                    "clip.vision.attention.head_count".into(),
                    4,
                    2u32.to_le_bytes().to_vec(),
                ),
                (
                    "clip.vision.block_count".into(),
                    4,
                    1u32.to_le_bytes().to_vec(),
                ),
                (
                    "clip.vision.spatial_merge_size".into(),
                    4,
                    2u32.to_le_bytes().to_vec(),
                ),
                (
                    "clip.vision.attention.layer_norm_epsilon".into(),
                    6,
                    1e-6f32.to_le_bytes().to_vec(),
                ),
                (
                    "clip.vision.image_mean".into(),
                    9,
                    gguf_f32_arr(&[0.5, 0.5, 0.5]),
                ),
                (
                    "clip.vision.image_std".into(),
                    9,
                    gguf_f32_arr(&[0.5, 0.5, 0.5]),
                ),
            ]);
            tensors.extend([
                (
                    "v.patch_embd.weight".into(),
                    vec![h as u64, 3, 2, 2],
                    make_f32(h * 12, 1, 0.1),
                ),
                (
                    "v.position_embd.weight".into(),
                    vec![4, h as u64],
                    make_f32(4 * h, 2, 0.02),
                ),
                ("v.blk.0.ln1.weight".into(), vec![h as u64], make_ones(h)),
                ("v.blk.0.ln1.bias".into(), vec![h as u64], make_zeros(h)),
                (
                    "v.blk.0.attn_q.weight".into(),
                    vec![h as u64, h as u64],
                    make_f32(h * h, 3, 0.1),
                ),
                (
                    "v.blk.0.attn_k.weight".into(),
                    vec![h as u64, h as u64],
                    make_f32(h * h, 4, 0.1),
                ),
                (
                    "v.blk.0.attn_v.weight".into(),
                    vec![h as u64, h as u64],
                    make_f32(h * h, 5, 0.1),
                ),
                (
                    "v.blk.0.attn_out.weight".into(),
                    vec![h as u64, h as u64],
                    make_f32(h * h, 6, 0.1),
                ),
                ("v.blk.0.ln2.weight".into(), vec![h as u64], make_ones(h)),
                ("v.blk.0.ln2.bias".into(), vec![h as u64], make_zeros(h)),
                (
                    "v.blk.0.ffn_up.weight".into(),
                    vec![ff as u64, h as u64],
                    make_f32(ff * h, 7, 0.1),
                ),
                (
                    "v.blk.0.ffn_down.weight".into(),
                    vec![h as u64, ff as u64],
                    make_f32(h * ff, 8, 0.1),
                ),
                (
                    "mm.soft_emb_norm.weight".into(),
                    vec![h as u64],
                    make_ones(h),
                ),
                (
                    "mm.input_projection.weight".into(),
                    vec![proj as u64, h as u64],
                    make_f32(proj * h, 9, 0.1),
                ),
            ]);
        }
        if with_audio {
            facts.extend([
                // This fixture uses the Whisper conv1d.0/1 stem without Qwen2A pooling.
                ("clip.audio.projector_type".into(), 8, gguf_str("whisper")),
                (
                    "clip.audio.num_mel_bins".into(),
                    4,
                    (n_mel as u32).to_le_bytes().to_vec(),
                ),
                (
                    "clip.audio.sample_rate".into(),
                    4,
                    16000u32.to_le_bytes().to_vec(),
                ),
                ("clip.audio.n_fft".into(), 4, 400u32.to_le_bytes().to_vec()),
                (
                    "clip.audio.hop_length".into(),
                    4,
                    160u32.to_le_bytes().to_vec(),
                ),
                (
                    "clip.audio.embedding_length".into(),
                    4,
                    (h as u32).to_le_bytes().to_vec(),
                ),
                (
                    "clip.audio.attention.head_count".into(),
                    4,
                    2u32.to_le_bytes().to_vec(),
                ),
                (
                    "clip.audio.block_count".into(),
                    4,
                    1u32.to_le_bytes().to_vec(),
                ),
                (
                    "clip.audio.projection_dim".into(),
                    4,
                    (proj as u32).to_le_bytes().to_vec(),
                ),
            ]);
            tensors.extend([
                (
                    "a.conv1d.0.weight".into(),
                    vec![h as u64, n_mel as u64, 3],
                    make_f32(h * n_mel * 3, 11, 0.1),
                ),
                ("a.conv1d.0.bias".into(), vec![h as u64], make_zeros(h)),
                (
                    "a.conv1d.1.weight".into(),
                    vec![h as u64, h as u64, 3],
                    make_f32(h * h * 3, 12, 0.1),
                ),
                ("a.conv1d.1.bias".into(), vec![h as u64], make_zeros(h)),
                (
                    "a.position_embd.weight".into(),
                    vec![128, h as u64],
                    make_f32(128 * h, 13, 0.02),
                ),
                ("a.blk.0.ln1.weight".into(), vec![h as u64], make_ones(h)),
                ("a.blk.0.ln1.bias".into(), vec![h as u64], make_zeros(h)),
                (
                    "a.blk.0.attn_q.weight".into(),
                    vec![h as u64, h as u64],
                    make_f32(h * h, 14, 0.1),
                ),
                (
                    "a.blk.0.attn_k.weight".into(),
                    vec![h as u64, h as u64],
                    make_f32(h * h, 15, 0.1),
                ),
                (
                    "a.blk.0.attn_v.weight".into(),
                    vec![h as u64, h as u64],
                    make_f32(h * h, 16, 0.1),
                ),
                (
                    "a.blk.0.attn_out.weight".into(),
                    vec![h as u64, h as u64],
                    make_f32(h * h, 17, 0.1),
                ),
                ("a.blk.0.ln2.weight".into(), vec![h as u64], make_ones(h)),
                ("a.blk.0.ln2.bias".into(), vec![h as u64], make_zeros(h)),
                (
                    "a.blk.0.ffn_up.weight".into(),
                    vec![ff as u64, h as u64],
                    make_f32(ff * h, 18, 0.1),
                ),
                (
                    "a.blk.0.ffn_down.weight".into(),
                    vec![h as u64, ff as u64],
                    make_f32(h * ff, 19, 0.1),
                ),
                (
                    "mm.a.fc.weight".into(),
                    vec![proj as u64, h as u64],
                    make_f32(proj * h, 20, 0.1),
                ),
                ("mm.a.fc.bias".into(), vec![proj as u64], make_zeros(proj)),
            ]);
        }
        pack_gguf(&facts, &tensors)
    };

    let image =
        include_bytes!("../../../../nxrt-preprocess/tests/fixtures/clip_pillow/wide_odd.png");
    let samples: Vec<f32> = (0..1600).map(|i| (i as f32 * 0.05).sin() * 0.25).collect();
    let wav = nxrt_preprocess::audio::encode_wav_f32(&samples, 16_000, 1)?;
    let gen_opts = crate::GenerateOptions {
        max_new_tokens: 2,
        greedy: true,
        stop_on_eos: false,
        ..Default::default()
    };

    // 1. Combined Vision+Audio (`MmprojFrontend::VisionAndAudio`) orchestrating ALL 4 combinations!
    let root = tempfile::tempdir()?;
    let dec_path = root.path().join("decoder.gguf");
    let omni_path = root.path().join("omni_mmproj.gguf");
    std::fs::write(
        &dec_path,
        oracle::Fixture::new(4, vec![4, 4]).bare_container_with_context(64),
    )?;
    std::fs::write(&omni_path, build_mmproj(true, true))?;
    let mut policy = config();
    policy.mmproj = Some(GgufSourceSelection::Discover(omni_path));
    let prepared =
        Engine::prepare_model_source(&dec_path, &policy, None, ModelLoadControl::uncancelled())?;
    let mut engine = Engine::from_prepared(prepared, policy)?;

    // (a) Text-only turn: skips both vision and audio branches cleanly
    let text_req = crate::PipelineGenerateRequest::new(crate::GenerateRequest {
        prompt: crate::GeneratePrompt::Text("a b".into()),
        options: gen_opts.clone(),
    });
    let r_text = engine.generate_with_pipeline_request(text_req)?;
    assert_eq!(r_text.token_ids.len(), 2);

    // (b) Image-only turn: runs vision, skips audio
    let img_req = engine.image_request("a ", " b", image, gen_opts.clone())?;
    let r_img = engine.generate_with_pipeline_request(img_req)?;
    assert_eq!(r_img.token_ids.len(), 2);

    // (c) Audio-only turn: runs audio, skips vision
    let aud_req = engine.audio_request("a ", " b", &wav, gen_opts.clone())?;
    let r_aud = engine.generate_with_pipeline_request(aud_req)?;
    assert_eq!(r_aud.token_ids.len(), 2);

    // (d) Combined Vision + Audio turn: runs BOTH vision and audio once in setup and splices both!
    let both_req = engine.multimodal_request("a ", " ", " b", image, &wav, gen_opts.clone())?;
    let r_both = engine.generate_with_pipeline_request(both_req)?;
    assert_eq!(r_both.token_ids.len(), 2);

    // 2. Standalone Audio-only (`MmprojFrontend::Audio`) companion without vision!
    let aud_only_path = root.path().join("audio_mmproj.gguf");
    std::fs::write(&aud_only_path, build_mmproj(false, true))?;
    let mut aud_policy = config();
    aud_policy.mmproj = Some(GgufSourceSelection::Discover(aud_only_path));
    let aud_prepared = Engine::prepare_model_source(
        &dec_path,
        &aud_policy,
        None,
        ModelLoadControl::uncancelled(),
    )?;
    let mut aud_engine = Engine::from_prepared(aud_prepared, aud_policy)?;
    let r_aud_only = aud_engine
        .generate_with_pipeline_request(aud_engine.audio_request("a ", " b", &wav, gen_opts)?)?;
    assert_eq!(r_aud_only.token_ids.len(), 2);
    Ok(())
}
