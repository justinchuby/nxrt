use super::*;
use crate::{GenerateOptions, GeneratePrompt, GenerateRequest};
use nxrt_metadata::BatchLayout;

fn request(configure: impl FnOnce(&mut GenerateOptions)) -> GenerateRequest {
    let mut request = GenerateRequest::new("hello");
    configure(&mut request.options);
    request
}

#[test]
fn greedy_requests_bind_argmax_forcing_sampler_parameters() {
    // The runtime's own defaults leave truncation disabled, so a greedy
    // request must not be forwarded verbatim to a graph sampler.
    let options = GenerateOptions::default();
    assert!(options.greedy, "runtime default is greedy");
    assert_eq!(options.top_k, 0, "top_k default disables truncation");
    assert_eq!(options.temperature, 1.0, "temperature default is neutral");

    let sampling = effective_sampling(&request(|options| {
        options.greedy = true;
        options.temperature = 0.7;
        options.top_k = 64;
        options.top_p = 0.9;
        options.min_p = 0.05;
    }));

    assert_eq!(sampling.temperature, 0.0);
    assert_eq!(sampling.top_k, 1);
    assert_eq!(sampling.top_p, 1.0);
    assert_eq!(sampling.min_p, 0.0);
}

#[test]
fn sampling_requests_bind_caller_parameters_unchanged() {
    let sampling = effective_sampling(&request(|options| {
        options.greedy = false;
        options.temperature = 0.7;
        options.top_k = 64;
        options.top_p = 0.9;
        options.min_p = 0.05;
    }));

    assert_eq!(sampling.temperature, 0.7);
    assert_eq!(sampling.top_k, 64);
    assert_eq!(sampling.top_p, 0.9);
    assert_eq!(sampling.min_p, 0.05);
}

#[test]
fn deferred_prompt_carry_reads_the_verified_prefix_once_after_a_yield() -> anyhow::Result<()> {
    use crate::generation_payload::history::HistoryPrompt;
    let scope = crate::ProcessorAllocationScope::standalone(4096);
    let mut base = HistoryPrompt::copy(&scope, &[&[2, 3, 4, 5]], Some(32))?;
    let staged = HistoryPrompt::stage(&mut base, &scope, &[6, 7], Some(32))?;
    let contract = TensorContract {
        dtype: "int64".to_string(),
        shape: vec![TensorDimension::Any; 2],
        optional: false,
        batch_layout: BatchLayout::default(),
        padding: Vec::new(),
    };
    WORKFLOW_PROMPT_IDS.set(0);
    let input = workflow_request_value(
        &RuntimeInputRole::PromptTokens,
        RequestView {
            prompt: PromptView::TokenIds(DecoderPrompt::History(&staged)),
            options: &GenerateOptions::default(),
        },
        &contract,
    )?
    .unwrap();
    let carry = clone_value(&input)?;
    assert_eq!(carry.shape(), &[1, 6]);
    let reader = staged.reader();
    reader.release();
    let mut published = staged.finish(&mut base, &scope, &[8])?;
    assert_eq!(base.as_ptr(), published.as_ptr());
    published.truncate(6);
    reader.resume(&published);
    assert_eq!(WORKFLOW_PROMPT_IDS.get(), 0);
    assert_eq!(carry.to_vec_i64()?, [2, 3, 4, 5, 6, 7]);
    reader.release();
    assert_eq!(input.to_vec_i64()?, [2, 3, 4, 5, 6, 7]);
    assert_eq!(WORKFLOW_PROMPT_IDS.get(), 6);
    Ok(())
}

#[test]
fn multi_row_prompt_tokens_bind_as_rank_two() {
    let mut request = request(|_| {});
    request.prompt = GeneratePrompt::TokenRows(vec![vec![1, 2, 3], vec![4, 5, 6]]);
    let contract = TensorContract {
        dtype: "int64".to_string(),
        shape: vec![TensorDimension::Any; 2],
        optional: false,
        batch_layout: BatchLayout::default(),
        padding: Vec::new(),
    };

    let value = workflow_request_value(&RuntimeInputRole::PromptTokens, &request, &contract)
        .expect("prompt binding")
        .expect("prompt value");
    assert_eq!(value.shape(), &[2, 3]);
    assert_eq!(
        value.to_vec_i64().expect("prompt rows"),
        vec![1, 2, 3, 4, 5, 6]
    );
}

#[test]
fn multi_row_prompt_tokens_require_equal_lengths() {
    let mut request = request(|_| {});
    request.prompt = GeneratePrompt::TokenRows(vec![vec![1, 2], vec![3]]);
    let contract = TensorContract {
        dtype: "int64".to_string(),
        shape: vec![TensorDimension::Any; 2],
        optional: false,
        batch_layout: BatchLayout::default(),
        padding: Vec::new(),
    };

    let error = match workflow_request_value(&RuntimeInputRole::PromptTokens, &request, &contract) {
        Ok(_) => panic!("ragged rows must fail"),
        Err(error) => error,
    };
    let message = error.to_string();
    assert!(message.contains("equal lengths"), "{message}");
    assert!(message.contains("padding.valid_lengths"), "{message}");
}

#[test]
fn eos_roles_materialize_one_effective_set_for_policy_graphs() {
    let mut request = request(|options| {
        options.eos_token_ids = vec![2, 3];
    });
    request.prompt = GeneratePrompt::TokenRows(vec![vec![1], vec![4]]);
    let rank_two = TensorContract {
        dtype: "int64".to_string(),
        shape: vec![TensorDimension::Any; 2],
        optional: false,
        batch_layout: BatchLayout::default(),
        padding: Vec::new(),
    };
    let ids = workflow_request_value(&RuntimeInputRole::EosTokenIds, &request, &rank_two)
        .expect("EOS binding")
        .expect("EOS ids");
    assert_eq!(ids.shape(), &[2, 2]);
    assert_eq!(ids.to_vec_i64().expect("EOS rows"), [2, 3, 2, 3]);

    let lengths_contract = TensorContract {
        shape: vec![TensorDimension::Any],
        ..rank_two.clone()
    };
    let lengths = workflow_request_value(
        &RuntimeInputRole::EosTokenLengths,
        &request,
        &lengths_contract,
    )
    .expect("EOS-length binding")
    .expect("EOS lengths");
    assert_eq!(lengths.to_vec_i64().expect("EOS lengths"), [2, 2]);

    request.options.stop_on_eos = false;
    let lengths = workflow_request_value(
        &RuntimeInputRole::EosTokenLengths,
        &request,
        &lengths_contract,
    )
    .expect("disabled EOS binding")
    .expect("disabled EOS lengths");
    assert_eq!(lengths.to_vec_i64().expect("EOS lengths"), [0, 0]);

    let rank_one = TensorContract {
        shape: vec![TensorDimension::Any],
        ..rank_two
    };
    let ids = workflow_request_value(&RuntimeInputRole::EosTokenIds, &request, &rank_one)
        .expect("shared EOS binding")
        .expect("shared EOS ids");
    assert_eq!(ids.shape(), &[2]);
    assert_eq!(ids.to_vec_i64().expect("EOS ids"), [2, 3]);
}

#[test]
fn greedy_sampling_roles_resolve_to_argmax_forcing_values() {
    let request = request(|options| {
        options.greedy = true;
        options.top_k = 0;
    });
    let contract = TensorContract {
        dtype: "int64".to_string(),
        shape: vec![TensorDimension::Fixed(1)],
        optional: false,
        batch_layout: BatchLayout::default(),
        padding: Vec::new(),
    };

    let top_k = workflow_request_value(&RuntimeInputRole::SamplingTopK, &request, &contract)
        .expect("top_k binding")
        .expect("top_k value");
    assert_eq!(top_k.to_vec_i64().expect("i64 rows"), vec![1]);

    let temperature =
        workflow_request_value(&RuntimeInputRole::SamplingTemperature, &request, &contract)
            .expect("temperature binding")
            .expect("temperature value");
    assert_eq!(temperature.to_vec_f32().expect("f32 rows"), vec![0.0]);
}
