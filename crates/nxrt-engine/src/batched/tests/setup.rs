use super::*;

#[test]
fn per_row_sampling_is_seedable_and_independent() {
    let options = GenerateOptions {
        greedy: false,
        ..Default::default()
    };
    let sequence = |row| {
        let mut rng = SamplingRng::for_row(Some(99), row);
        (0..32)
            .map(|_| sample_categorical(&[0.0, 0.0, 0.0], rng.value_for(&options)))
            .collect::<Vec<_>>()
    };

    assert_eq!(sequence(0), sequence(0));
    assert_eq!(sequence(1), sequence(1));
    assert_eq!(sequence(0), sequence(1));
}

#[test]
fn batch_one_sampling_matches_the_independent_sequence() {
    let options = GenerateOptions {
        greedy: false,
        temperature: 0.8,
        seed: Some(17),
        ..Default::default()
    };
    let mut batched_rng = SamplingRng::for_row(options.seed, 0);
    let batched = (0..16)
        .map(|_| sample_categorical(&[0.0, 1.0, 2.0], batched_rng.value_for(&options)))
        .collect::<Vec<_>>();
    let mut independent_rng = SamplingRng::for_row(options.seed, 0);
    let independent = (0..16)
        .map(|_| sample_categorical(&[0.0, 1.0, 2.0], independent_rng.value_for(&options)))
        .collect::<Vec<_>>();
    assert_eq!(batched, independent);
}

#[test]
fn heterogeneous_batch_sampling_matches_independent_active_row_runs() {
    let options = [
        GenerateOptions {
            greedy: false,
            temperature: 0.7,
            seed: Some(11),
            ..Default::default()
        },
        GenerateOptions {
            greedy: true,
            seed: Some(22),
            ..Default::default()
        },
        GenerateOptions {
            greedy: false,
            temperature: 1.3,
            seed: Some(33),
            ..Default::default()
        },
    ];
    let active_steps = [
        [true, true, true],
        [true, false, true],
        [false, false, true],
        [true, false, true],
    ];
    let logits = [[0.0, 1.0, 2.0], [3.0, 2.0, 1.0], [0.5, 0.5, 0.5]];

    let mut batched_rng = options
        .iter()
        .enumerate()
        .map(|(row, options)| SamplingRng::for_row(options.seed, row))
        .collect::<Vec<_>>();
    let mut batched = vec![Vec::new(); options.len()];
    for active in active_steps {
        for row in 0..options.len() {
            if active[row] {
                let rng = batched_rng[row].value_for(&options[row]);
                batched[row].push(sample_categorical(&logits[row], rng));
            }
        }
    }

    for row in 0..options.len() {
        let mut rng = SamplingRng::new(options[row].seed);
        let expected = active_steps
            .iter()
            .filter(|active| active[row])
            .map(|_| sample_categorical(&logits[row], rng.value_for(&options[row])))
            .collect::<Vec<_>>();
        assert_eq!(batched[row], expected);
    }
    assert_eq!(batched[1], vec![0]);
}

#[test]
fn row_assignment_failure_is_reported_for_the_submitted_handle() {
    let tokenizer = test_tokenizer();
    let mut manager = ContinuousBatchManager::new(
        Box::new(RejectAssignDecode),
        &tokenizer,
        crate::engine::EndTokenPolicy::new(Vec::new(), None).unwrap(),
        None,
        None,
        1,
        batch_runtime(),
        crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
    )
    .unwrap();
    let handle = manager
        .submit(GenerateRequest::new(GeneratePrompt::TokenIds(vec![1])))
        .unwrap();

    assert!(manager.poll_admissions().is_empty());
    manager.step().unwrap();
    let admissions = manager.poll_admissions();
    assert_eq!(admissions.len(), 1);
    match &admissions[0] {
        ContinuousBatchAdmission::Rejected {
            handle: rejected,
            error,
        } => {
            assert_eq!(*rejected, handle);
            assert!(
                error
                    .to_string()
                    .contains("deliberate row assignment failure")
            );
        }
        ContinuousBatchAdmission::Assigned { .. } => panic!("failed row was acknowledged"),
    }
    assert!(!manager.has_pending_work());
}

#[test]
fn successful_row_admission_is_observable_before_backend_generation() {
    let tokenizer = test_tokenizer();
    let mut manager = ContinuousBatchManager::new(
        Box::new(AcceptAssignDecode),
        &tokenizer,
        crate::engine::EndTokenPolicy::new(Vec::new(), None).unwrap(),
        None,
        None,
        1,
        batch_runtime(),
        crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
    )
    .unwrap();
    let handle = manager
        .submit(GenerateRequest::new(GeneratePrompt::TokenIds(vec![1])))
        .unwrap();

    manager.admit_pending();
    let admissions = manager.poll_admissions();
    assert!(matches!(
        admissions.as_slice(),
        [ContinuousBatchAdmission::Assigned { handle: assigned }] if *assigned == handle
    ));
}

#[test]
fn pending_request_can_be_cancelled_without_an_admission_event() {
    let tokenizer = test_tokenizer();
    let mut manager = ContinuousBatchManager::new(
        Box::new(RejectAssignDecode),
        &tokenizer,
        crate::engine::EndTokenPolicy::new(Vec::new(), None).unwrap(),
        None,
        None,
        1,
        batch_runtime(),
        crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
    )
    .unwrap();
    let handle = manager
        .submit(GenerateRequest::new(GeneratePrompt::TokenIds(vec![1])))
        .unwrap();

    assert!(manager.cancel_pending(handle));
    assert!(!manager.has_pending_work());
    assert!(manager.poll_admissions().is_empty());
}
