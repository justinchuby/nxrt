use super::*;
use Retention::*;

fn part(id: &'static str, text: &'static str, retention: Retention) -> Segment<'static> {
    Segment {
        id,
        text,
        source: Source {
            name: "file",
            revision: "new",
        },
        retention,
    }
}
const LIMIT: Budget = Budget {
    max_tokens: 4,
    max_evaluations: 8,
};
fn revisions() -> BTreeMap<&'static str, &'static str> {
    [("file", "new")].into()
}
fn bytes(parts: &[Piece<'_>]) -> Result<usize, CallbackError> {
    Ok(parts.iter().map(|p| p.text().len()).sum())
}

#[test]
fn stale_inputs_never_reach_callbacks_and_stale_pins_refuse_the_plan() {
    let mut old = part("old", "private", Summarizable(0));
    old.source.revision = "old";
    let pin = part("pin", "keep", Pinned);
    let good = compact(
        &[old, pin],
        &revisions(),
        LIMIT,
        |parts| {
            assert_eq!(parts.len(), 1);
            assert_eq!(parts[0].original.id, pin.id);
            bytes(parts)
        },
        |_| unreachable!(),
    )
    .unwrap();
    assert_eq!(good.omitted()[0].1, Omission::Stale);
    assert_eq!(good.pieces()[0].text(), "keep");
    old.retention = Pinned;
    for current in [revisions(), BTreeMap::new()] {
        assert!(matches!(
            compact(
                &[old],
                &current,
                LIMIT,
                |_| unreachable!(),
                |_| unreachable!()
            ),
            Err(PlanError::StalePin(_))
        ));
    }
}

#[test]
fn measure_whole_inputs_and_reject_unhelpful_summaries() {
    let data = [
        part("a", "long", Summarizable(2)),
        part("b", "x", Prunable(0)),
    ];
    let p = compact(
        &data,
        &revisions(),
        LIMIT,
        |items| {
            // The candidate "z" is shorter but renders as a multi-token escape.
            if items[0].text() == "z" {
                return Ok(9);
            }
            bytes(items)
        },
        |_| Ok(Some("z".into())),
    )
    .unwrap();
    assert_eq!(p.tokens(), 4);
    assert_eq!(p.evaluations(), 3);
    assert_eq!(p.pieces()[0].text(), "long");
    assert!(!p.pieces()[0].is_summary());
    assert_eq!(p.omitted()[0].0.id, "b");
}

#[test]
fn priority_then_age_and_pins_are_hard_constraints() {
    let data = [
        part("a", "a", Prunable(2)),
        part("b", "b", Prunable(1)),
        part("c", "c", Prunable(1)),
        part("d", "pad", Pinned),
    ];
    let p = compact(&data, &revisions(), LIMIT, bytes, |_| unreachable!()).unwrap();
    assert_eq!(
        p.omitted().iter().map(|(s, _)| s.id).collect::<Vec<_>>(),
        ["b", "c"]
    );
    assert_eq!(
        p.pieces().iter().map(Piece::text).collect::<Vec<_>>(),
        ["a", "pad"]
    );
    let big = part("must", "12345", Pinned);
    assert!(matches!(
        compact(&[big], &revisions(), LIMIT, bytes, |_| unreachable!()),
        Err(PlanError::CannotFit {
            pinned_tokens: 5,
            limit: 4
        })
    ));
}

#[test]
fn invalid_inputs_and_callback_failures_do_not_publish_plans() {
    let s = part("trace", "trace", Summarizable(0));
    let rev = revisions();
    assert!(matches!(
        compact(&[s, s], &rev, LIMIT, |_| unreachable!(), |_| unreachable!()),
        Err(PlanError::DuplicateId(_))
    ));
    assert!(matches!(
        compact(
            &[part("", "", Pinned)],
            &rev,
            LIMIT,
            |_| unreachable!(),
            |_| unreachable!()
        ),
        Err(PlanError::InvalidSegment { .. })
    ));
    let err = compact(&[s], &rev, LIMIT, bytes, |_| Err("unavailable".into())).unwrap_err();
    assert_eq!(err.source().unwrap().to_string(), "unavailable");
    let err = compact(
        &[s],
        &rev,
        LIMIT,
        |_| Err("tokenizer".into()),
        |_| unreachable!(),
    )
    .unwrap_err();
    assert_eq!(err.source().unwrap().to_string(), "tokenizer");
    let retry = compact(&[s], &rev, LIMIT, bytes, |_| Ok(Some("ok".into()))).unwrap();
    assert_eq!(retry.pieces()[0].original.text, "trace");
    assert_eq!(retry.pieces()[0].text(), "ok");
    assert!(retry.pieces()[0].is_summary());
}

#[test]
fn same_text_with_another_revision_does_not_match() {
    let a = part("a", "a", Pinned);
    let b = part("b", "b", Pinned);
    let mut changed = a;
    changed.source.revision = "next";
    let plan = |input: &[Segment<'static>], rev: &str| {
        compact(
            input,
            &[("file", rev)].into(),
            LIMIT,
            bytes,
            |_| unreachable!(),
        )
        .unwrap()
    };
    let old = plan(&[a, b], "new");
    let new = plan(&[changed], "next");
    assert!(new.unchanged_spans(&old).is_empty());
    assert_eq!(
        old.unchanged_spans(&old),
        [UnchangedSpan {
            previous: 0..2,
            current: 0..2
        }]
    );
}

#[test]
fn exhausted_work_budget_never_returns_an_oversize_context() {
    let budget = Budget {
        max_evaluations: 1,
        ..LIMIT
    };
    let data = [part("a", "12345", Prunable(0))];
    assert!(matches!(
        compact(&data, &revisions(), budget, bytes, |_| unreachable!()),
        Err(PlanError::EvaluationLimit(1))
    ));
}

#[test]
fn delayed_submission_rechecks_summary_origins() {
    let data = [part("log", "verbose", Summarizable(0))];
    let p = compact(&data, &revisions(), LIMIT, bytes, |_| {
        Ok(Some("info".into()))
    })
    .unwrap();
    assert!(p.first_stale(&revisions()).is_none());
    assert_eq!(
        p.first_stale(&[("file", "later")].into()).unwrap().id,
        "log"
    );
    let changed = compact(&data, &revisions(), LIMIT, bytes, |_| {
        Ok(Some("new".into()))
    })
    .unwrap();
    assert!(changed.unchanged_spans(&p).is_empty());
}

#[test]
fn declines_count_against_work_and_never_trigger_unbudgeted_callbacks() {
    let data = [
        part("a", "large", Summarizable(0)),
        part("b", "input", Summarizable(0)),
    ];
    let mut calls = 0;
    let result = compact(
        &data,
        &revisions(),
        Budget {
            max_evaluations: 2,
            ..LIMIT
        },
        bytes,
        |_| {
            calls += 1;
            Ok(None)
        },
    );
    assert_eq!(calls, 1);
    assert!(matches!(result, Err(PlanError::EvaluationLimit(2))));
    let p = compact(&data, &revisions(), LIMIT, bytes, |_| Ok(None)).unwrap();
    assert!(p.pieces().is_empty());
    assert_eq!(p.tokens(), 0);
}
