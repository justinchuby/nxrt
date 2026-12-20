use nxrt_metadata::WorkflowWindowEdge;
use serde_json::json;

#[test]
fn prefix_and_loop_count_agree_at_every_transition() {
    for (advances, stride) in [(0, 0), (3, 2), (1, 9), (5, 1)] {
        let mut spec = json!({"cell":"x", "inputs":[], "hold_back":0, "first":4, "stride":5});
        if advances != 0 {
            spec["startup"] = json!({"advances":advances,"stride":stride});
        }
        let edge: WorkflowWindowEdge = serde_json::from_value(spec.clone()).unwrap();
        assert_eq!(serde_json::to_value(&edge).unwrap(), spec);
        for total in 0..=64 {
            let mut end = 0;
            let mut n = 0;
            while end < total {
                end = total.min(
                    end + if n == 0 {
                        4
                    } else if n <= advances {
                        stride
                    } else {
                        5
                    },
                );
                assert_eq!(edge.required_rows(n, total), end);
                n += 1;
            }
            assert_eq!(edge.iterations(total), n);
            assert_eq!(edge.required_rows(usize::MAX, total), total);
        }
    }
}

#[test]
fn empty_advances_are_invalid_and_large_strides_saturate() {
    let mut spec = json!({"cell":"x", "inputs":[], "hold_back":0, "first":1, "stride":1});
    for (n, s) in [(0, 1), (2, 0)] {
        spec["startup"] = json!({"advances":n, "stride":s});
        assert!(serde_json::from_value::<WorkflowWindowEdge>(spec.clone()).is_err());
    }
    spec["startup"] = json!({"advances":usize::MAX,"stride":usize::MAX});
    let edge: WorkflowWindowEdge = serde_json::from_value(spec).unwrap();
    assert_eq!(edge.iterations(usize::MAX), 2);
    assert_eq!(edge.required_rows(1, usize::MAX), usize::MAX);
}
