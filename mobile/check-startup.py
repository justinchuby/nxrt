"""Validate one independent Swift or Kotlin SDK consumer's startup record."""

import json
import statistics
import sys


def diagnostics(record):
    batch = record.get("batchSize")
    if type(batch) is not int or batch != 32:
        raise ValueError("expected 32 calls per diagnostics batch")
    off, on = record.get("offNs"), record.get("onNs")
    for series in (off, on):
        if not isinstance(series, list) or len(series) != 12:
            raise ValueError("expected 12 paired diagnostics batches")
        if any(type(ns) is not int or ns <= 0 for ns in series):
            raise ValueError("diagnostics batches require positive integer nanoseconds")
    deltas = [(active - default) / batch for default, active in zip(off, on)]
    median = statistics.median(deltas)
    return {
        "off": statistics.median(off) / batch,
        "on": statistics.median(on) / batch,
        "pairedDelta": median,
        "deltaMAD": statistics.median(abs(delta - median) for delta in deltas),
    }


def summarize(record):
    keys = ("initNs", "loadNs", "firstResultNs", "reloadNs", "rerunNs")
    runs = record.get("runsNs")
    if not isinstance(runs, list) or len(runs) != 12:
        raise ValueError("expected one first and eleven warm ReLU runs in runsNs")
    for value in [*(record.get(key) for key in keys), *runs]:
        if type(value) is not int or value < 0:
            raise ValueError("record all durations in nonnegative integer nanoseconds")
    if record["firstResultNs"] < record["initNs"] + record["loadNs"] + runs[0]:
        raise ValueError("firstResultNs must cover SDK initialization, load and first run")
    return {
        "init": record["initNs"],
        "load": record["loadNs"],
        "firstRun": runs[0],
        "firstResult": record["firstResultNs"],
        "warmMedian": statistics.median(runs[1:]),
        "reload": record["reloadNs"],
        "rerun": record["rerunNs"],
    }


if __name__ == "__main__":
    label = sys.argv[1]
    rows = [line.partition("nxrtStartup=")[2] for line in sys.stdin if "nxrtStartup=" in line]
    if len(rows) != 1:
        sys.exit(f"{label}: expected one nxrtStartup record, got {len(rows)}. Check consumer logs.")
    try:
        record = json.loads(rows[0])
        summary = summarize(record)
        comparison = diagnostics(record.get("diagnostics", {}))
    except (ValueError, AttributeError) as error:
        sys.exit(f"{label}: invalid nxrtStartup record. {error}")
    print(label, "startup (ms)", *(f"{key}={ns / 1e6:.3f}" for key, ns in summary.items()))
    print(label, "diagnostics (ns/call)", *(f"{key}={ns:.1f}" for key, ns in comparison.items()))
