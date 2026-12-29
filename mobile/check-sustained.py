"""Check and summarize the bounded, locally requested standalone workload."""

import json
import math
import sys


def endpoint(sample):
    thermal = sample["thermal"]
    if thermal not in {"nominal", "fair", "serious", "critical", "none", "light", "moderate", "severe", "unavailable"}:
        raise ValueError("unknown thermal status")
    if type(sample["lowPower"]) is not bool:
        raise ValueError("missing power mode")
    if "rss" in sample and (type(sample["rss"]) is not int or sample["rss"] <= 0):
        raise ValueError("invalid process RSS")
    return thermal


def summarize(record, seconds, config):
    recipe = "mnist-zero-v1" if config.endswith("-mnist") else "external-zero-v1"
    if (record["schema"] != "nxrt.sustained.v1" or record["recipe"] != recipe or record["config"] != config
            or record["environment"] not in ("simulator", "emulator", "unknown")
            or type(record["windowSeconds"]) is not int or record["windowSeconds"] != seconds
            or not record["os"] or not record["runtime"] or not record["route"]):
        raise ValueError("sustained workload identity mismatch")
    thermal = endpoint(record["before"])
    windows = record["windows"]
    if not isinstance(windows, list) or len(windows) > 10:
        raise ValueError("invalid window count")
    rates = []
    total = 0
    for window in windows:
        if thermal == "critical":
            raise ValueError("continued under critical thermal pressure")
        thermal = endpoint(window["after"])
        elapsed, count = window["elapsedNs"], window["checked"]
        if type(elapsed) is not int or elapsed < seconds * 1_000_000_000 or type(count) is not int or count < 1:
            raise ValueError("incomplete sustained window")
        for metric in ("meanNs", "stdDevNs"):
            value = window[metric]
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError("invalid native timing")
        rates.append(count * 1e9 / elapsed)
        total += count
    if len(windows) != 10:
        raise ValueError(f"incomplete sustained run after {len(windows)} windows, last thermal status {thermal}")
    return f"{total} checked calls, first {rates[0]:.2f} and last {rates[-1]:.2f} calls/s"


if __name__ == "__main__":
    duration = int(sys.argv[1])
    records = [line.split("nxrtSustained=", 1)[1] for line in sys.stdin if "nxrtSustained=" in line]
    if len(records) != int(duration > 0):
        sys.exit("Unexpected or missing sustained result")
    if records:
        print("Sustained", summarize(json.loads(records[0]), duration, sys.argv[2]))
