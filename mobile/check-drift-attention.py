"""Check a single isolated mobile FP32 attention trace against the fixture geometry."""

import re
import sys


def counters(line):
    return {name: int(value) for name, value in re.findall(r"\b([a-z_]+)=([0-9]+)(?= |$)", line)}


def summarize(lines, backend):
    graphs = []
    metal = []
    rounds = {}
    verified = False
    passed = False
    for raw in lines:
        line = raw.strip().removeprefix("INSTRUMENTATION_STATUS: ")
        if line.startswith("nxrtAttentionVerified="):
            if verified or line != f"nxrtAttentionVerified={backend}":
                raise ValueError("expected exactly one matching attention verification")
            verified = True
        if backend == "metal":
            if line.startswith("drift-graph-run "):
                graphs.append(counters(line))
            if line.startswith("drift-metal "):
                metal.append(counters(line))
            passed |= line == "** TEST SUCCEEDED **"
        else:
            # Android instrumentation bundles have no stable ordering.
            match = re.fullmatch(r"round(\d+)=(drift-attention-append|drift-graph-run) (.+)", line)
            if match:
                step = int(match[1])
                if step in rounds:
                    raise ValueError("duplicate attention round")
                rounds[step] = counters(match[3])
            passed |= line == "OK (1 test)"
    if not passed or not verified:
        raise ValueError("missing successful isolated test and CPU comparison")
    if backend == "metal":
        if len(graphs) != 3 or len(metal) != 3:
            raise ValueError("expected three graph executions and Metal submissions")
    elif set(rounds) != {0, 1, 2}:
        raise ValueError("expected three Android executions")
    else:
        graphs = [rounds[i] for i in range(3)]

    for i, row in enumerate(graphs):
        past = 3 + i * 2
        # Two heads, one scalar per head per row, two caches. FP32 Q/K/V total 64 B.
        logical = 64 + 16 * past
        if "capacity" in row:
            cap = row["capacity"]
            # Physical input also includes a bias mask. Output includes two new rows.
            if (row["past"] != past or cap < past or row["host_input_bytes"] != 64 + 16 * cap + 4 * (cap + 2)
                    or row["host_output_bytes"] != 32 + 16 * (cap + 2)):
                raise ValueError("inconsistent padded attention port sizes")
            detail = (f"capacity={cap} hostInput={row['host_input_bytes']} "
                      f"hostOutput={row['host_output_bytes']}")
        else:
            if (row["inputs"] != 5 or row["outputs"] != 3 or row["reused_kv_bytes"] > 16 * past
                    or row["host_download_bytes"] + row["direct_output_bytes"] != logical):
                raise ValueError("inconsistent attention graph counters")
            detail = (f"stagedInput={row['host_upload_bytes']} copiedOutput={row['host_download_bytes']} "
                      f"directOutput={row['direct_output_bytes']} reusedKV={row['reused_kv_bytes']}")
            if metal:
                submit = metal[i]
                if submit["submissions"] < 1 or submit["graph_nodes"] < 1:
                    raise ValueError("missing Metal work")
                detail += (f" submissions={submit['submissions']} nodes={submit['graph_nodes']}"
                           f" repacked={submit['repacked_bytes']}")
        yield f"{backend} past={past} logicalInput={logical} logicalOutput={logical} {detail}"


if __name__ == "__main__":
    if sys.argv[1:] not in (["metal"], ["opengl_es"]):
        sys.exit("Pass metal or opengl_es and pipe the isolated test log to stdin")
    try:
        print(*summarize(sys.stdin, sys.argv[1]), sep="\n")
    except (KeyError, ValueError) as error:
        sys.exit(f"Invalid attention trace ({error})")
