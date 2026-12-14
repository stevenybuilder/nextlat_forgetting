"""Recompute route counts, paired comparisons, and means using only the standard library."""

import csv
import hashlib
import io
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
SEEDS = (41, 42, 43)
BANKS = ("high_different", "low_different", "high_same", "low_same")
ARMS = BANKS + ("replay_paired", "replay_controls")
SMALL = ("plain", "paired", "unrelated")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def selections():
    p = HERE.parent / "manifests/cfs2"
    rows = list(map(json.loads, (p / "retention.jsonl").read_text().splitlines()))
    positions = {row["probe_id"]: i for i, row in enumerate(rows)}
    updates = list(map(json.loads, (p / "updates_high_different.jsonl").read_text().splitlines()))
    selected = {}
    for j, row in enumerate(sorted(updates, key=lambda r: r["stream_position"])):
        selected.setdefault(positions[row["probe_id"]], j)
        if len(selected) == 256:
            break
    ids = [list(selected), list(selected.values())]
    return ids, hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def pick(flags, size, indices):
    return int("".join(str((flags >> (size - 1 - i)) & 1) for i in indices), 2)


def check_bank(folder, m):
    data = (folder / "scores.bin").read_bytes()
    assert len(data) == 1125 * 18
    assert [(e["arm"], e["step"]) for e in m["evals"]] == [
        (a, t) for a in ARMS for t in (0, 50, 250)
    ]
    raw = {}
    for i, r in enumerate(m["evals"]):
        block = data[1125 * i : 1125 * (i + 1)]
        assert hashlib.sha256(block).hexdigest() == r["flags_sha256"]
        a, c, b = [int.from_bytes(v, "big") for v in (block[:250], block[250:500], block[500:])]
        raw[r["arm"], r["step"]] = a, c, b
        ao, co, bo = raw[r["arm"], 0]
        assert (ao, co) == raw[BANKS[0], 0][:2]
        if r["arm"] in ARMS[4:]:
            assert bo == raw[BANKS[0], 0][2]
        assert ao.bit_count() == m["learning"][-1]["paired"]
        assert co.bit_count() == m["learning"][-1]["controls"]
        assert (a.bit_count(), c.bit_count(), b.bit_count()) == (
            r["old_correct"],
            r["control_correct"],
            r["new_correct"],
        )
        assert (ao & ~a).bit_count() == r["forgotten"]
        assert (co & ~c).bit_count() == r["control_forgotten"]
    return raw[BANKS[0], 0]


def check_subset(q, full):
    (old_ids, new_ids), hash_ids = selections()
    assert q["pair_ids_sha256"] == hash_ids
    a, c, b = full
    start = (pick(a, 2000, old_ids), pick(c, 2000, old_ids), pick(b, 5000, new_ids))
    assert [(e["arm"], e["step"]) for e in q["evals"]] == [
        (a, t) for a in SMALL for t in (0, 50, 250)
    ]
    for r in q["evals"]:
        aa, cc, bb = [int(r[k], 16) for k in ("old_bits", "control_bits", "new_bits")]
        if r["step"] == 0:
            assert (aa, cc, bb) == start
            assert (r["all_old"], r["all_controls"]) == (a.bit_count(), c.bit_count())
        assert aa.bit_count() == r["old_correct"] and bb.bit_count() == r["new_correct"]
        assert cc.bit_count() == r["controls"] and (aa & bb).bit_count() == r["both"]
        assert (start[0] & ~aa).bit_count() == r["forgotten"]


def summarize(report, small):
    rows = {}
    for r in report["evals"]:
        arm = r["arm"]
        if r["step"] == 0:
            n = r["old_correct"]
        if r["step"] == 250:
            line = dict(
                old_pct=r["old_correct"] * 100 / (256 if small else 2000),
                new_pct=r["new_correct"] * 100 / (256 if small else 5000),
                forgotten_pct=r["forgotten"] * 100 / n,
            )
            if small:
                line["both_pct"] = 100 * r["both"] / 256
                line["control_pct"] = 100 * r["controls"] / 256
            else:
                line["control_pct"] = 100 * r["control_correct"] / 2000
            rows[arm] = line
    return rows


def verify():
    manifest = HERE.parent / "manifests/cfs2"
    hashes = {f.name: digest(f) for f in manifest.glob("*.jsonl")}
    assert len(hashes) == 6
    for name, sha in hashes.items():
        assert sha == (manifest / (name + ".sha256")).read_text().split()[0]
    all_rows = []
    for seed in SEEDS:
        folder = RESULTS / str(seed)
        m = read(folder / "metrics.json")
        initial = read(folder / "initial.json")
        q = read(folder / "subset.json")
        assert seed == q["seed"] == m["seed"] == initial["seed"]
        assert initial["inputs"] == m["inputs"] == hashes
        assert not initial["smoke"] and not m["smoke"]
        assert m["runner_sha256"] == digest(HERE / "run.py")
        assert m["protocol_sha256"] == digest(HERE / "PROTOCOL.md")
        assert q["subset_sha256"] == digest(HERE / "subset.py")
        assert q["design_sha256"] == digest(HERE / "SUBSET.md")
        assert q["status"] == m["status"] == "complete"
        assert m["parent_sha256"] == q["parent_sha256"]
        assert min(m["learning"][-1][v] for v in ("paired", "controls")) >= 1800
        full = check_bank(folder, m)
        check_subset(q, full)
        for size, report in (("full", m), ("subset", q)):
            for arm, measures in summarize(report, size == "subset").items():
                all_rows.append(dict(study=size, seed=seed, arm=arm, **measures))
    for size, arms in (("full", ARMS), ("subset", SMALL)):
        for arm in arms:
            match = [r for r in all_rows if r["study"] == size and r["arm"] == arm]
            assert len(match) == 3
            means = {
                k: statistics.mean(r[k] for r in match) for k in match[0] if k.endswith("_pct")
            }
            all_rows.append(dict(study=size, seed="mean", arm=arm, **means))
    fp = io.StringIO()
    w = csv.DictWriter(
        fp,
        fieldnames=[
            "study",
            "seed",
            "arm",
            "old_pct",
            "new_pct",
            "forgotten_pct",
            "control_pct",
            "both_pct",
        ],
        lineterminator="\n",
    )
    w.writeheader()
    for r in all_rows:
        w.writerow({k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()})
    return fp.getvalue()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable checks.")
    result = verify()
    stored = RESULTS / "summary.csv"
    if stored.exists():
        assert stored.read_text() == result, "Summary differs from raw results"
    print(result, end="")
