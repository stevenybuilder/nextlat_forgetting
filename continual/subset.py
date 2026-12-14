"""Matched replay follow-up. Run after run.py with the same output directory."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from run import NextLat, NextLatConfig, ROOT, correct, load_banks, sha, train_steps, write


def pairs():
    folder = ROOT / "manifests/cfs2"
    old = list(map(json.loads, (folder / "retention.jsonl").read_text().splitlines()))
    lookup = {r["probe_id"]: i for i, r in enumerate(old)}
    rows = list(map(json.loads, (folder / "updates_high_different.jsonl").read_text().splitlines()))
    rows.sort(key=lambda r: r["stream_position"])
    chosen = {}
    for i, r in enumerate(rows):
        chosen.setdefault(lookup[r["probe_id"]], i)
        if len(chosen) == 256:
            break
    assert len(chosen) == 256
    return list(chosen), list(chosen.values())


def run(out):
    start = time.monotonic()
    parent = json.loads((out / "metrics.json").read_text())
    assert parent["status"] == "complete" and not parent["smoke"]
    seed = parent["seed"]
    assert sha(out / "parent.pt") == parent["parent_sha256"]
    assert parent["runner_sha256"] == sha(Path(__file__).with_name("run.py"))
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("highest")
    banks, digests = load_banks()
    assert digests == parent["inputs"]
    paired, selected = pairs()
    old, controls = banks["retention"].cuda(), banks["global_controls"].cuda()
    new = banks["high_different"][selected].cuda()
    cfg = NextLatConfig(
        block_size=69,
        vocab_size=105,
        n_layer=4,
        n_head=4,
        n_embd=128,
        eos_token_id=104,
        mtp_horizon=3,
        proj_factor=0.5,
    )
    agent = NextLat(cfg)
    model = agent.model.cuda()
    weights = torch.load(out / "parent.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    before = correct(model, old)
    assert int(before.sum()) == parent["learning"][-1]["paired"]
    report = dict(
        seed=seed,
        parent_sha256=parent["parent_sha256"],
        subset_sha256=sha(Path(__file__)),
        design_sha256=sha(Path(__file__).with_name("SUBSET.md")),
        pair_ids_sha256=hashlib.sha256(json.dumps([paired, selected]).encode()).hexdigest(),
        evals=[],
    )
    for arm, extra in [("plain", None), ("paired", old[paired]), ("unrelated", controls[paired])]:
        model.load_state_dict(weights)

        def score(step):
            a, b, c = correct(model, old), correct(model, new), correct(model, controls)
            if not step:
                assert torch.equal(a, before)
            flags = torch.stack((a[paired], b, c[paired])).cpu().tolist()

            # Encode one bit per route with row zero at the most significant bit.
            def pack(row):
                return f"{int(''.join('1' if x else '0' for x in row), 2):064x}"

            return dict(
                arm=arm,
                step=step,
                old_correct=int(a[paired].sum()),
                new_correct=int(b.sum()),
                both=int((a[paired] & b).sum()),
                controls=int(c[paired].sum()),
                all_old=int(a.sum()),
                all_controls=int(c.sum()),
                forgotten=int((before[paired] & ~a[paired]).sum()),
                old_bits=pack(flags[0]),
                new_bits=pack(flags[1]),
                control_bits=pack(flags[2]),
            )

        report["evals"].append(score(0))
        for step in train_steps(agent, seed, new, 250, False, extra):
            if step in (50, 250):
                report["evals"].append(score(step))
        print(
            seed,
            arm,
            {k: v for k, v in report["evals"][-1].items() if not k.endswith("bits")},
            flush=True,
        )
    report.update(wall_seconds=round(time.monotonic() - start, 2), status="complete")
    write(out / "subset.json", report)
    print("SUBSET COMPLETE", seed, sha(out / "subset.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
