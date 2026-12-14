"""Train one fresh NextLat seed and compare paired fine-tuning streams on one GPU."""

import argparse
import hashlib
import json
import platform
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "upstream" / "NextLat"))
from models.model_nextlat import NextLat, NextLatConfig  # noqa: E402

BANKS = ("high_different", "low_different", "high_same", "low_same")
ARMS = BANKS + ("replay_paired", "replay_controls")
SEPARATORS = {"|": 100, "=": 101, "/": 102}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def encode(line):
    nodes = [SEPARATORS[x] if x in SEPARATORS else int(x) for x in re.findall(r"\d+|[|=/]", line)]
    assert len(nodes) == 68 and nodes[62] == 101
    return nodes + [104]


def load_banks():
    folder = ROOT / "manifests" / "cfs2"
    tensors, digests = {}, {}
    graphs = set()
    for name in ("retention", "global_controls") + BANKS:
        filename = ("updates_" if name in BANKS else "") + name + ".jsonl"
        path = folder / filename
        digests[filename] = sha(path)
        assert digests[filename] == (folder / (filename + ".sha256")).read_text().split()[0]
        rows = list(map(json.loads, path.read_text().splitlines()))
        assert len(rows) == (5000 if name in BANKS else 2000)
        keys = {r["graph_key"] for r in rows}
        assert len(keys) == len(rows) and keys.isdisjoint(graphs)
        graphs.update(keys)
        if name == "retention":
            original = {r["probe_id"]: r["line"] for r in rows}
        if name in BANKS:
            rows.sort(key=lambda r: r["stream_position"])
            ids = [(r["unit_id"], r["probe_id"]) for r in rows]
            if name == BANKS[0]:
                reference = ids
            assert ids == reference
            for r in rows:
                old, new = original[r["probe_id"]], r["line"]
                a, b = [s.split("/")[0].split("|") for s in (old, new)]
                assert len(set(a) & set(b)) == (18 if name.startswith("high") else 8)
                assert old.split("/")[1].split("=")[0] == new.split("/")[1].split("=")[0]
                assert (old.split("=")[1] == new.split("=")[1]) == name.endswith("same")
        tensors[name] = torch.tensor([encode(r["line"]) for r in rows], dtype=torch.long)
    return tensors, digests


@torch.no_grad()
def correct(model, rows):
    # Exact greedy success is equivalent to every gold prefix predicting the next gold node.
    return torch.cat(
        [(model(x)[:, 62:67].argmax(-1) == x[:, 63:68]).all(1) for x in rows.split(256)]
    )


def objective(agent, x, pretrain):
    if not pretrain:
        logits = agent.model(x)[:, 62:-1]
        return F.cross_entropy(logits.flatten(0, 1), x[:, 63:].flatten())
    tokens, states = agent.model(x, return_hidden_states=True)
    targets = x[:, 1:].clone()
    targets[:, :62] = -100
    ce, hidden, kl, _ = agent._nextlat_compute_losses(
        states, tokens, targets, targets != -100, x == 104
    )
    return ce + (hidden + kl) / agent.config.mtp_horizon


def train_steps(agent, seed, data, steps, pretrain, extra=None):
    model = agent.model
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001 if pretrain else 0.0005,
        betas=(0.9, 0.95),
        weight_decay=0.01,
        fused=True,
    )
    gen = torch.Generator().manual_seed(seed + (1000 if pretrain else 2000))
    indices = torch.randint(len(data), (steps, 96), generator=gen).cuda()
    if extra is not None:
        replay = torch.randint(len(extra), (steps, 32), generator=gen).cuda()
    start = time.monotonic()
    for i, ids in enumerate(indices):
        if pretrain and i == 2000:
            optimizer.param_groups[0]["lr"] = 0.0002
        x = data[ids]
        if extra is not None:
            x = torch.cat((x, extra[replay[i]]))
        optimizer.zero_grad(set_to_none=True)
        loss = objective(agent, x, pretrain)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        step = i + 1
        if step % (200 if pretrain else 50) == 0 or step == steps:
            print(
                f"update {step} loss {loss.item():.4f} elapsed {time.monotonic() - start:.2f}s",
                flush=True,
            )
            yield step


def run(seed, out, smoke):
    out.mkdir(parents=True, exist_ok=True)
    banks, digests = load_banks()
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("highest")
    banks = {k: v.cuda() for k, v in banks.items()}
    a, controls = banks["retention"], banks["global_controls"]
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
    clock = time.monotonic()
    meta = dict(
        seed=seed,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(),
        python=platform.python_version(),
        parameters=sum(p.numel() for p in model.parameters()),
        inputs=digests,
        protocol_sha256=sha(Path(__file__).with_name("PROTOCOL.md")),
        runner_sha256=sha(Path(__file__)),
        learning=[],
        evals=[],
        smoke=smoke,
    )
    print("seed", seed, meta["device"], meta["parameters"], flush=True)
    checkpoint = out / "parent.pt"
    report = out / "metrics.json"
    if checkpoint.exists() and report.exists():
        prev = json.loads(report.read_text())
        for k in ("seed", "inputs", "runner_sha256", "protocol_sha256", "smoke"):
            assert prev[k] == meta[k]
        meta = prev
        assert meta["parent_sha256"] == sha(checkpoint)
    else:
        for step in train_steps(agent, seed, torch.cat((a, controls)), 4 if smoke else 4000, True):
            e = dict(
                step=step,
                paired=int(correct(model, a).sum()),
                controls=int(correct(model, controls).sum()),
            )
            meta["learning"].append(e)
            print("task A", e, flush=True)
            if min(e["paired"], e["controls"]) >= 1990:
                break
        if min(e["paired"], e["controls"]) < 1800 and not smoke:
            meta["status"] = "did_not_learn"
            write(report, meta)
            return
        torch.save(model.state_dict(), checkpoint)
        meta["parent_sha256"] = sha(checkpoint)
        write(report, meta)
    parent = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(parent)
    before, ctrl_before = correct(model, a), correct(model, controls)
    assert int(before.sum()) == meta["learning"][-1]["paired"]
    assert int(ctrl_before.sum()) == meta["learning"][-1]["controls"]
    # Confirm the scoring shortcut using an explicit autoregressive decode.
    sample = a[:64, :63]
    with torch.no_grad():
        for _ in range(5):
            sample = torch.cat((sample, model(sample)[:, -1].argmax(-1, keepdim=True)), 1)
    assert torch.equal((sample[:, 63:] == a[:64, 63:68]).all(1), before[:64])
    for arm in ARMS:
        if any(e["arm"] == arm and e["step"] == (3 if smoke else 250) for e in meta["evals"]):
            continue
        model.load_state_dict(parent)
        stream = banks[arm if arm in BANKS else BANKS[0]]
        extra = {"replay_paired": a, "replay_controls": controls}.get(arm)

        def score(step):
            now, ctrl = correct(model, a), correct(model, controls)
            if step == 0:
                assert torch.equal(now, before) and torch.equal(ctrl, ctrl_before)
            learned = correct(model, stream)
            # Pack a bit per graph, in the same order used by load_banks.
            flags = {"old": now, "controls": ctrl, "new": learned}
            raw = b"".join(
                np.packbits(flags[name].cpu().numpy()).tobytes()
                for name in ("old", "controls", "new")
            )
            (out / f"{arm}-{step}.bits").write_bytes(raw)
            return dict(
                flags_sha256=hashlib.sha256(raw).hexdigest(),
                arm=arm,
                step=step,
                old_correct=int(now.sum()),
                forgotten=int((before & ~now).sum()),
                control_correct=int(ctrl.sum()),
                control_forgotten=int((ctrl_before & ~ctrl).sum()),
                new_correct=int(learned.sum()),
            )

        results = [score(0)]
        for step in train_steps(agent, seed, stream, 3 if smoke else 250, False, extra):
            if step == 50 or step == (3 if smoke else 250):
                results.append(score(step))
        meta["evals"].extend(results)
        print(results[-1], flush=True)
        write(report, meta)
    meta.update(
        status="complete",
        wall_seconds=round(time.monotonic() - clock, 2),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
    )
    write(report, meta)
    print("COMPLETE", seed, sha(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=[41, 42, 43], required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.seed, args.out, args.smoke)
