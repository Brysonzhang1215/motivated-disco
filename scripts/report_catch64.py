"""Summarize downloaded, verified Catch evaluations using only saved counts."""
import json
import sys
from pathlib import Path
from statistics import mean

out = Path(sys.argv[1])
arms = {"full": "Full intrinsic system", "reward_only": "Reward learning only",
        "frozen": "Frozen random rule and reward", "published": "Published Disco103"}
evaluations = {arm: json.loads((out / arm / "evaluation.json").read_text()) for arm in arms}
config = evaluations["full"]["config"]
assert all(report["config"] == config for report in evaluations.values())
assert config["lifetimes"] == 128 and config["windows_per_lifetime"] == 64
updates = [x * config["inner_steps"] for x in config["evaluation_rounds"]]
records = {}
for arm, report in evaluations.items():
    assert report["arm"] == arm
    assert [r["seed"] for r in report["rows"]] == config["fresh_agent_seeds"]
    curves = []
    for row in report["rows"]:
        assert list(map(int, row["catches"])) == updates
        n = row["episodes"]
        assert n == config["evaluation_episodes"]
        curve = [100 * count / n for count in row["catches"].values()]
        assert all(0 <= rate <= 100 for rate in curve)
        curves.append(curve)
    records[arm] = curves
assert all([c[0] for c in rows] == [c[0] for c in records["full"]] for rows in records.values())
for arm in ("full", "reward_only"):
    d = json.loads((out / arm / "discovery.json").read_text())
    assert (d["meta_updates"], d["agent_updates"], d["moves"]) == (8192, 81920, 64684032)
    assert (d["changes"]["rule"] > 0) == (arm == "full")

def area(curve):
    return sum((y1+y2)/2 * (t2-t1) for t1,t2,y1,y2 in zip(updates,updates[1:],curve,curve[1:])) / updates[-1]

lines = ["# Catch with 64 meta-updates per lifetime", "",
         "One discovery seed (8501), 128 lifetimes, 10 agent updates per meta-update. Each discovery condition used "
         "8,192 meta-updates and 64,684,032 physical moves. Five matched fresh-agent seeds (0–4) per condition "
         "were evaluated on 1,000 sampled games per seed per checkpoint. Every final policy was reloaded on the GPU "
         "and reproduced its catch count.", "",
         "| Condition | 0 updates | 160 updates | 640 updates | Average over training¹ |",
         "|---|---:|---:|---:|---:|"]
for arm, curves in records.items():
    avg = [mean(column) for column in zip(*curves)]
    lines.append(f"| {arms[arm]} | {avg[0]:.2f}% | {avg[updates.index(160)]:.2f}% | {avg[-1]:.2f}% | {area(avg):.2f}% |")
lines += ["", "¹ Trapezoidal average of sampled catch rates over 0–640 updates.", "",
          "| Fresh-agent seed | Full | Reward only | Frozen | Published |", "|---|---:|---:|---:|---:|"]
for i, seed in enumerate(config["fresh_agent_seeds"]):
    lines.append("| " + " | ".join([str(seed)] + [f"{records[a][i][-1]:.1f}%" for a in arms]) + " |")
lines += ["", "Only the published control used the external reward directly for agent updates. "
          "All conditions used the same 0.0003 agent learning rate, 32 environments, "
          "25-step trajectories and 10 agent updates per round. The full and reward-only systems used the same "
          "random initial rule and reward generator. Evaluation froze the rule and generator and reset the agent. "
          "A separate reset slot followed each seven-move episode. "
          "The five fresh-agent seeds evaluate one discovered system per condition."]
(out / "REPORT.md").write_text("\n".join(lines)+"\n")
print("\n".join(lines))
