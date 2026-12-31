"""Validate the research desk and compare the pilot chart to the scored records."""
import csv
import json
from datetime import date
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parents[1]


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def validate(data):
    date.fromisoformat(data["updated"])
    require(data["version"] == 1 and data["mission"], "Missing mission or unsupported schema")
    decisions = {d["id"]: d for d in data["decisions"]}
    work = {t["id"]: t for t in data["work"]}
    require(data["focus"] in decisions, "Unknown focus")
    for group in ("decisions", "work", "experiments", "reading"):
        keys = set()
        for row in data[group]:
            key = row["title"] if group == "reading" else row["id"]
            require(key and key not in keys, f"Duplicate or absent ID {key}")
            keys.add(key)
            path = (root / row["source"]).resolve()
            require(path.is_relative_to(root) and path.is_file(), f"Missing source {path}")
    for d in decisions.values():
        require(d["status"] in {"Proposed","Approved","Paused","Deferred","Closed"}, d["id"])
        require(all(d[k].strip() for k in ("owner","reason","next","revisit","title")), d["id"])
    for t in work.values():
        require(t["decision"] in decisions and t["owner"] and t["action"], t["id"])
        require(t["state"] in {"Planned","Active","Running","Reviewed","Blocked"}, t["id"])
        if t["state"] in {"Active","Running"}:
            require(t["decision"] == data["focus"], "Active work outside focus")
            require(all(work[n]["state"] == "Reviewed" for n in t["needs"]), "Unmet dependency")
        if t["state"] == "Running":
            d = decisions[t["decision"]]
            require(d["status"] == "Approved" and d.get("reviewer") and d.get("budget")
                    and d.get("protocol") and (root / d["protocol"]).is_file(), "Unreviewed run")
    def visit(k, chain):
        require(k in work and k not in chain, f"Missing or circular dependency {k}")
        for n in work[k]["needs"]:
            visit(n, chain | {k})
    for key in work:
        visit(key, set())
    for e in data["experiments"]:
        require("decision" not in e or e["decision"] in decisions, "Unknown decision")
        require(all(e[k] for k in ("scope","test","interval","limit","cost")), e["id"])
    pilot = next(e for e in data["experiments"] if e["id"] == "E02")
    with (root / "latent-training/scores.csv").open() as f:
        scores = list(csv.DictReader(f))
    require(len(pilot["seeds"]) == len(pilot["gains"]) == 8 and len(set(pilot["seeds"])) == 8, "Bad seeds")
    for seed, gain in zip(pilot["seeds"], pilot["gains"]):
        group = [r for r in scores if int(r["seed"]) == seed]
        require(len(group) == len({r["family"] for r in group}) == 32, "Bad family count")
        expected = mean(float(r["answer_loss"]) - float(r["lesson_loss"]) for r in group)
        require(abs(expected - gain) < 1e-8, f"Pilot value differs at seed {seed}")


if __name__ == "__main__":
    validate(json.loads((root / "research/desk.json").read_text()))
    print("Research desk checks passed.")
