"""A controller for proposed supervised practice. Replays reports, never trains."""

import argparse
import json
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
from random import Random

HERE = Path(__file__).parent
CONFIG = json.loads((HERE / "recipe.json").read_text())
SPLIT = json.loads((HERE / CONFIG["data"]).read_text())["split"]["proposed"]
ARMS = ("written", "feedback", "pause", "omit")
SCHEDULE = CONFIG["schedule"]
BATCH = CONFIG["optimizer"]["accumulate"]
N = SCHEDULE["readiness_examples"]
UPDATES = SCHEDULE["practice_examples"] // BATCH


def validate():
    if CONFIG["status"] != "proposed":
        raise ValueError("This is a dry-run controller only")
    ids = []
    for key in ("practice", "readiness", "comparison"):
        if len(SPLIT[key]) != SCHEDULE[key + "_examples"]:
            raise ValueError(f"Unexpected {key} length")
        ids.extend(SPLIT[key])
    if len(set(ids)) != len(ids):
        raise ValueError("The three splits must be separate")
    if CONFIG["optimizer"]["microbatch"] != 1 or UPDATES * BATCH != len(
        SPLIT["practice"]
    ):
        raise ValueError("Bad accumulation schedule")
    if not 0 < SCHEDULE["mixed"]["switched_per_batch"] < BATCH:
        raise ValueError("Bad switched fraction")
    if not (
        0
        < SCHEDULE["mixed"]["correct_per_arm"]
        <= SCHEDULE["mixed"]["valid_per_arm"]
        <= N
    ):
        raise ValueError("Bad readiness thresholds")
    if SCHEDULE["full"]["passes"] != 1:
        raise ValueError("Schedule supports one final pass")


def rate(branch_update):
    """One based. Continue the branch's counter after copying the common state."""
    if type(branch_update) is not int or branch_update < 1:
        raise ValueError("Invalid update counter")
    a = CONFIG["optimizer"]
    return a["peak_lr"] * min(1, branch_update / a["warmup_updates"])


@dataclass(frozen=True)
class State:
    phase: str = "warmup"
    written: int = 0
    consecutive: int = 0
    mixed: int = 0
    full: int = 0
    reason: str = "Start with both written equations"

    @property
    def arms(self):
        if self.phase == "warmup":
            return ("written",)
        if self.phase in ("mixed", "full"):
            return ARMS
        return ()

    @property
    def aggregate_updates(self):
        return UPDATES * (self.written + len(ARMS) * (self.mixed + self.full))

    @property
    def branch_updates(self):
        return UPDATES * (self.written + self.mixed + self.full)


def batches(state, arm):
    """Pass plan only. Equal order across arms, with no readiness IDs."""
    if arm not in state.arms:
        raise ValueError("Arm unavailable")
    ids = SPLIT["practice"].copy()
    rng = Random(CONFIG["seed"] + state.branch_updates)
    rng.shuffle(ids)
    n = {"warmup": 0, "mixed": SCHEDULE["mixed"]["switched_per_batch"], "full": BATCH}[
        state.phase
    ]
    for start in range(0, len(ids), BATCH):
        selected = set(rng.sample(range(BATCH), n))
        yield [
            (i, arm if j in selected else "written")
            for j, i in enumerate(ids[start : start + BATCH])
        ]


def monitor(metrics):
    """Never treat a nonfinite measurement as a signal to change difficulty."""
    if not metrics or any(
        type(v) not in (int, float) or not isfinite(v) or v < 0
        for v in metrics.values()
    ):
        raise ValueError("Halt and inspect invalid training measurements")


def check(scores):
    """Use only readiness IDs and one result per question."""
    if len(scores) != N or set(scores) != set(SPLIT["readiness"]):
        raise ValueError("Missing or unauthorized readiness ID")
    if any(v not in ("correct", "wrong", "invalid") for v in scores.values()):
        raise ValueError("Unknown score label")
    valid = sum(v != "invalid" for v in scores.values())
    correct = sum(v == "correct" for v in scores.values())
    return valid, correct


def advance(state, results):
    if not state.arms or set(results) != set(state.arms):
        raise ValueError("Unexpected report, no action permitted")
    if state.phase == "full":
        # No decisions based on the final comparison. Allow a check only once.
        if any(v is not None for v in results.values()):
            raise ValueError("Final pass requires completion only")
        return State(
            "complete",
            state.written,
            state.consecutive,
            state.mixed,
            1,
            "Lock the checkpoint before scoring the comparison set",
        )
    counts = {arm: check(s) for arm, s in results.items()}
    if state.phase == "warmup":
        rule = SCHEDULE["warmup"]
        valid, correct = counts["written"]
        good = valid >= rule["valid"] and correct >= rule["correct"]
        run = state.consecutive + 1 if good else 0
        w = state.written + 1
        if run >= rule["consecutive"]:
            return State(
                "mixed", w, run, reason="Copy model and optimizer to all four versions"
            )
        if w >= rule["max_passes"]:
            return State("stopped", w, run, reason="Written readiness missed")
        return State("warmup", w, run, reason="Repeat written practice")
    rule = SCHEDULE["mixed"]
    m = state.mixed + 1
    if all(
        valid >= rule["valid_per_arm"] and correct >= rule["correct_per_arm"]
        for valid, correct in counts.values()
    ):
        return State(
            "full",
            state.written,
            state.consecutive,
            m,
            reason="One matched pass at the final setting",
        )
    if m >= rule["max_passes"]:
        return State(
            "stopped",
            state.written,
            state.consecutive,
            m,
            reason="Mixed readiness missed twice",
        )
    return State(
        "mixed",
        state.written,
        state.consecutive,
        m,
        reason="Repeat once for every version",
    )


def mock_scores(valid, correct):
    if not 0 <= correct <= valid <= N:
        raise ValueError("Invalid case counts")
    return dict(
        zip(
            SPLIT["readiness"],
            ["correct"] * correct
            + ["wrong"] * (valid - correct)
            + ["invalid"] * (N - valid),
            strict=True,
        )
    )


def simulate(sequence):
    state = State()
    steps = []
    for example in sequence:
        counts = {
            k: None if v is None else list(v)
            for k, v in zip(state.arms, example, strict=True)
        }
        by_arm = {
            arm: (None if value is None else mock_scores(*value))
            for arm, value in counts.items()
        }
        before = state.phase
        state = advance(state, by_arm)
        steps.append(
            dict(
                phase=before,
                simulated_valid_and_correct=counts,
                next=state.phase,
                reason=state.reason,
                updates=state.aggregate_updates,
            )
        )
    return dict(final=asdict(state), steps=steps)


def scenarios():
    good = [(28, 16)]
    miss = [(27, 16)]
    steady = [(24, 14)] * 4
    retry = [(24, 14), (23, 12), (24, 14), (24, 14)]
    finish = [None] * 4
    return dict(
        source="Simulated inputs only. No training or model performance data.",
        shortest=simulate([good, good, steady, finish]),
        repeat=simulate([miss, good, good, retry, steady, finish]),
        written_stop=simulate([good, miss, good]),
        mixed_stop=simulate([good, good, retry, retry]),
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--out", type=Path)
    args = a.parse_args()
    validate()
    data = scenarios()
    if args.out:
        args.out.write_text(json.dumps(data, indent=2) + "\n")
    else:
        if data != json.loads((HERE / "pace-examples.json").read_text()):
            raise ValueError("Scenario mismatch")
    print(data["source"])
    for k in ("shortest", "repeat", "written_stop", "mixed_stop"):
        print(k, data[k]["steps"][-1]["next"], data[k]["steps"][-1]["updates"])
