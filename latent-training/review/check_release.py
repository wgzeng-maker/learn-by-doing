"""Recheck whole-question matches in four local files from the pinned public release."""

import argparse
import hashlib
import unicodedata
from pathlib import Path

import pyarrow.parquet as pq

HASHES = {
    "DAPO-Math-17k-en-train": "6f0bc38023dc691533841d37f31a267acd3f277b60fc8746cc85b6493aa04726",
    "Math-500-test": "eb0273016da5005a67176eddf1ee34910d0624db3593f5cf85ede32873208800",
    "GSM8k-Aug-oss-dup-all": "3766e3a83cd82ddd686392d8bc6ef6f262821490a09b694b2caed44f1a482501",
    "GSM8k-Aug-test": "fd36cfb91155f2fd3b53ae3b0377543b9f92dfec20ada81835b4e39902689add",
}


def digest(text):
    return hashlib.sha256(text.encode()).digest()


def records(root, name):
    file = root / (name + ".parquet")
    with file.open("rb") as fh:
        if hashlib.file_digest(fh, "sha256").hexdigest() != HASHES[name]:
            raise ValueError(f"file differs from release: {name}")
    for batch in pq.ParquetFile(file).iter_batches(
        columns=["extra_info.question", "prompt", "reward_model.ground_truth"],
        batch_size=4096,
    ):
        for row in batch.to_pylist():
            text = row["extra_info"]["question"]
            if "Math" in name:
                assert text == row["prompt"][1]["content"]
            normalized = "".join(unicodedata.normalize("NFKC", text).casefold().split())
            yield digest(text), digest(normalized), row["reward_model"]["ground_truth"]


def compare(root, train, test):
    unique = set()
    equivalents = {}
    for n, (key, norm, truth) in enumerate(records(root, train), 1):
        unique.add(key)
        equivalents.setdefault(norm, set()).add(truth)
    print(train, n, "rows", len(unique), "distinct", len(equivalents), "normalized")
    exact = []
    rough = []
    for i, (key, norm, truth) in enumerate(records(root, test)):
        if key in unique:
            exact.append(i)
        if norm in equivalents:
            assert equivalents[norm] == {truth}
            rough.append(i)
    print(test, i + 1, "rows. Exact indices", exact, "normalized indices", rough)
    return exact, rough


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    math = compare(root, "DAPO-Math-17k-en-train", "Math-500-test")
    gsm = compare(root, "GSM8k-Aug-oss-dup-all", "GSM8k-Aug-test")
    assert math == ([80, 276], [80, 276, 285, 412])
    assert gsm == ([], [])
