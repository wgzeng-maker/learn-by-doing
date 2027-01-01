"""Verify the proposed answer grammar using only a pinned tokenizer JSON."""

import argparse
import hashlib
from pathlib import Path

from tokenizers import Tokenizer

DIGEST = "4af0b6021b16d8b2e8b75e783099483a1070d25156dc4930b10b4fad4a9219c5"


def check(path):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != DIGEST:
        raise ValueError("tokenizer does not match pinned file")
    tok = Tokenizer.from_file(str(path))

    def ids(s):
        return tok.encode(s, add_special_tokens=False).ids

    assert ids("<think>") == [14023, 771, 29]
    assert ids("</think>") == [524, 27963, 29]
    assert tok.id_to_token(524) == "</"
    suffix = "</think>\n\\boxed{"
    assert ids(suffix) == [524, 27963, 397, 59, 80175, 90]
    answers = []
    for i in range(1, 1000):
        s = str(i)
        a = ids(s)
        assert len(a) == 1 and tok.decode(a) == s
        assert ids(suffix + s + "}") == ids(suffix) + a + [92]
        answers.append(a[0])
    assert len(set(answers)) == 999
    assert len(ids("1000")) > 1
    print("999 distinct one-token answers and fixed wrapper verified.")
    print("Closing prefix", ids(suffix), "42", answers[41], "}", ids("}"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer")
    check(parser.parse_args().tokenizer)
