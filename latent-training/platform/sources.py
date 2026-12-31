"""Pinned local inputs. Download only public weights and the training file."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess
from data_audit import DATA_SHA256, SCREEN_SEED, SCREEN_SIZE

MODEL = 'c1899de289a04d12100db370d81485cdf75e47ca'
DATA = '3101c7d5072418e28b9008a6636bde82a006892c'
FILES = {
    'train.jsonl': DATA_SHA256,
    'qwen/config.json': '660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd',
    'qwen/generation_config.json': '2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2',
    'qwen/tokenizer.json': 'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4',
    'qwen/tokenizer_config.json': 'd5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101',
    'qwen/model.safetensors': 'f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b',
}


def verify(path, digest):
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
            raise ValueError(f'Unexpected contents of {path}')


def prepare(root, fetch=False):
    for name, digest in FILES.items():
        path = root / name
        if fetch and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            url = (f'https://huggingface.co/Qwen/Qwen3-0.6B/resolve/{MODEL}/{path.name}'
                   if name.startswith('qwen/') else
                   f'https://raw.githubusercontent.com/openai/grade-school-math/{DATA}/grade_school_math/data/train.jsonl')
            partial = path.with_suffix(path.suffix + '.part')
            subprocess.run(['curl', '-fSL', '--retry', '3', '-C', '-', url, '-o', str(partial)], check=True)
            verify(partial, digest)
            partial.rename(path)
        verify(path, digest)
    rows = [json.loads(line) for line in (root / 'train.jsonl').read_bytes().splitlines()]
    ids = random.Random(SCREEN_SEED).sample(range(len(rows)), SCREEN_SIZE)
    return rows, ids


def load(root, threads=4):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    tok = AutoTokenizer.from_pretrained(root / 'qwen', local_files_only=True, padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(
        root / 'qwen', local_files_only=True, dtype=torch.float32, attn_implementation='sdpa'
    ).eval().requires_grad_(False)
    return model, tok


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--fetch', action='store_true')
    args = parser.parse_args()
    data, screen = prepare(args.root, args.fetch)
    print(f'Verified checkpoint and {len(data)} questions. {len(screen)} development IDs.')
