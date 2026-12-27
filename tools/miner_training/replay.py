"""CPU verification of captured tokens using the pinned local tokenizer only."""
import hashlib
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory

from .runtime import (CURRENT_DATE, EFFORT, MAX_NEW_TOKENS, REVISION,
                      decode_output, encode_prompt)
from .screen import canonical, digest, read, require

# Only these files can reach the tokenizer loader. In particular, neither
# model weights nor Python files are copied into the tokenizer directory.
TOKENIZER_FILES = frozenset({
    "config.json", "tokenizer_config.json", "tokenizer.json", "special_tokens_map.json",
    "added_tokens.json", "chat_template.jinja", "chat_template.json", "vocab.json",
    "merges.txt", "vocab.txt", "tokenizer.model", "spiece.model", "sentencepiece.bpe.model",
})
MAX_TOKENIZER_FILE = 512 * 1024 * 1024


def inventory(base, *, keep=False, manifest=None):
    """Hash the full model or verify a replay-only subset against a pinned manifest."""
    base = Path(base)
    require(base.is_dir() and not base.is_symlink(), "expected immutable model directory")
    hashes, files = {}, {}
    paths = base.iterdir() if manifest is None else (base / k for k in TOKENIZER_FILES.intersection(manifest))
    for path in sorted(paths):
        require(path.suffix in (".json", ".safetensors", ".jinja", ".model", ".txt")
                and not path.is_symlink() and path.is_file(), "unexpected base artifact")
        flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
        try:
            with os.fdopen(os.open(path, flags), "rb") as stream:
                info = os.fstat(stream.fileno())
                require(stat.S_ISREG(info.st_mode), "unexpected base artifact")
                if keep and path.name in TOKENIZER_FILES:
                    require(info.st_size <= MAX_TOKENIZER_FILE, "tokenizer file too large")
                    data = stream.read(MAX_TOKENIZER_FILE + 1)
                    require(len(data) <= MAX_TOKENIZER_FILE, "tokenizer file too large")
                    files[path.name] = data
                    hashes[path.name] = hashlib.sha256(data).hexdigest()
                else:
                    hashes[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
        except OSError as exc:
            raise ValueError("unavailable base artifact") from exc
    if manifest is not None:
        require(all(manifest[k] == h for k, h in hashes.items()), "untrusted tokenizer")
        hashes = manifest
    require("config.json" in hashes and any(n.endswith(".safetensors") for n in hashes),
            "missing base files")
    return hashes, files


def _load_tokenizer(directory):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(directory), local_files_only=True, trust_remote_code=False)


class _Verifier:
    def __init__(self, directory, tokenizer):
        # Keep the private directory alive for tokenizers that read lazily.
        self.directory = directory
        self.tokenizer = tokenizer
        self.vocabulary = set(tokenizer.get_vocab().values())

    def __call__(self, prompt, trace):
        require(isinstance(prompt, str) and len(prompt) <= 65536 and type(trace) is dict,
                "invalid replay request")
        require(trace.get("prompt") == prompt and trace.get("effort") == EFFORT
                and trace.get("current_date") == CURRENT_DATE, "replay prompt mismatch")
        ids, _, end = encode_prompt(self.tokenizer, prompt)
        captured = trace.get("input_ids")
        require(type(captured) is list and all(type(t) is int for t in captured)
                and captured == ids, "replay input mismatch")
        out = trace.get("output_ids")
        require(type(out) is list and all(type(t) is int and t in self.vocabulary for t in out),
                "replay output token outside vocabulary")
        route = trace.get("route")
        if route == "decision":
            require(not out and "output_text" not in trace, "unexpected decision output")
        else:
            require(route == "chat" and 2 <= len(out) <= MAX_NEW_TOKENS
                    and out[-1] == end and end not in out[:-1], "invalid chat output tokens")
            require(trace.get("output_text") == decode_output(self.tokenizer, out),
                    "replay output text mismatch")


def load(assets, expected_snapshot):
    """Load a verified local tokenizer. No model, GPU, network or remote code."""
    base = Path(assets) / "snapshots" / REVISION
    index = Path(assets) / "snapshot.json"
    manifest = read(index)["files"] if index.exists() else None
    hashes, files = inventory(base, keep=True, manifest=manifest)
    require(canonical(hashes) == digest(expected_snapshot), "untrusted model snapshot")
    require("tokenizer_config.json" in files or "tokenizer.json" in files, "missing tokenizer files")
    directory = TemporaryDirectory(prefix="sn71-tokenizer-")
    try:
        for name, data in files.items():
            (Path(directory.name) / name).write_bytes(data)
        return _Verifier(directory, _load_tokenizer(directory.name))
    except BaseException:
        directory.cleanup()
        raise
