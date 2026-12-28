"""Offline validator-owned Glimmer action benchmark. No miner code or network."""
from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
from hashlib import sha256
import math
from pathlib import Path
import threading
from time import perf_counter_ns

from . import adapter, practice, screen

REVISION = screen.BASE.rsplit("@", 1)[1]
CHOICES = ("A", "B", "C")
CONFIDENCE = 0.80
MAX_NEW_TOKENS = 8
MAX_INPUT_TOKENS = 8192
EFFORT = "medium"
CURRENT_DATE = "2026-12-22"
END_TOKEN = 200008


def encode_prompt(tokenizer, prompt):
    """The same validator-owned template is used by inference and CPU replay."""
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False,
        add_generation_prompt=True, current_date=CURRENT_DATE, reasoning_effort=EFFORT)
    # Force the direct answer channel identically in all arms.
    ids = tokenizer(text + " to=user<|message|>", add_special_tokens=False)["input_ids"]
    labels = [tokenizer(c, add_special_tokens=False)["input_ids"] for c in CHOICES]
    end = tokenizer.convert_tokens_to_ids("<|eot|>")
    screen.require(end == END_TOKEN and ids and len(ids) < MAX_INPUT_TOKENS
                   and all(len(x) == 1 for x in labels)
                   and len({x[0] for x in labels}) == len(CHOICES),
                   "unexpected tokenizer or prompt")
    return ids, [x[0] for x in labels], end


def decision_probabilities(logits):
    """Compute the Auto cutoff from the same captured logits on both hosts."""
    peak = max(logits)
    weights = [math.exp(value - peak) for value in logits]
    total = sum(weights)
    return [weight / total for weight in weights]


def decode_output(tokenizer, ids):
    """Preserve special tokens in the captured text, including the end marker."""
    return tokenizer.decode(ids, skip_special_tokens=False)


class RuntimeFailure(RuntimeError):
    """A failed attempt with the raw evidence collected before failure."""

    def __init__(self, message, trace):
        super().__init__(message)
        self.trace = trace


class _Trace(dict):
    """Keep progress callbacks out of the canonical, serializable trace."""

    def __init__(self, progress, **fields):
        super().__init__(fields)
        self.progress = progress


def _checkpoint(trace, event, **fields):
    progress = getattr(trace, "progress", None)
    if progress is not None:
        progress(event, fields)


def _snapshot(path):
    path = Path(path).resolve(strict=True)
    screen.require(path.is_dir() and path.name == REVISION and path.parent.name == "snapshots",
                   "base must be the pinned local snapshot")
    return path


def _artifact(path, reference):
    # Validate and load the same bytes, avoiding a second read of a miner path.
    data = adapter.read_regular_file(adapter._candidate_file_path(Path(path)))
    return data, adapter.validate_adapter_bytes(data, reference).sha256


def _require_gpu(torch):
    screen.require(torch.cuda.is_available() and torch.cuda.device_count() == 1,
                   "exactly one visible CUDA GPU required")


def gpu_identity(torch):
    _require_gpu(torch)
    props = torch.cuda.get_device_properties(0)
    uuid = getattr(props, "uuid", None)
    screen.require(uuid is not None and str(uuid), "CUDA device UUID unavailable")
    return {"name": props.name, "uuid": str(uuid)}


def _install(model, parent, candidate):
    """Install validator-configured adapters using only verified tensor bytes."""
    from safetensors.torch import load
    from peft import set_peft_model_state_dict

    tuned = practice.attach(model)
    tuned.add_adapter("candidate", deepcopy(tuned.peft_config["default"]))
    for name, blob in (("default", parent), ("candidate", candidate)):
        set_peft_model_state_dict(tuned, load(blob), adapter_name=name)
    tuned.eval()
    return tuned


class _Backend:
    """All imports and model loading are local and occur after validation."""

    def __init__(self, base, parent, candidate, reference):
        import torch
        from safetensors.torch import save
        from peft import get_peft_model_state_dict
        from transformers import AutoModelForMultimodalLM, AutoTokenizer

        _require_gpu(torch)
        self.torch = torch
        self.save = save
        self.state = get_peft_model_state_dict
        self.reference = reference
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(base), local_files_only=True, trust_remote_code=False)
        model = AutoModelForMultimodalLM.from_pretrained(
            str(base), local_files_only=True, trust_remote_code=False,
            use_safetensors=True, torch_dtype=torch.bfloat16, device_map={"": 0})
        actual_revision = getattr(model.config, "_commit_hash", None)
        screen.require(actual_revision in (None, REVISION), "base revision mismatch")
        self.model = _install(model, parent, candidate)

    def fingerprint(self, name):
        tensors = self.state(self.model, adapter_name=name, save_embedding_layers=False)
        tensors = {k: v.detach().cpu().contiguous() for k, v in tensors.items()}
        metadata = dict(adapter._parse_safetensors(self.reference).metadata)
        encoded = self.save(tensors, metadata=metadata)
        return adapter.validate_adapter_bytes(encoded, self.reference).sha256

    def hardware(self):
        return gpu_identity(self.torch)

    def synchronize(self):
        self.torch.cuda.synchronize()

    def select(self, arm):
        if arm == "base":
            return self.model.disable_adapter()
        self.model.set_adapter("default" if arm == "parent" else "candidate")
        self.model.eval()
        return nullcontext()

    def encode(self, prompt):
        return encode_prompt(self.tokenizer, prompt)

    def decision(self, ids, choices, trace):
        torch = self.torch
        tokens = torch.tensor([ids], device="cuda")
        with torch.inference_mode():
            # Glimmer slices before the vocabulary projection. Keep the full
            # input context but score only the position that selects the route.
            logits = self.model(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                                logits_to_keep=1, use_cache=False).logits[0, -1, choices].float()
            values = logits.cpu().tolist()
            probs = decision_probabilities(values)
        # JSON has no NaN or Infinity. Preserve their identities in the failure
        # trace and refuse to route on an invalid distribution.
        trace["decision_logits"] = [v if math.isfinite(v) else repr(v) for v in values]
        trace["decision_probabilities"] = [v if math.isfinite(v) else repr(v) for v in probs]
        _checkpoint(trace, "decision", logits=trace["decision_logits"],
                    probabilities=trace["decision_probabilities"])
        screen.require(all(math.isfinite(v) for v in values + probs), "non-finite decision")
        index = max(range(len(probs)), key=probs.__getitem__)
        return CHOICES[index], probs[index]

    def generate(self, ids, end, trace):
        torch = self.torch

        class Capture:
            first = True

            def put(self, value):
                if self.first:
                    self.first = False
                    return
                tokens = value.reshape(-1).tolist()
                trace["output_ids"].extend(tokens)
                _checkpoint(trace, "tokens", ids=tokens)

            def end(self):
                pass

        tokens = torch.tensor([ids], device="cuda")
        try:
            with torch.inference_mode():
                result = self.model.generate(
                    input_ids=tokens, attention_mask=torch.ones_like(tokens),
                    max_new_tokens=MAX_NEW_TOKENS, do_sample=False, num_beams=1, use_cache=True,
                    return_dict_in_generate=False, eos_token_id=end, pad_token_id=end, streamer=Capture())
            generated = result[0, len(ids):].tolist()
            screen.require(generated == trace["output_ids"], "generation capture mismatch")
            screen.require(0 < len(generated) <= MAX_NEW_TOKENS and generated[-1] == end,
                           "generation did not finish")
            return decode_output(self.tokenizer, generated[:-1]).strip()
        finally:
            # Keep the exact tokens and decoded partial output even on timeout/error.
            try:
                trace["output_text"] = decode_output(self.tokenizer, trace["output_ids"])
            except Exception as exc:
                trace["decode_error"] = type(exc).__name__


class Runtime:
    """One isolated serialized runtime. Only redacted identities enter this process."""

    def __init__(self, base_path, candidate_path, parent_path, reference_path, identities):
        screen.fields(identities, "base parent reference adapter")
        screen.require(identities["base"] == screen.BASE, "wrong base")
        for key in ("parent", "reference", "adapter"):
            screen.digest(identities[key])
        base = _snapshot(base_path)
        reference = adapter.read_regular_file(Path(reference_path))
        screen.require(sha256(reference).hexdigest() == identities["reference"], "reference mismatch")
        parent, parent_hash = _artifact(parent_path, reference)
        candidate, candidate_hash = _artifact(candidate_path, reference)
        screen.require(parent_hash == identities["parent"], "parent mismatch")
        screen.require(candidate_hash == identities["adapter"] and candidate_hash != parent_hash,
                       "candidate mismatch")
        self.backend = _Backend(base, parent, candidate, reference)
        screen.require(self.backend.fingerprint("default") == parent_hash, "loaded parent mismatch")
        screen.require(self.backend.fingerprint("candidate") == candidate_hash, "loaded candidate mismatch")
        self._lock = threading.Lock()

    def hardware(self):
        return self.backend.hardware()

    def __call__(self, arm, lane, prompt, *, progress=None):
        trace = _Trace(progress, arm=arm, lane=lane, prompt=prompt, input_ids=[], hidden_ids=[],
                       output_ids=[], input_passes=[], usage={"input_tokens": 0, "output_tokens": 0},
                       effort=EFFORT, current_date=CURRENT_DATE)
        try:
            screen.require(arm in ("base", "parent", "candidate") and lane in screen.LANES,
                           "invalid arm or lane")
            screen.require(isinstance(prompt, str) and len(prompt) <= 65536, "invalid prompt")
            with self._lock, self.backend.select(arm):
                self.backend.synchronize()
                started = perf_counter_ns()
                try:
                    ids, choices, end = self.backend.encode(prompt)
                    trace["input_ids"] = list(ids)
                    _checkpoint(trace, "input", ids=trace["input_ids"])
                    def record_input_pass(route):
                        trace["input_passes"].append(route)
                        trace["usage"]["input_tokens"] += len(ids)
                        _checkpoint(trace, "input_pass", route=route)

                    answer = None
                    if lane in ("decision", "auto"):
                        record_input_pass("decision")
                        answer, confidence = self.backend.decision(ids, choices, trace)
                        trace["decision_answer"] = answer
                        trace["decision_confidence"] = confidence
                        _checkpoint(trace, "decision_route", answer=answer, confidence=confidence)
                    if lane == "chat" or (lane == "auto" and confidence < CONFIDENCE):
                        trace["route"] = "chat"
                        record_input_pass("chat")
                        answer = self.backend.generate(ids, end, trace)
                    else:
                        trace["route"] = "decision"
                    trace["usage"]["output_tokens"] = len(trace["output_ids"])
                except (Exception, KeyboardInterrupt):
                    try:
                        self.backend.synchronize()
                    except (Exception, KeyboardInterrupt) as sync_error:
                        trace["sync_error_type"] = type(sync_error).__name__
                    raise
                self.backend.synchronize()
                elapsed_ns = perf_counter_ns() - started
                return {"answer": answer, "tokens": len(trace["output_ids"]), "trace": trace,
                        "elapsed_ns": elapsed_ns}
        except (Exception, KeyboardInterrupt) as exc:
            trace["usage"]["output_tokens"] = len(trace["output_ids"])
            trace["error_type"] = type(exc).__name__
            raise RuntimeFailure("benchmark attempt failed", trace) from exc
