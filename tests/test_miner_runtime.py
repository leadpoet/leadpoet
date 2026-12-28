"""Offline runtime tests. No model downloads, GPU work or network."""
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from tools.miner_training import runtime as r
from tools.miner_training import replay
from tools.miner_training import benchmark
from tools.miner_training import results

RealBackend = r._Backend


class Backend:
    def __init__(self, base, parent, candidate, reference):
        self.hashes = {"default": parent.decode(), "candidate": candidate.decode()}
        self.calls = []

    def fingerprint(self, name):
        return self.hashes[name]

    def hardware(self):
        return {"name": "test GPU", "uuid": "test-uuid"}

    def synchronize(self):
        pass

    def select(self, arm):
        self.calls.append(("select", arm))
        return nullcontext()

    def encode(self, prompt):
        return [1, 2, 3], [4, 5, 6], 200008

    def decision(self, ids, choices, trace):
        trace["decision_logits"] = [0.0, 1.0, 2.0]
        return "C", 0.7

    def generate(self, ids, end, trace):
        trace["output_ids"].extend([4, end])
        return "A"


@pytest.fixture
def setup(monkeypatch, tmp_path):
    base = tmp_path / "snapshots" / r.REVISION
    base.mkdir(parents=True)
    reference = tmp_path / "reference"
    reference.write_bytes(b"schema")
    parent = tmp_path / "parent"
    parent.write_bytes(b"parent")
    candidate = tmp_path / "candidate"
    candidate.write_bytes(b"candidate")
    identities = dict(base=r.screen.BASE, parent=r.screen.canonical("parent"),
                      adapter=r.screen.canonical("candidate"),
                      reference=r.sha256(b"schema").hexdigest())
    hashes = {b"parent": identities["parent"], b"candidate": identities["adapter"]}
    monkeypatch.setattr(r, "_artifact", lambda path, ref: (hashes[path.read_bytes()].encode(), hashes[path.read_bytes()]))
    monkeypatch.setattr(r, "_Backend", Backend)
    return (base, candidate, parent, reference, identities)


def test_routes_capture_and_hardware(setup):
    runtime = r.Runtime(*setup)
    assert runtime.hardware() == {"name": "test GPU", "uuid": "test-uuid"}
    decision = runtime("base", "decision", "question")
    assert decision["answer"] == "C" and decision["tokens"] == 0
    assert decision["trace"]["usage"] == {"input_tokens": 3, "output_tokens": 0}
    chat = runtime("parent", "chat", "question")
    assert chat["answer"] == "A" and chat["tokens"] == 2
    auto = runtime("candidate", "auto", "question")
    assert auto["trace"]["route"] == "chat"
    assert auto["trace"]["decision_answer"] == "C"
    assert auto["trace"]["output_ids"] == [4, 200008]
    assert auto["trace"]["input_passes"] == ["decision", "chat"]
    assert auto["trace"]["usage"]["input_tokens"] == 6
    runtime.backend.decision = lambda ids, choices, trace: ("B", r.CONFIDENCE)
    assert runtime("candidate", "auto", "question")["trace"]["route"] == "decision"


def test_elapsed_covers_encoding_inference_and_gpu_sync_only(setup, monkeypatch):
    from contextlib import contextmanager

    runtime = r.Runtime(*setup)
    events = []

    @contextmanager
    def select(arm):
        events.append("select")
        try:
            yield
        finally:
            events.append("restore")

    clock = iter((100, 145))

    def tick():
        events.append("clock")
        return next(clock)

    encode = runtime.backend.encode
    generate = runtime.backend.generate

    def encode_logged(prompt):
        events.append("encode")
        return encode(prompt)

    def generate_logged(ids, end, trace):
        events.append("generate")
        return generate(ids, end, trace)

    monkeypatch.setattr(runtime.backend, "select", select)
    monkeypatch.setattr(runtime.backend, "synchronize", lambda: events.append("sync"))
    monkeypatch.setattr(runtime.backend, "encode", encode_logged)
    monkeypatch.setattr(runtime.backend, "generate", generate_logged)
    monkeypatch.setattr(r, "perf_counter_ns", tick)
    result = runtime("candidate", "chat", "question")
    assert result["elapsed_ns"] == 45
    assert events == ["select", "sync", "clock", "encode", "generate", "sync", "clock", "restore"]


def test_failed_inference_still_syncs_without_masking_error(setup, monkeypatch):
    runtime = r.Runtime(*setup)
    sync_calls = []

    def sync():
        sync_calls.append(True)
        if len(sync_calls) == 2:
            raise RuntimeError("GPU sync failed")

    def generate(ids, end, trace):
        trace["output_ids"].append(4)
        raise TimeoutError("inference failed")

    monkeypatch.setattr(runtime.backend, "synchronize", sync)
    monkeypatch.setattr(runtime.backend, "generate", generate)
    with pytest.raises(r.RuntimeFailure) as failure:
        runtime("candidate", "chat", "question")
    assert len(sync_calls) == 2
    assert failure.value.trace["error_type"] == "TimeoutError"
    assert failure.value.trace["sync_error_type"] == "RuntimeError"
    assert failure.value.trace["output_ids"] == [4]


def test_rejects_unredacted_or_changed_identity(setup):
    *paths, identities = setup
    with pytest.raises(ValueError, match="expected"):
        r.Runtime(*paths, {**identities, "cases": {}})
    for field in ("base", "parent", "reference", "adapter"):
        with pytest.raises(ValueError):
            r.Runtime(*paths, {**identities, field: "0" * 64})


def test_loaded_fingerprint_must_match(setup, monkeypatch):
    monkeypatch.setattr(Backend, "fingerprint", lambda self, name: "0" * 64)
    with pytest.raises(ValueError, match="loaded parent"):
        r.Runtime(*setup)


def test_failure_preserves_partial_output(setup):
    runtime = r.Runtime(*setup)

    def truncated(ids, end, trace):
        trace["output_ids"].append(4)
        raise ValueError("truncated")

    runtime.backend.generate = truncated
    with pytest.raises(r.RuntimeFailure) as failure:
        runtime("candidate", "chat", "question")
    trace = failure.value.trace
    assert trace["input_ids"] == [1, 2, 3]
    assert trace["output_ids"] == [4]
    assert trace["usage"]["output_tokens"] == 1
    assert trace["error_type"] == "ValueError"


def test_rejects_bad_arm_lane_and_prompt(setup):
    runtime = r.Runtime(*setup)
    for args in (("other", "chat", "q"), ("base", "other", "q"), ("base", "chat", None)):
        with pytest.raises(r.RuntimeFailure) as failure:
            runtime(*args)
        assert failure.value.trace["output_ids"] == []


def test_snapshot_requires_revision_directory(tmp_path):
    wrong = tmp_path / r.REVISION
    wrong.mkdir()
    with pytest.raises(ValueError, match="snapshot"):
        r._snapshot(wrong)


class FakeTensor:
    def __init__(self, values):
        self.values = values

    def reshape(self, _):
        return self

    def tolist(self):
        return self.values


class FakeBatch:
    def __init__(self, values):
        self.values = values

    def __getitem__(self, key):
        row, selection = key
        assert row == 0
        return FakeTensor(self.values[selection])


def test_backend_generation_captures_completed_and_truncated_stream():
    backend = object.__new__(r._Backend)
    backend.torch = SimpleNamespace(tensor=lambda *a, **kw: None,
                                    ones_like=lambda x: x, inference_mode=nullcontext)
    backend.tokenizer = SimpleNamespace(decode=lambda ids, **kw: repr(ids))
    calls = []

    class Model:
        def generate(self, **kwargs):
            calls.append(kwargs)
            stream = kwargs["streamer"]
            stream.put(FakeTensor([1, 2]))
            stream.put(FakeTensor([4]))
            stream.put(FakeTensor([200008]))
            return FakeBatch([1, 2, 4, 200008])

    backend.model = Model()
    trace = {"output_ids": []}
    assert backend.generate([1, 2], 200008, trace) == "[4]"
    assert trace == {"output_ids": [4, 200008], "output_text": "[4, 200008]"}
    assert calls[0]["do_sample"] is False
    assert calls[0]["max_new_tokens"] == r.MAX_NEW_TOKENS

    class Interrupted:
        def generate(self, **kwargs):
            stream = kwargs["streamer"]
            stream.put(FakeTensor([1, 2]))
            stream.put(FakeTensor([4]))
            raise TimeoutError()

    backend.model = Interrupted()
    trace = {"output_ids": []}
    with pytest.raises(TimeoutError):
        backend.generate([1, 2], 200008, trace)
    assert trace == {"output_ids": [4], "output_text": "[4]"}


def test_backend_generation_requires_end_and_matching_stream():
    backend = object.__new__(r._Backend)
    backend.torch = SimpleNamespace(tensor=lambda *a, **kw: None,
                                    ones_like=lambda x: x, inference_mode=nullcontext)
    backend.tokenizer = SimpleNamespace(decode=lambda ids, **kw: repr(ids))

    class Truncated:
        def generate(self, **kwargs):
            stream = kwargs["streamer"]
            stream.put(FakeTensor([1, 2]))
            stream.put(FakeTensor([4]))
            return FakeBatch([1, 2, 4])

    backend.model = Truncated()
    trace = {"output_ids": []}
    with pytest.raises(ValueError, match="did not finish"):
        backend.generate([1, 2], 200008, trace)
    assert trace["output_ids"] == [4]


@pytest.mark.parametrize("output,accepted", [
    ([4] * 7 + [200008], True),
    ([4] * 8, False),
    ([4] * 8 + [200008], False),
])
def test_eight_token_boundary_preserves_exact_decoded_output(output, accepted):
    backend = object.__new__(r._Backend)
    backend.torch = SimpleNamespace(tensor=lambda *a, **kw: None,
                                    ones_like=lambda x: x, inference_mode=nullcontext)

    def decode(ids, skip_special_tokens):
        assert skip_special_tokens is False
        return repr(ids)

    backend.tokenizer = SimpleNamespace(decode=decode)

    class Model:
        def generate(self, **kwargs):
            assert kwargs["max_new_tokens"] == 8
            stream = kwargs["streamer"]
            stream.put(FakeTensor([1, 2]))
            for token in output:
                stream.put(FakeTensor([token]))
            return FakeBatch([1, 2] + output)

    backend.model = Model()
    trace = {"output_ids": []}
    if accepted:
        assert backend.generate([1, 2], 200008, trace) == repr(output[:-1])
    else:
        with pytest.raises(ValueError, match="did not finish"):
            backend.generate([1, 2], 200008, trace)
    assert trace == {"output_ids": output, "output_text": repr(output)}


@pytest.mark.parametrize("length,values,rounded,answer,route", [
    (1, [1., 3., 1.], [.106507, .786986, .106507], "B", "chat"),
    (257, [6.063791751861572, 1.658354640007019, 4.6274213790893555],
     [.800000011920929, .00976861547678709, .19023142755031586], "A", "chat"),
    (r.MAX_INPUT_TOKENS - 1, [2.5009853839874268, 1.0814564228057861, -2.306044101715088],
     [.7999999523162842, .1934623122215271, .00653767678886652], "A", "decision"),
])
def test_last_position_replays_on_both_sides_of_cutoff(length, values, rounded, answer, route):
    prompt = list(range(length))
    choices = [17, 5, 81]

    class Scores:
        def __getitem__(self, indices):
            assert indices == (0, -1, choices)
            return SimpleNamespace(float=lambda: vector(values))

    def vector(values):
        return SimpleNamespace(cpu=lambda: FakeTensor(values))

    def forward(*, input_ids, attention_mask, use_cache, logits_to_keep):
        assert input_ids == [prompt] and attention_mask == [[1] * length]
        assert logits_to_keep == 1 and not use_cache
        return SimpleNamespace(logits=Scores())

    backend = object.__new__(RealBackend)
    backend.torch = SimpleNamespace(tensor=lambda x, **kw: x, ones_like=lambda x: [[1] * len(x[0])],
                                    inference_mode=nullcontext, softmax=lambda x, dim: vector(rounded))
    backend.model = forward
    trace = {}
    trace["decision_answer"], trace["decision_confidence"] = backend.decision(prompt, choices, trace)
    assert trace["decision_logits"] == values and trace["decision_answer"] == answer
    assert results.auto_route(trace) == route
    # An otherwise close float32 result cannot change the captured route.
    if (max(rounded) >= r.CONFIDENCE) != (route == "decision"):
        with pytest.raises(ValueError, match="inconsistent probabilities"):
            results.auto_route(dict(trace, decision_probabilities=rounded, decision_confidence=max(rounded)))


def test_nonfinite_decision_is_a_failure_with_json_safe_trace():
    import json

    class Logits:
        def __getitem__(self, key):
            return self

        def float(self):
            return self

        def cpu(self):
            return self

        def tolist(self):
            return [float("nan"), 0.0, 1.0]

    backend = object.__new__(r._Backend)
    backend.torch = SimpleNamespace(tensor=lambda *a, **kw: None, ones_like=lambda x: x,
                                    inference_mode=nullcontext, softmax=lambda *a, **kw: Logits())
    backend.model = lambda **kw: SimpleNamespace(logits=Logits())
    trace = {}
    with pytest.raises(ValueError, match="non-finite"):
        backend.decision([1], [2, 3, 4], trace)
    assert trace["decision_logits"][0] == "nan"
    json.dumps(trace, allow_nan=False)


def test_auto_interruption_keeps_both_input_passes_and_partial_output(setup):
    runtime = r.Runtime(*setup)

    def interrupt(ids, end, trace):
        trace["output_ids"].append(9)
        raise KeyboardInterrupt()

    runtime.backend.generate = interrupt
    with pytest.raises(r.RuntimeFailure) as failure:
        runtime("candidate", "auto", "question")
    trace = failure.value.trace
    assert trace["input_passes"] == ["decision", "chat"]
    assert trace["usage"] == {"input_tokens": 6, "output_tokens": 1}
    assert trace["output_ids"] == [9]
    assert trace["error_type"] == "KeyboardInterrupt"


def test_stream_progress_is_available_before_generation_returns(setup):
    runtime = r.Runtime(*setup)
    backend = runtime.backend
    backend.torch = SimpleNamespace(tensor=lambda *a, **kw: None,
                                    ones_like=lambda x: x, inference_mode=nullcontext)
    backend.tokenizer = SimpleNamespace(decode=lambda ids, **kw: repr(ids))

    class Interrupted:
        def generate(self, **kwargs):
            stream = kwargs["streamer"]
            stream.put(FakeTensor([1, 2, 3]))
            stream.put(FakeTensor([4]))
            assert any(event == "tokens" and fields["ids"] == [4] for event, fields in events)
            raise TimeoutError()

    backend.model = Interrupted()
    backend.generate = lambda ids, end, trace: RealBackend.generate(backend, ids, end, trace)
    events = []
    with pytest.raises(r.RuntimeFailure):
        runtime("candidate", "chat", "question", progress=lambda event, fields: events.append((event, fields)))
    assert any(event == "input" and fields["ids"] == [1, 2, 3] for event, fields in events)


def test_supervisor_records_hard_stop_after_killing_child(tmp_path, monkeypatch):
    import multiprocessing
    import time
    from pathlib import Path

    work = {"lease": {"lease": "test", "issued": 0, "expires": time.time() + 60}}
    monkeypatch.setattr(benchmark, "verify_ticket", lambda *a: None)
    monkeypatch.setattr(benchmark, "fresh", lambda *a: None)
    monkeypatch.setattr(benchmark.os, "statvfs", lambda path: SimpleNamespace(f_flag=benchmark.os.ST_RDONLY))
    events = []

    class Child:
        exitcode = None

        def start(self):
            self.alive = True
            (tmp_path / "test" / "0" / "0.progress").write_text('{"event":"tokens","ids":[4]}\n')

        def join(self, timeout=None):
            events.append(("join", timeout))

        def is_alive(self):
            return self.alive

        def kill(self):
            events.append(("kill", None))
            self.alive = False
            self.exitcode = -9

        def close(self):
            pass

    child = Child()
    monkeypatch.setattr(multiprocessing, "get_context", lambda _: SimpleNamespace(Process=lambda **kw: child))
    with pytest.raises(TimeoutError):
        benchmark.supervised_run(work, {"proof": {}}, {}, Path(tmp_path), tmp_path, 0)
    folder = tmp_path / "test" / "0"
    assert (folder / "0.progress").is_file()
    assert (folder / "interruption.json").is_file()
    assert events[1][0] == "kill" and events[2] == ("join", None)


def test_worker_exits_without_printing_private_exception(monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError("private synthetic evidence")

    monkeypatch.setattr(benchmark, "_bind_supervisor", lambda pid: None)
    monkeypatch.setattr(benchmark, "execute", fail)
    with pytest.raises(SystemExit) as exit_info:
        benchmark.run_gpu({}, {}, {}, None, None, 0, 1)
    assert exit_info.value.code == 1
    assert exit_info.value.__suppress_context__


@pytest.mark.parametrize("outcome", ["complete", "invalid_candidate"])
def test_interrupted_pass_cannot_be_settled(tmp_path, monkeypatch, outcome):
    folder = tmp_path / "0"
    folder.mkdir()
    (folder / "interruption.json").write_text('{}')
    pin = r.screen.canonical("fixture")
    work = {"lease": {"lease": "test", "credit": pin, "quote_micros": 0}}
    settlement = dict(lease="test", credit=pin, billed_micros=0, invoice=pin, teardown=pin,
                      terms=results.ZERO, outcome=outcome, adjudication=pin)
    monkeypatch.setattr(results.custody, "verify_capture", lambda *a: pin)
    with pytest.raises(ValueError, match="interrupted"):
        results.closing(work, tmp_path, settlement, {}, None)


@pytest.mark.parametrize("interrupted", [False, True])
def test_real_runtime_progress_survives_failure_or_is_replaced_by_response(setup, tmp_path, monkeypatch, interrupted):
    import json
    import time

    runtime = r.Runtime(*setup)
    backend = runtime.backend
    backend.torch = SimpleNamespace(tensor=lambda *a, **kw: None,
                                    ones_like=lambda x: x, inference_mode=nullcontext)
    backend.tokenizer = SimpleNamespace(decode=lambda ids, **kw: "A" if len(ids) == 1 else "A<|eot|>")

    class Model:
        def generate(self, **kwargs):
            stream = kwargs["streamer"]
            stream.put(FakeTensor([1, 2, 3]))
            stream.put(FakeTensor([4]))
            if interrupted:
                raise TimeoutError()
            stream.put(FakeTensor([r.END_TOKEN]))
            return FakeBatch([1, 2, 3, 4, r.END_TOKEN])

    backend.model = Model()
    backend.generate = lambda ids, end, trace: RealBackend.generate(backend, ids, end, trace)
    monkeypatch.setattr(benchmark, "verify_ticket", lambda *a: None)
    monkeypatch.setattr(benchmark, "fresh", lambda *a: None)
    monkeypatch.setattr(benchmark, "schedule", lambda *a: iter([("case", "candidate", "chat", "question")]))
    work = {"lease": {"lease": "test", "issued": 0, "expires": time.time() + 60, "gpu": runtime.hardware()}}
    run = lambda: benchmark.execute(work, {"proof": {}}, {}, tmp_path, 0, lambda: runtime)
    if interrupted:
        with pytest.raises(r.RuntimeFailure):
            run()
    else:
        run()
    folder = tmp_path / "test" / "0"
    if interrupted:
        path = folder / "0.progress"
        assert path.stat().st_mode & 0o077 == 0
        events = [json.loads(line) for line in path.read_text().splitlines()]
        assert {"event": "tokens", "ids": [4]} in events
        assert {"event": "input", "ids": [1, 2, 3]} in events
        assert (folder / "failure.json").is_file()
        assert not (folder / "complete.json").exists()
    else:
        assert not (folder / "0.progress").exists()
        response = json.loads((folder / "0.response").read_text())
        assert response["raw"]["trace"]["output_ids"] == [4, r.END_TOKEN]
        assert (folder / "complete.json").is_file()


def test_requires_exactly_one_visible_gpu():
    for available, count in ((False, 0), (True, 0), (True, 2)):
        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: available,
                                                       device_count=lambda: count))
        with pytest.raises(ValueError, match="exactly one"):
            r._require_gpu(torch)
    r._require_gpu(SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 1)))


def test_template_date_and_generation_boundary():
    backend = object.__new__(r._Backend)

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["current_date"] == r.CURRENT_DATE
            assert kwargs["reasoning_effort"] == r.EFFORT
            return "prompt"

        def __call__(self, text, **kwargs):
            return {"input_ids": [1, 2] if text.startswith("prompt") else [ord(text)]}

        def convert_tokens_to_ids(self, token):
            return 200008

    backend.tokenizer = Tokenizer()
    assert backend.encode("question") == ([1, 2], [65, 66, 67], 200008)


class ReplayTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == dict(tokenize=False, add_generation_prompt=True,
                              current_date=r.CURRENT_DATE, reasoning_effort=r.EFFORT)
        return "prompt:" + messages[0]["content"]

    def __call__(self, text, **kwargs):
        assert kwargs == dict(add_special_tokens=False)
        if text.startswith("prompt:"):
            assert text.endswith(" to=user<|message|>")
            return {"input_ids": [1, 2, 3]}
        return {"input_ids": [ord(text)]}

    def convert_tokens_to_ids(self, token):
        assert token == "<|eot|>"
        return r.END_TOKEN

    def get_vocab(self):
        return {"a": 65, "b": 66, "c": 67, "end": r.END_TOKEN}

    def decode(self, ids, skip_special_tokens):
        assert skip_special_tokens is False
        return "".join("<|eot|>" if t == r.END_TOKEN else chr(t) for t in ids)


@pytest.fixture
def replay_fixture(tmp_path, monkeypatch):
    from hashlib import sha256

    base = tmp_path / "snapshots" / r.REVISION
    base.mkdir(parents=True)
    for name, data in {"config.json": b"{}", "tokenizer.json": b"trusted tokenizer",
                       "tokenizer_config.json": b"{}", "model.safetensors": b"weights"}.items():
        (base / name).write_bytes(data)
    expected = r.screen.canonical({p.name: sha256(p.read_bytes()).hexdigest() for p in base.iterdir()})
    loaded = []

    def load(directory):
        from pathlib import Path
        folder = Path(directory)
        loaded.append(folder)
        assert {p.name for p in folder.iterdir()} == {"config.json", "tokenizer.json", "tokenizer_config.json"}
        assert (folder / "tokenizer.json").read_bytes() == b"trusted tokenizer"
        return ReplayTokenizer()

    monkeypatch.setattr(replay, "_load_tokenizer", load)
    return tmp_path, base, expected, loaded


def test_cpu_replay_without_weight_shards(replay_fixture):
    import json

    assets, base, expected, loaded = replay_fixture
    hashes, _ = replay.inventory(base)
    (assets / "snapshot.json").write_text(json.dumps({"files": hashes}))
    (base / "model.safetensors").unlink()
    replay.load(assets, expected)
    assert len(loaded) == 1
    (base / "tokenizer_config.json").write_text('{"changed": true}')
    with pytest.raises(ValueError, match="untrusted tokenizer"):
        replay.load(assets, expected)


def test_replay_uses_only_pinned_local_tokenizer_bytes(replay_fixture):
    assets, base, expected, loaded = replay_fixture
    verifier = replay.load(assets, expected)
    assert loaded and loaded[0] != base
    (base / "tokenizer.json").write_bytes(b"changed after verification")
    trace = dict(prompt="question", effort=r.EFFORT, current_date=r.CURRENT_DATE,
                 input_ids=[1, 2, 3], route="chat", output_ids=[65, r.END_TOKEN],
                 output_text="A<|eot|>")
    verifier("question", trace)
    verifier("question", {k: v for k, v in {**trace, "route": "decision", "output_ids": []}.items()
                          if k != "output_text"})


@pytest.mark.parametrize("change", [
    {"input_ids": [1, 2, 4]}, {"input_ids": [True, 2, 3]}, {"prompt": "other"},
    {"effort": "low"}, {"current_date": "yesterday"}, {"output_ids": [999, r.END_TOKEN]},
    {"output_ids": [True, r.END_TOKEN]}, {"output_ids": [-1, r.END_TOKEN]},
    {"output_ids": [65]}, {"output_ids": [r.END_TOKEN, 65, r.END_TOKEN]},
    {"output_ids": [65] * 8 + [r.END_TOKEN]}, {"output_text": "B<|eot|>"},
    {"route": "decision"}, {"route": "other"},
])
def test_replay_rejects_substituted_or_invalid_trace(replay_fixture, change):
    assets, _, expected, _ = replay_fixture
    verifier = replay.load(assets, expected)
    trace = dict(prompt="question", effort=r.EFFORT, current_date=r.CURRENT_DATE,
                 input_ids=[1, 2, 3], route="chat", output_ids=[65, r.END_TOKEN],
                 output_text="A<|eot|>")
    with pytest.raises(ValueError):
        verifier("question", {**trace, **change})


def test_replay_rejects_changed_snapshot_and_links_before_loading(replay_fixture):
    assets, base, expected, loaded = replay_fixture
    (base / "model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="untrusted model snapshot"):
        replay.load(assets, expected)
    assert not loaded
    (base / "model.safetensors").unlink()
    (base / "model.safetensors").symlink_to(base / "config.json")
    with pytest.raises(ValueError, match="unexpected base artifact"):
        replay.load(assets, expected)
    assert not loaded


def test_replay_loader_disables_remote_code_and_network(monkeypatch):
    import sys

    calls = []
    factory = SimpleNamespace(from_pretrained=lambda *args, **kwargs: calls.append((args, kwargs)))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=factory))
    replay._load_tokenizer("/local/tokenizer")
    assert calls == [(("/local/tokenizer",), {"local_files_only": True, "trust_remote_code": False})]


def test_peft_rehydrates_and_switches_real_synthetic_adapters():
    """Exercise actual PEFT state loading on tiny CPU layers when installed."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    safetensors = pytest.importorskip("safetensors.torch")
    from peft import get_peft_model_state_dict
    from transformers import PretrainedConfig

    class MuseGlimmerTextAttention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                setattr(self, name, torch.nn.Linear(8, 8, bias=False))

    class Dummy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList(MuseGlimmerTextAttention() for _ in range(52))
            self.config = PretrainedConfig()

        def prepare_inputs_for_generation(self, *args, **kwargs):
            raise AssertionError("no generation")

        def forward(self, *args, **kwargs):
            raise AssertionError("no model generation")

    source = r.practice.attach(Dummy())

    def export(value):
        with torch.no_grad():
            for name, param in source.named_parameters():
                if ".lora_B." in name:
                    param.fill_(value)
        state = get_peft_model_state_dict(source, save_embedding_layers=False)
        return safetensors.save({k: v.detach().cpu().contiguous() for k, v in state.items()},
                                metadata={"format": "pt"})

    parent, candidate = export(0.1), export(0.2)
    backend = object.__new__(r._Backend)
    backend.model = r._install(Dummy(), parent, candidate)
    backend.state = get_peft_model_state_dict
    backend.save = safetensors.save
    backend.reference = parent
    parent_hash = r.adapter.validate_adapter_bytes(parent, parent).sha256
    candidate_hash = r.adapter.validate_adapter_bytes(candidate, parent).sha256
    assert parent_hash != candidate_hash
    assert backend.fingerprint("default") == parent_hash
    assert backend.fingerprint("candidate") == candidate_hash
    projection = backend.model.base_model.model.layers[0].q_proj
    x = torch.ones(1, 8)
    with torch.inference_mode():
        with backend.select("base"):
            base = projection(x).clone()
        with backend.select("parent"):
            incumbent = projection(x).clone()
        with backend.select("candidate"):
            challenger = projection(x).clone()
    assert not torch.equal(base, incumbent)
    assert not torch.equal(incumbent, challenger)


def test_linux_worker_lifetime_follows_supervisor():
    import subprocess
    import sys

    if sys.platform != "linux":
        pytest.skip("Linux worker boundary")
    # A blocked grandchild inherits stdout. EOF arrives immediately only if
    # the kernel kills it with the parent. The finite sleep bounds a broken test.
    script = """
import os, time
from tools.miner_training.benchmark import _bind_supervisor
pid = os.getpid()
r, w = os.pipe()
if os.fork() == 0:
    os.close(r)
    _bind_supervisor(pid)
    print("bound", flush=True)
    os.write(w, b"!")
    time.sleep(15)
    print("survived")
    os._exit(2)
os.close(w)
os._exit(0 if os.read(r, 1) else 1)
"""
    child = subprocess.run([sys.executable, "-c", script], capture_output=True, timeout=10, check=True)
    assert child.stdout == b"bound\n"
