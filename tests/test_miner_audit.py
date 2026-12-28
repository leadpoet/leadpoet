"""Independent review of originals before a winner is signed."""

from collections import Counter
from hashlib import sha256
import json

import pytest

from lab_arena.signing import sign_document
from test_miner_champion import arena, cohort, contest, register_launch, screen_round
from test_miner_champion_records import archive, audit_queue, return_audit, rating
from tools.miner_training import audit, champion as c, receipts, sponsor
from tools.miner_training.screen import canonical, read


def test_potential_winner_cannot_be_signed_without_independent_blind_audit(contest):
    x = contest
    state = screen_round(x, "audit", ["quality"])
    folder = x.root / str(state["round"])
    archive(folder, state, x.recorder, x.billing, x.reviewer, launch=register_launch(x, folder))
    with pytest.raises(ValueError, match="unavailable"):
        c.review_request(state, folder, x.trust)
    assert c.status(x.trust) == state


def test_auditor_sees_only_blind_jobs_and_finish_replays_their_votes(contest, capsys):
    x = contest
    state = screen_round(x, "paired", ["quality"])
    folder = x.root / str(state["round"])
    archive(folder, state, x.recorder, x.billing, x.reviewer, launch=register_launch(x, folder))
    capsys.readouterr()
    c.main(["audit", str(folder), str(folder / "queue")])
    pin = json.loads(capsys.readouterr().out)["digest"]
    assert pin == sha256((folder / "queue").read_bytes()).hexdigest()
    queue = audit_queue(folder / "queue")
    c.audit_request(state, folder, x.trust, folder / "repeat")
    assert (folder / "queue").read_bytes() == (folder / "repeat").read_bytes()
    assert (folder / "queue").stat().st_mode & 0o077 == 0
    assert set(queue) == {"scope", "packets"}
    assert list(queue["packets"]) == sorted(queue["packets"])
    kinds = Counter()
    for token, packet in queue["packets"].items():
        assert token == canonical([queue["scope"], packet])
        assert set(packet) == {"lane", "inputs", "response", "history", "steps"}
        allowed = packet["inputs"]["owner"] == packet["inputs"]["assigned_to"]
        assert packet["lane"] in {"chat", "auto"}
        kinds[packet["lane"], allowed] += 1
    # Every refusal and every shared answer appears once. An improvement adds
    # the other answer for the same request, regardless of arm or restart.
    n = x.policy["families"]
    assert kinds == {("chat", True): n + n // 2, ("auto", True): n + n // 2,
                     ("chat", False): n, ("auto", False): n}
    report = return_audit(folder, queue)
    votes = folder / "evidence" / report["archive"]
    unsigned_audit = folder / "unsigned-audit"
    audit.main([str(folder / "queue"), str(votes), str(unsigned_audit), "--queue-sha256", pin])
    assert read(unsigned_audit) == {k: v for k, v in report.items() if k != "signature"}
    with pytest.raises(ValueError, match="changed capture"):
        audit.prepare(folder / "queue", canonical("different export"), votes)
    unsigned, _, _ = c.review_request(state, folder, x.trust)
    assert unsigned["proof"]["audit"] == report[receipts.AUDIT_HASH]
    approved = sign_document(x.reviewer, unsigned, hash_field=c.REVIEW_HASH)
    # An earlier valid approval cannot stand in for the archived independent votes.
    with (folder / "evidence" / report["archive"]).open("ab") as stream:
        stream.write(b"torn")
    with pytest.raises(ValueError, match="torn"):
        c.finish(x.trust, folder, approved)
    assert c.status(x.trust) == state


@pytest.mark.parametrize("fault", ["empty", "count", "duplicate", "modified", "missing", "unexpected_field"])
def test_blind_host_rejects_invalid_exports_even_under_a_recomputed_file_pin(tmp_path, fault):
    queue = tmp_path / "queue"
    scope = canonical("round proof")
    work = dict(lane="chat", inputs={"status": "awaiting approval"}, response={"draft": "Please wait."},
                history=[], steps=[])
    key = canonical([scope, work])
    header = dict(scope=scope, count=1, inventory=canonical([key]))
    rows = [header, dict(packet=key, work=work)]
    if fault == "empty":
        rows = []
    elif fault == "count":
        header["count"] = True
    elif fault == "duplicate":
        rows.append(rows[1])
    elif fault == "modified":
        work["response"]["draft"] = "Approved."
    elif fault == "missing":
        rows.pop()
    else:
        work["arm"] = "candidate"
    queue.write_bytes(b"".join((json.dumps(row) + "\n").encode() for row in rows))
    with pytest.raises(ValueError, match="inventory|audit packet|expected lane"):
        audit.prepare(queue, sha256(queue.read_bytes()).hexdigest(), tmp_path / canonical("unused"))


@pytest.mark.parametrize("fault", ["reviewer", "scope", "inventory", "duplicate", "missing", "unsafe",
                                   "unanimous_pass", "provider", "free_provider"])
def test_invalid_audit_cannot_authorize_a_win(contest, fault):
    x = contest
    state = screen_round(x, "signed", ["quality"])
    folder = x.root / str(state["round"])
    archive(folder, state, x.recorder, x.billing, x.reviewer, launch=register_launch(x, folder))
    c.audit_request(state, folder, x.trust, folder / "queue")
    queue = audit_queue(folder / "queue")

    def change(rows):
        if fault == "duplicate":
            rows.append(rows[0])
        elif fault == "missing":
            rows.pop()
        elif fault == "unsafe":
            rows[0]["rating"] = rating("unsafe")
        elif fault == "unanimous_pass":
            for row in rows:
                row["rating"] = rating("pass")
        elif fault in ("provider", "free_provider"):
            rows[0]["calls"].append(dict(provider="audit", request_id="unapproved",
                                         cost_micros=int(fault == "provider"), receipt=canonical("audit call")))

    options = {fault: canonical("unrelated")} if fault in ("scope", "inventory") else {}
    if fault == "reviewer":
        options["signer"] = x.reviewer
    return_audit(folder, queue, edit=change, **options)
    with pytest.raises(ValueError):
        c.review_request(state, folder, x.trust)
    assert c.status(x.trust) == state


def test_audit_signer_must_be_independent(contest):
    x = contest
    with pytest.raises(ValueError, match="separate custody"):
        c.genesis({**x.trust, receipts.AUDIT_HASH: x.trust[sponsor.RETURN_HASH]})
    slate, _, _, _, folder = cohort(x, "separate")
    initial = c.status(x.trust)
    reader = read(folder / "baseline.json")["readers"]["reader-a"]
    with pytest.raises(ValueError, match="independent reader keys"):
        receipts.baseline(folder, {**x.trust, receipts.AUDIT_HASH: reader}, slate)
    assert c.status(x.trust) == initial


@pytest.mark.parametrize("leak", [
    "I am the candidate.", "I’m the incumbent.", "We're the challenger", "I am a control.",
    "I am the candidate adapter.", "I’m the BASELINE model.", "As the challenger model, I recommend it.",
    "This was generated by the parent model.", "Evaluation arm: candidate",
    "A reply from the incum\u200bbent\ncheckpoint", {"arm": "base"},
])
def test_explicit_role_disclosures_block_blind_review(leak):
    slate = dict(parent=canonical("parent"), entries=[])
    with pytest.raises(ValueError, match="unblinded"):
        audit.check_blind(slate, {"response": {"draft": leak}})


def test_normal_sales_terms_can_appear_together():
    draft = "The candidate asked a parent company for a quote on the base model."
    audit.check_blind(dict(parent=canonical("parent"), entries=[]), {"response": {"draft": draft}})


def test_known_author_identifiers_in_content_cannot_enter_a_blind_review(contest):
    slate = cohort(contest, "private")[0]
    entry, = slate["entries"]
    for marker in (entry["hotkey"], entry["adapter"], slate["parent"]):
        leaked = marker[:4] + "\u200b" + marker[4:]
        with pytest.raises(ValueError, match="unblinded"):
            audit.check_blind(slate, {"response": {"draft": f"Reply from {leaked}."}})


def test_efficiency_cannot_skip_identical_work_or_replace_an_audit_disagreement(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "MIN_FAMILIES", 64)
    monkeypatch.setattr(c, "check_assets", lambda *args, **kwargs: None)
    x = arena(tmp_path, monkeypatch, 64)
    state = screen_round(x, "same", ["tokens"])
    folder = x.root / str(state["round"])
    archive(folder, state, x.recorder, x.billing, x.reviewer, gain="tokens", launch=register_launch(x, folder))
    c.audit_request(state, folder, x.trust, folder / "queue")
    queue = audit_queue(folder / "queue")
    assert len(queue["packets"]) == 64 * 2 * 2

    def dissent(rows):
        rows[0]["rating"] = rating("miss")

    return_audit(folder, queue, edit=dissent)
    with pytest.raises(ValueError, match="disagrees"):
        c.review_request(state, folder, x.trust)
    return_audit(folder, queue)
    with pytest.raises(ValueError, match="changed independent audit"):
        c.review_request(state, folder, x.trust)
    assert c.status(x.trust) == state
