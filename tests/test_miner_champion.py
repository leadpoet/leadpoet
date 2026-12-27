"""End-to-end, signed offline tournament with synthetic receipts and no model calls."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import json

from bittensor_wallet import Keypair
import pytest

from lab_arena.signing import LocalSigner, sign_document
from test_miner_champion_records import archive, fixture_pool
from tools.miner_training import champion as c, custody, funding, shadow, sponsor
from tools.miner_training.benchmark import write
from tools.miner_training.screen import canonical, commitment, read


def arena(root, monkeypatch, count):
    spool = root / "ledger"
    spool.mkdir(mode=0o700)
    (spool / "sales.sqlite").touch(mode=0o600)
    monkeypatch.setattr(shadow, "SPOOL", spool)
    monkeypatch.setattr(shadow, "TRUST", root / "trust")
    issuer, recorder, reviewer, billing = (LocalSigner.generate() for _ in range(4))

    def pin(signer):
        return dict(der=signer.public_key_der.hex(), hash=signer.public_key_hash)

    policy = dict(genesis=canonical("genesis"), reference=canonical("reference"), families=count)
    trust = {"champion": policy, sponsor.LEASE_HASH: pin(issuer), sponsor.RETURN_HASH: pin(reviewer),
             custody.PROOF_HASH: pin(recorder), funding.FUND_HASH: pin(billing)}
    write(shadow.TRUST, trust)
    return SimpleNamespace(root=root, trust=trust, policy=policy, issuer=issuer,
                           recorder=recorder, reviewer=reviewer, billing=billing)


@pytest.fixture
def contest(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "MIN_FAMILIES", 12)
    return arena(tmp_path, monkeypatch, 12)


def cohort(x, name, size=1):
    protocol = canonical(["protocol", name])
    parent = c.status(x.trust)["champion"]
    slate = dict(parent=parent, protocol=protocol, reference=x.policy["reference"], entries=[], offers=[])
    for index in range(size):
        wallet = Keypair.create_from_uri(("//Alice", "//Bob")[index])
        adapter = canonical([name, index])
        entry = dict(hotkey=wallet.ss58_address, adapter=adapter, recipe=canonical("recipe"),
                     salt=canonical(["salt", adapter]))
        sealed = dict(hotkey=entry["hotkey"], commitment=commitment(protocol, **entry))
        slate["entries"].append(entry)
        slate["offers"].append(sponsor.offer(wallet, protocol, sealed, canonical(["credit", adapter]), 1000))
    pool = fixture_pool(sponsor.FAMILIES, name + "-discovery")
    holdout = fixture_pool(x.policy["families"], name + "-confirmation")
    with c.ledger(x.trust) as (db, state):
        request = c.request(db, state, x.trust, slate, pool, holdout)
    lock = sign_document(x.issuer, request, hash_field=c.ROUND_HASH)
    return slate, pool, holdout, lock


def screen_round(x, name, gains):
    inputs = cohort(x, name, len(gains))
    draw = c.begin(x.trust, *inputs)
    folder = x.root / name
    for i, gain in enumerate(gains):
        chosen = c.entrant(draw, i)
        archive(folder / chosen["finalist"], chosen, x.recorder, x.billing, gain=gain)
    return c.compare(x.trust, folder, inputs[2])


def closing(x, state, gain):
    folder = x.root / str(state["round"])
    archive(folder, state, x.recorder, x.billing, gain=gain)
    c.main(["review", str(folder), str(folder / "request")])
    review = sign_document(x.reviewer, read(folder / "request"), hash_field=c.REVIEW_HASH)
    write(folder / "signed", review)
    c.main(["finish", str(folder), str(folder / "signed"), str(folder / "result")])
    return read(folder / "result")


def test_two_successive_champions_share_one_lineage(contest, capsys):
    x = contest
    first = screen_round(x, "one", ["tokens", "quality"])
    assert first["finalist"] == canonical(["one", 1])
    assert [r["signals"] for r in first["standings"]] == [["tokens"], ["quality"]]
    win = closing(x, first, "quality")
    assert win["stage"] == "replaced" and win["claims"] == ["quality"]
    second = screen_round(x, "two", ["wall_ms"])
    assert second["plan"]["parent"] == win["champion"] == first["finalist"]
    win2 = closing(x, second, "wall_ms")
    assert win2["champion"] == second["finalist"] and win2["claims"] == ["wall_ms"]
    assert win2["incumbent"] == win["champion"] and win2["round"] == 2
    assert all(not win2[k] for k in ("authorized", "emission_bps", "training", "production"))
    c.main(["status", str(x.root / "current")])
    assert read(x.root / "current") == win2
    assert all(set(json.loads(line)) == {*c.HOLD, "stage", "digest"}
               for line in capsys.readouterr().out.splitlines())
    with pytest.raises(ValueError):
        c.finish(x.trust, x.root / "2", win2["review"])


@pytest.mark.parametrize("gain,expected", [("tokens", "replaced"), ("unsafe", "retained"),
                                            ("none", "retained"), ("quality", "retained"),
                                            ("expensive", "retained")])
def test_only_repeated_signal_can_win(contest, gain, expected):
    x = contest
    state = screen_round(x, "one", ["tokens"])
    result = closing(x, state, gain)
    assert result["stage"] == expected
    assert result["champion"] == (state["finalist"] if expected == "replaced" else x.policy["genesis"])


def test_tied_slate_retains_champion(contest):
    state = screen_round(contest, "one", ["quality", "quality"])
    assert state["stage"] == "retained" and state["reason"] == "tie"
    assert state["champion"] == contest.policy["genesis"]


def test_no_redraw_or_reuse_after_cancellation(contest):
    x = contest
    inputs = cohort(x, "one")

    def start(_):
        try:
            return c.begin(x.trust, *inputs)["stage"]
        except ValueError as exc:
            assert "round in progress" in str(exc)
            return "blocked"

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(start, range(2))) == ["blocked", "discovery"]
    head = c.status(x.trust)
    stop = sponsor.unsigned(dict(previous=canonical(head), incident=canonical("incident")), c.STOP_HASH)
    signed = sign_document(x.issuer, stop, hash_field=c.STOP_HASH)
    assert c.cancel(x.trust, signed)["champion"] == x.policy["genesis"]
    with pytest.raises(ValueError):
        c.cancel(x.trust, signed)
    with pytest.raises(ValueError, match="fresh families"):
        cohort(x, "one")
    with pytest.raises(ValueError, match="wrong round lock"):
        c.begin(x.trust, *cohort(x, "two")[:-1], inputs[-1])
    assert c.status(x.trust)["stage"] == "cancelled"


def test_bad_or_stale_review_keeps_signed_round_open(contest):
    x = contest
    state = screen_round(x, "one", ["quality"])
    folder = x.root / "confirmation"
    archive(folder, state, x.recorder, x.billing)
    review, _, _ = c.review_request(state, folder, x.trust)
    with pytest.raises(ValueError):
        c.finish(x.trust, folder, sign_document(x.issuer, review, hash_field=c.REVIEW_HASH))
    good = sign_document(x.reviewer, review, hash_field=c.REVIEW_HASH)
    with (folder / "run-0.jsonl").open("ab") as archive_file:
        archive_file.write(b"torn")
    with pytest.raises(ValueError, match="torn"):
        c.finish(x.trust, folder, good)
    assert c.status(x.trust) == state


def test_holdout_preflight_and_wrong_incumbent(contest):
    x = contest
    slate, pool, holdout, lock = cohort(x, "one")
    with pytest.raises(ValueError, match="overlapping"):
        c.begin(x.trust, slate, pool, pool, lock)
    with pytest.raises(ValueError, match="incumbent"):
        c.begin(x.trust, dict(slate, parent=canonical("wrong")), pool, holdout, lock)
    state = c.begin(x.trust, slate, pool, holdout, lock)
    assert state["stage"] == "discovery"
    c.main(["entrant", slate["entries"][0]["adapter"], str(x.root / "entrant")])
    assert read(x.root / "entrant") == c.entrant(state, 0)
    with pytest.raises(ValueError, match="mode"):
        c.nominate(x.trust, {}, None, None, None, holdout)
    with pytest.raises((OSError, ValueError)):
        c.compare(x.trust, x.root, holdout)
    assert c.status(x.trust) == state


def test_promising_discovery_never_counts_as_confirmation(contest):
    state = screen_round(contest, "small", ["four_sales", "tokens"])
    assert state["stage"] == "confirmation"
    assert state["finalist"] == canonical(["small", 0])
    assert state["standings"][0]["holm_p"]["quality"] > .05
    result = closing(contest, state, "four_sales")
    assert result["review"]["result"]["qualifies"]["quality"]
    assert result["stage"] == "retained" and result["claims"] == []
