"""Private intake uses signed, independently ordered offers and local assets."""

from hashlib import sha256
import json
from types import SimpleNamespace

from bittensor_wallet import Keypair
import pytest

from test_miner_adapter import _bf16, _entries, _pack, _valid_pair
from tools.miner_training import adapter, entry, intake, screen, sponsor


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True))
    return sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def sample(tmp_path, request):
    root = tmp_path / "private"
    root.mkdir(mode=0o700)
    candidate, reference = _valid_pair(value=.25)
    parent, _ = _valid_pair(value=.12)
    for name, blob in (("reference", reference), ("parent", parent)):
        directory = root / name
        directory.mkdir()
        (directory / adapter.ADAPTER_FILENAME).write_bytes(blob)
    protocol = screen.canonical("unique test round")
    parent_id = adapter.validate_adapter_bytes(parent, reference).sha256
    offers = []
    for name, value in (("//Alice", .25), ("//Bob", .5)):
        wallet = Keypair.create_from_uri(name)
        candidate, _ = _valid_pair(value=value)
        recipe = root / "recipe-input.json"
        manifest = dict(base=screen.BASE, parent=parent_id, trainer_sha256=screen.canonical("trainer"),
                        data_sha256=screen.canonical("data"), settings_sha256=screen.canonical("settings"))
        if hasattr(request, "param"):
            manifest.update(request.param)
        put(recipe, manifest)
        path = root / "candidate-input" / adapter.ADAPTER_FILENAME
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(candidate)
        reveal, sealed = entry.prepare(path, root / "reference" / adapter.ADAPTER_FILENAME,
                                       protocol, wallet.ss58_address, recipe)
        offer = sponsor.offer(wallet, protocol, sealed, screen.canonical(name), 1000)
        offers.append(offer)
        folder = root / offer["lease"]
        (folder / "candidate").mkdir(parents=True)
        (folder / "candidate" / adapter.ADAPTER_FILENAME).write_bytes(candidate)
        (folder / "recipe.json").write_bytes(recipe.read_bytes())
        put(folder / "reveal.json", reveal)
    ledger = dict(protocol=protocol, reference=sha256(reference).hexdigest(),
                  parent=parent_id, offers=offers)
    pin = put(root / "ledger.json", ledger)
    return SimpleNamespace(root=root, ledger=ledger, pin=pin)


@pytest.mark.parametrize("sample", [{"parent": screen.canonical("stale")}, {"extra": 1}], indirect=True)
def test_signed_but_out_of_scope_recipe_does_not_reach_the_slate(sample):
    with pytest.raises(ValueError, match="recipe scope|expected base"):
        intake.prepare(sample.root, sample.pin)
    assert not (sample.root / "slate.json").exists()


def test_prepares_ordered_slate_once(sample):
    digest = intake.prepare(sample.root, sample.pin)
    output = sample.root / "slate.json"
    assert digest == sha256(output.read_bytes()).hexdigest()
    assert output.stat().st_mode & 0o077 == 0
    slate = json.loads(output.read_bytes())
    assert slate["offers"] == sample.ledger["offers"]
    assert [e["hotkey"] for e in slate["entries"]] == [o["sealed"]["hotkey"] for o in slate["offers"]]
    with pytest.raises(FileExistsError):
        intake.prepare(sample.root, sample.pin)
    assert sha256(output.read_bytes()).hexdigest() == digest


def test_reparameterized_update_is_not_new_in_a_later_cohort(sample, tmp_path):
    intake.prepare(sample.root, sample.pin)
    slate = screen.read(sample.root / "slate.json")
    prior = tmp_path / "prior"
    lease = screen.canonical("former lease")
    folder = prior / lease / "candidate"
    folder.mkdir(parents=True)
    path = folder / adapter.ADAPTER_FILENAME
    # Negating both factors changes every tensor but leaves their product unchanged.
    original, reference = _valid_pair(value=-.25)
    pin = adapter.validate_adapter_bytes(original, reference).sha256
    assert pin not in {row["adapter"] for row in slate["entries"]}
    intake.check_assets(sample.root, slate)
    path.write_bytes(original)
    with pytest.raises(ValueError, match="equivalent update"):
        intake.check_assets(sample.root, slate, exposed=[(prior, lease, pin)])
    distinct, _ = _valid_pair(value=.75)
    path.write_bytes(distinct)
    with pytest.raises(ValueError, match="exposed adapter changed"):
        intake.check_assets(sample.root, slate, exposed=[(prior, lease, pin)])
    other = adapter.validate_adapter_bytes(distinct, reference).sha256
    intake.check_assets(sample.root, slate, exposed=[(prior, lease, other)])
    path.unlink()
    with pytest.raises((OSError, ValueError)):
        intake.check_assets(sample.root, slate, exposed=[(prior, lease, other)])


@pytest.mark.parametrize("case", ["pin", "signature", "duplicate", "reveal", "candidate",
                                  "recipe", "reference", "parent", "symlink", "extra", "privacy"])
def test_rejects_invalid_intake_without_output(sample, case):
    root, ledger, pin = sample.root, sample.ledger, sample.pin
    first, second = (root / item["lease"] for item in ledger["offers"])
    if case == "pin":
        pin = "0" * 64
    elif case == "signature":
        ledger["offers"][0]["signature"] = "0" * 128
        pin = put(root / "ledger.json", ledger)
    elif case == "duplicate":
        ledger["offers"][1] = ledger["offers"][0]
        pin = put(root / "ledger.json", ledger)
    elif case == "reveal":
        (first / "reveal.json").write_bytes((second / "reveal.json").read_bytes())
    elif case == "candidate":
        (first / "candidate" / adapter.ADAPTER_FILENAME).write_bytes(
            (second / "candidate" / adapter.ADAPTER_FILENAME).read_bytes())
    elif case == "recipe":
        (first / "recipe.json").write_text("{}")
    elif case in ("reference", "parent"):
        (root / case / adapter.ADAPTER_FILENAME).write_bytes(b"corrupt")
    elif case == "symlink":
        (first / "recipe.json").unlink()
        (first / "recipe.json").symlink_to(second / "recipe.json")
    elif case == "extra":
        (first / "candidate" / "adapter_config.json").write_text("{}")
    elif case == "privacy":
        root.chmod(0o755)
    with pytest.raises((ValueError, OSError)):
        intake.prepare(root, pin)
    assert not (root / "slate.json").exists()


def test_rejects_directory_symlink(sample):
    root = sample.root
    first = root / sample.ledger["offers"][0]["lease"]
    second = root / sample.ledger["offers"][1]["lease"]
    first.rename(root / "original")
    first.symlink_to(second, target_is_directory=True)
    with pytest.raises(OSError):
        intake.prepare(root, sample.pin)
    assert not (root / "slate.json").exists()


def test_rejects_duplicate_json_keys(sample):
    raw = (sample.root / "ledger.json").read_bytes()
    raw = b'{"protocol":"bad",' + raw[1:]
    (sample.root / "ledger.json").write_bytes(raw)
    with pytest.raises(ValueError, match="duplicate JSON key"):
        intake.prepare(sample.root, sha256(raw).hexdigest())
    assert not (sample.root / "slate.json").exists()


def test_rejects_parent_replay(sample):
    root, ledger = sample.root, sample.ledger
    first = root / ledger["offers"][0]["lease"]
    reveal = json.loads((first / "reveal.json").read_bytes())
    ledger["parent"] = reveal["adapter"]
    (root / "parent" / adapter.ADAPTER_FILENAME).write_bytes(
        (first / "candidate" / adapter.ADAPTER_FILENAME).read_bytes())
    pin = put(root / "ledger.json", ledger)
    with pytest.raises(ValueError, match="parent replay"):
        intake.prepare(root, pin)
    assert not (root / "slate.json").exists()


@pytest.mark.parametrize("source", ["parent", "peer", "zero"])
def test_rejects_freshly_signed_equivalent_update(sample, source):
    root, ledger = sample.root, sample.ledger
    # Doubling A and halving B preserves the exact update, including in BF16.
    value = .12 if source == "parent" else .25
    tensors = _entries(value=2 * value)
    for name, item in tensors.items():
        if name.endswith(".lora_B.weight"):
            row = [_bf16(value / 4)] * 8
            if source == "zero":
                row[4:] = [_bf16(-value / 4)] * 4
            item[2] = b"".join(row) * 4
    old = ledger["offers"][1]
    folder = root / old["lease"]
    path = folder / "candidate" / adapter.ADAPTER_FILENAME
    path.write_bytes(_pack(tensors, metadata={"format": "pt"}))
    wallet = Keypair.create_from_uri("//Bob")
    reveal, sealed = entry.prepare(path, root / "reference" / adapter.ADAPTER_FILENAME,
                                   ledger["protocol"], wallet.ss58_address, folder / "recipe.json")
    first = root / ledger["offers"][0]["lease"] / "reveal.json"
    assert reveal["adapter"] not in (ledger["parent"], screen.read(first)["adapter"])
    put(folder / "reveal.json", reveal)
    replacement = sponsor.offer(wallet, ledger["protocol"], sealed, screen.canonical("//Bob"), 1000)
    ledger["offers"][1] = replacement
    folder.rename(root / replacement["lease"])
    pin = put(root / "ledger.json", ledger)
    with pytest.raises(ValueError, match="equivalent|zero update"):
        intake.prepare(root, pin)
    assert not (root / "slate.json").exists()


def test_offer_cannot_be_replayed_in_another_protocol(sample):
    sample.ledger["protocol"] = screen.canonical("different round")
    pin = put(sample.root / "ledger.json", sample.ledger)
    with pytest.raises(ValueError, match="bad GPU offer"):
        intake.prepare(sample.root, pin)
    assert not (sample.root / "slate.json").exists()


def test_sales_comparison_bound_to_intake_and_sponsor(sample):
    from tools.miner_training import sales1000

    pin = intake.prepare(sample.root, sample.pin)
    slate = screen.read(sample.root / "slate.json")
    for offer, reveal in zip(slate["offers"], slate["entries"], strict=True):
        job = sales1000.prepare(slate, pin, offer["lease"])
        assert job["candidate"] == reveal["adapter"] and job["parent"] == slate["parent"]
        assert job["route"] == "chat" and not job["authorized"]
    with pytest.raises(ValueError, match="wrong sponsor"):
        sales1000.prepare(slate, pin, screen.canonical("other"))
    slate["entries"].reverse()
    with pytest.raises(ValueError, match="unexpected slate"):
        sales1000.prepare(slate, pin, offer["lease"])
    with pytest.raises(ValueError, match="bad reveal"):
        sales1000.prepare(slate, screen.canonical(slate), offer["lease"])
