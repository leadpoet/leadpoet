from hashlib import sha256
import json
from zipfile import ZipFile
import pytest
from scripts.collection_capacity_evidence import published_witness


def test_selects_published_witness_without_requiring_every_job_to_pass(tmp_path):
    batch = "pool-original"
    folder = tmp_path / batch
    folder.mkdir()
    archive = folder / "test.zip"
    jobs = [str(i) for i in range(40)]
    ledger = {}
    with ZipFile(archive, "w") as z:
        for i, j in enumerate(jobs):
            paid = i < 38
            ledger[j] = [
                batch,
                "P9",
                "accepted" if paid else "failed",
                "hash",
                "code_rejected",
                20,
                30 if paid else 0,
            ]
            z.writestr(
                "trajectories/" + j + ".jsonl",
                json.dumps(
                    dict(
                        run_id=j,
                        batch_id=batch,
                        scenario_id="P9",
                        verified_task_pass=False,
                        verified_complete=True,
                        miner_cost_microusd=20,
                        earned_target_microusd=30,
                    )
                ),
            )
    entry = {
        "file": archive.name,
        "archive_sha256": sha256(archive.read_bytes()).hexdigest(),
        "released": jobs[:35],
    }
    index = {batch: {"P9": entry}}
    # A newer, less-published sample cannot displace an older qualified one.
    ledger["new"] = [batch, "other", "accepted", "hash", "accepted", 20, 30]
    groups = [("newer", ["new"] + jobs[1:]), ("earlier", jobs)]
    result = published_witness(groups, ledger, index, tmp_path)
    assert (result["anchor"], result["cohort"], result["paid"], result["released"]) == (
        "earlier",
        40,
        38,
        35,
    )
    entry["held"] = {"0": "quarantine"}
    assert published_witness(groups, ledger, index, tmp_path) is None
    entry.pop("held")
    entry["archive_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="hash mismatch"):
        published_witness(groups, ledger, index, tmp_path)
