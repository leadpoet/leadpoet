"""Report which permitted validators submitted an older epoch's weights. Read-only.

SN71 reveals committed weights one epoch later. A validator that copies weights
already revealed on chain therefore submits an older vector. When the current
allocation rises, that lowers the miner's paid share.

For each recent epoch boundary, this tool compares every permitted validator's
weight vector in effect at that boundary with the reference validator's vector
at the same boundary and at earlier boundaries. A lag of 0 means current. A lag
of k means the vector equals the reference vector from k boundaries earlier.
When the reference vector did not change, the lag cannot be determined.

    python -m scripts.collection_validator_lag --epochs 8

The default reference is UID 0, the subnet's primary validator, which signs the
gateway's accepted state. The tool reads only public chain state.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

Vector = Tuple[Tuple[int, int], ...]
MAX_LAG = 3


def normalize(raw) -> Vector:
    """Return a sorted (uid, weight) tuple from a chain Weights value."""
    value = getattr(raw, "value", raw) or []
    return tuple(sorted((int(uid), int(weight)) for uid, weight in value))


def classify(vector: Vector, history: Sequence[Vector]) -> Optional[int]:
    """Return the lag of ``vector`` against ``history`` (newest first), or None.

    ``history[0]`` is the reference vector at this boundary. The result is the
    smallest k with ``vector == history[k]``, provided that no newer reference
    vector equals the same value. Otherwise the lag is undetermined.
    """
    if not history:
        return None
    for k, reference in enumerate(history[:MAX_LAG + 1]):
        if vector == reference:
            return k if all(history[j] != reference for j in range(k)) else None
    return None


def determinable(history: Sequence[Vector]) -> bool:
    """A lag is informative only when the current reference differs from the previous one."""
    return len(history) > 1 and history[0] != history[1]


def boundaries(subtensor, netuid: int, count: int) -> List[int]:
    """Return the latest ``count`` epoch boundary blocks, newest first."""
    head = subtensor.get_current_block()
    block = int(getattr(subtensor.query_subtensor("LastMechansimStepBlock", block=head, params=[netuid]),
                        "value", 0))
    found: List[int] = []
    while block > 0 and len(found) < count + MAX_LAG:
        found.append(block)
        previous = subtensor.query_subtensor("LastMechansimStepBlock", block=block - 1, params=[netuid])
        block = int(getattr(previous, "value", 0))
    return found


def read_epoch(subtensor, netuid: int, block: int) -> Dict[str, object]:
    permits = list(getattr(subtensor.query_subtensor("ValidatorPermit", block=block, params=[netuid]), "value", []))
    metagraph = subtensor.metagraph(netuid, block=block, lite=True)
    uids = [uid for uid, permitted in enumerate(permits) if permitted]
    stake = {uid: float(metagraph.S[uid]) for uid in uids}
    vectors = {uid: normalize(subtensor.query_subtensor("Weights", block=block, params=[netuid, uid]))
               for uid in uids}
    return dict(block=block, uids=uids, stake=stake, hotkeys={uid: metagraph.hotkeys[uid] for uid in uids},
                vectors=vectors)


def report(epochs: Sequence[Mapping[str, object]], reference_uid: int, count: int) -> List[Dict[str, object]]:
    """Classify every permitted validator at the newest ``count`` boundaries."""
    references = [epoch["vectors"].get(reference_uid, ()) for epoch in epochs]
    rows = []
    for index, epoch in enumerate(epochs[:count]):
        history = references[index:]
        total = sum(epoch["stake"].values()) or 1.0
        validators = []
        for uid in epoch["uids"]:
            lag = classify(epoch["vectors"][uid], history)
            validators.append(dict(uid=uid, hotkey=epoch["hotkeys"][uid],
                                   stake_share=round(epoch["stake"][uid] / total, 6),
                                   lag=lag if determinable(history) else "undetermined"))
        stale = sum(v["stake_share"] for v in validators if isinstance(v["lag"], int) and v["lag"] > 0)
        rows.append(dict(boundary=epoch["block"], determinable=determinable(history),
                         stale_stake_share=round(stale, 6), validators=validators))
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--network", default="archive", help="Bittensor network or endpoint with historical state")
    parser.add_argument("--netuid", type=int, default=71)
    parser.add_argument("--epochs", type=int, default=8, help="Number of recent boundaries to report")
    parser.add_argument("--reference-uid", type=int, default=0)
    parser.add_argument("--json", action="store_true", help="Print JSON instead of a table")
    args = parser.parse_args(argv)
    if not 1 <= args.epochs <= 48:
        parser.error("--epochs must be between 1 and 48")

    import bittensor as bt

    subtensor = bt.Subtensor(network=args.network)
    blocks = boundaries(subtensor, args.netuid, args.epochs)
    epochs = [read_epoch(subtensor, args.netuid, block) for block in blocks]
    rows = report(epochs, args.reference_uid, args.epochs)
    if args.json:
        json.dump(rows, sys.stdout, indent=1)
        print()
        return 0
    for row in rows:
        if not row["determinable"]:
            print(f"{row['boundary']}: reference vector unchanged; lag undetermined")
            continue
        late = [f"uid {v['uid']} lag {v['lag']} ({100 * v['stake_share']:.2f}% stake)"
                for v in row["validators"] if v["lag"] != 0]
        print(f"{row['boundary']}: stale stake {100 * row['stale_stake_share']:.2f}%"
              + (": " + "; ".join(late) if late else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
