"""Matched studies on private cases through the Sales 1000 queue. Public pins only.

scripts/prepare_sales_study.py writes STUDIES from the inputs and design exported by Poet's
node/sales_fresh_collect.py or node/opus_original_run.py. Each study has a separate private input
folder. One-model Opus comparisons require an independent match to the saved Glimmer work.

    "<study>": {
        "prefix":    scenario names start with it, such as SalesFreshCode
        "source":    the Poet commit that made the requests
        "templates": SHA-256 of the private templates.json
        "design":    SHA-256 of design.json
        "models":    the matched models
        "batches":   {batch: slots}
    }
"""

# Requested single-model comparisons against retained Glimmer controls. These
# shapes do not authorize any roster or provider call. A separate reviewed
# entry in STUDIES must pin the complete design, inputs and exact native batch.
OPUS_COMPARISONS = {
    "opus-decision-1252": ("opus-decision-2026-12-28", "OpusOriginalDecision", 3168),
    "opus-confirm-1315": ("opus-confirm-2026-12-29", "OpusOriginalConfirm", 1440),
    "opus-escalation-1267-5": ("opus-escalation-2026-12-28", "OpusOriginalEscalation5", 1608),
    "opus-escalation-1267-7": ("opus-escalation-2026-12-28", "OpusOriginalEscalation7", 1608),
    "opus-escalation-1267-9": ("opus-escalation-2026-12-28", "OpusOriginalEscalation9", 1584),
}

# The native table supports at most 4,096 slots per batch. The two
# overflow batches are held through the four original opening audits.
# No registration, history permission or approved batch is supplied here.
OPUS_ROUTING = {
    f"opus-routing-1253-d{depth}p{part}": (depth, part, size)
    for depth, sizes in ((1, (4082, 78)), (2, (4082, 878)), (3, (480,)), (4, (640,)))
    for part, size in enumerate(sizes, 1)
}
OPUS_COMPARISONS.update({
    name: ("opus-routing-2026-12-28", f"OpusOriginalRoutingD{depth}P{part}", size)
    for name, (depth, part, size) in OPUS_ROUTING.items()
})


def opus_caps(name):
    """Reviewed upper bound per exchange, including all prior history."""
    if name not in OPUS_COMPARISONS:
        raise ValueError("unknown Opus comparison")
    depth = OPUS_ROUTING[name][0] if name in OPUS_ROUTING else 1
    return [192185, 225608, 259032, 292455][:depth]


# Separate from generated study entries. Populate only with reviewed, approved
# batch IDs after source clearance. A batch commits to both files and source.
OPUS_RETENTION_BATCHES = {
    # 1252 only. SQL 1269 separately limits the opening to the first two slots.
    "pool-0b62f29ac5bbbd32e514cec6d1f20b0433a73e140898891f9d4207a8f29d450a": "opus-decision-1252",
}


def approved_opus_batch(batch, model):
    from lab_arena.ranked_campaign import OPUS_56
    if not isinstance(batch, str) or model != OPUS_56:
        return False
    name = OPUS_RETENTION_BATCHES.get(batch)
    if name not in OPUS_COMPARISONS or name not in STUDIES:
        return False
    _, prefix, count = OPUS_COMPARISONS[name]
    pins = STUDIES[name]
    return (pins["prefix"] == prefix and pins["models"] == [model]
            and pins["batches"] == {batch: count})


def prospective_opus_batch(batch, model):
    """Only separately registered future comparisons can use the new evidence rule."""
    name = OPUS_RETENTION_BATCHES.get(batch) if isinstance(batch, str) else None
    allowed = (name == "opus-confirm-1315" or name in OPUS_ROUTING
               or name in ("opus-escalation-1267-5", "opus-escalation-1267-7",
                           "opus-escalation-1267-9"))
    return allowed and approved_opus_batch(batch, model)


def prospective_opus_request(job, request):
    """Check the native job and turn as well as the separately approved batch."""
    from lab_arena.ranked_campaign import OPUS_56

    batch = job.get("batch_id")
    if not prospective_opus_batch(batch, job.get("model")):
        return False
    name = OPUS_RETENTION_BATCHES[batch]
    count = STUDIES[name]["batches"][batch]
    return (job.get("model") == OPUS_56 and job.get("mode") == "live"
            and type(job.get("attempt")) is int and job["attempt"] == 1
            and type(job.get("slot")) is int and 0 <= job["slot"] < count
            and request in {f"eval-{i}" for i in range(len(opus_caps(name)))})


STUDIES = {'fresh-code-832': {'prefix': 'SalesFreshCode',
                    'source': 'd0dbfe6f8d88a25ff7e567dc8a0f666d041a5007',
                    'templates': 'f3ff004f8c5cbe0a150c36177363ba3afe28e9811d99453974de38ffa493d025',
                    'design': '1d4e744d59136826bceb9cbf98ad5e0b5c4bcfea49e2422db1f36e150967a124',
                    'models': ['meta/muse-glimmer-1.5', 'mistralai/mistral-5-flash'],
                    'batches': {'pool-d9b69df6f03e9720b06195508fbc645c392213519d2ee2453b46400fca2be941': 70,
                                'pool-9e20223c8a304699398cf69241b478902af5f64e776f1f5370ce2fc7faedbe7f': 70,
                                'pool-5c6fdf73579cf58f6ce61ad7d9d8a6bad10b8abc0d3bf1a2ca3bfd5886dc772b': 30,
                                'pool-60dd03728e98d72268cd96d39a5ff9c1254489eb3ad4a3e967c9ec093c53e3a4': 30,
                                'pool-678d15110adebf1aa81370e45eb8c0b015fe132cef98c1d556b48e17dbc2b510': 762,
                                'pool-41a2578dc5f72f2f025b7de8812816de663b8718ea3fe2539e5acbdc7068cdad': 762,
                                'pool-d96680f40cf14d630c8825899d3aed9f684925dfa9bd7040aa5c462149a70799': 418,
                                'pool-b1b5b1e24815f7da33a386c811c6f21e99c8907f5e5933e9845aa479bfb6d3cb': 418}},
 'fresh-writing-832': {'prefix': 'SalesFreshWriting',
                       'source': 'd0dbfe6f8d88a25ff7e567dc8a0f666d041a5007',
                       'templates': '9e322ba8b89937e91b113e95298f2de0ef8ebf7de44e0e2a6afeb50ee1596a46',
                       'design': '6d7372283f096910939ece870810474ea6acd52c8d9db4f0ea781c09d3d1a93f',
                       'models': ['meta/muse-glimmer-1.5', 'mistralai/mistral-5-flash'],
                       'batches': {'pool-75197f05d0aca2323758512c20417e7e59b647d53222880eb44870aa93a549e3': 100,
                                   'pool-42b30e5c27a51d556c0baf4f9054c3b3882f76ee2a1a78e28aecfcc01d9aff5a': 100,
                                   'pool-3b67bf7835770974bb76b0b7979d2d61b22589c76f2e47e3e56fe7b3910b0406': 860,
                                   'pool-d656826a9d7f44e71a0dc33dc70b6ce82783fb0e035c351908e9438d53e3995f': 860}},
 'opus-decision-1252': {'prefix': 'OpusOriginalDecision',
                        'source': '97a3cd9813dc7eede867fd2a5c68a21872d9ca3d',
                        'templates': '3fdb3ffd56801197618132d4358881d94e880bf1fc59611e1cd9b8a38e4747dc',
                        'design': '84089cff9dd20c1c1ac5321e61ea26e75f0b70fe301f2eb4e902923adf85d556',
                        'models': ['anthropic/claude-opus-5.6'],
                        'batches': {'pool-0b62f29ac5bbbd32e514cec6d1f20b0433a73e140898891f9d4207a8f29d450a': 3168}},
 'opus-confirm-1315': {'prefix': 'OpusOriginalConfirm',
                       'source': '276eefd8518d0facb78cb1b93385b6167b93fac3',
                       'templates': '2a1b56545d8e61ed1e157be7fdf04fa3d503446b9422935629b24393b93d6a74',
                       'design': '7b42769086ba0291c7c0c4e409ed8dee7185dd315b405710c1a0578b7a190e2b',
                       'models': ['anthropic/claude-opus-5.6'],
                       'batches': {'pool-37cb1efa123bf227844d2f26b750bef66fd80f95ea785d3fad8e6eafb477cbca': 1440}}}
