"""Matched studies on newly written private cases, sent through the Sales 1000 queue. Public pins only.

scripts/prepare_sales_study.py writes this file, from the inputs and design that Poet's node/sales_fresh_collect.py
exports. Each study has its own private input folder, named like the study, with every model's assignments on the same
cases. Adding a study changes no earlier batch.

    "<study>": {
        "prefix":    scenario names start with it, such as SalesFreshCode
        "source":    the Poet commit that made the requests
        "templates": SHA-256 of the private templates.json
        "design":    SHA-256 of design.json
        "models":    the matched models
        "batches":   {batch: slots}
    }
"""

STUDIES = {}
