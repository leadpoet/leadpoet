# Arena score scale

The `available_intent_cap_v1` normalization is owned by `lab_arena/verify.py`
and `tests/lab_arena/available_intent_scale_test.py`.

Within an ICP, scores retain their order and proportions. Across different ICPs,
each now has the same 100-point maximum, so the aggregate can change relative to
the old scale.

The publication guard compares the aggregate in the same floating-point format
as the service. Persisted six-decimal ICP scores remain authoritative; no
comparison tolerance is added.
