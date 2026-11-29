from copy import deepcopy

import pytest
from lab_arena.collection_checkpoint import require_private_evidence, require_node_transcript
from lab_arena.collection_node_runs import require_restatement_evidence


def test_only_genuine_assistant_plaintext_slots_keep_local_model_reasoning():
    answer = {"role": "assistant", "reasoning_content": "I should check the prior consent."}
    transcript = [{"role": "user", "content": "Review the ledger"}, answer]
    unchanged = deepcopy(transcript)
    with pytest.raises(ValueError):
        require_private_evidence(transcript)
    require_node_transcript(transcript)
    assert transcript == unchanged
    for message in (
        {**answer, "role": "tool"},
        {**answer, "reasoning_content": {"encrypted_content": "opaque"}},
        {**answer, "encrypted_content": "opaque"},
        {**answer, "reasoning_content": "Authorization: Bearer very-private-example-token-do-not-use"},
        {**answer, "content": {"reasoning_content": "wrong nested field"}},
    ):
        with pytest.raises(ValueError):
            require_node_transcript([message])
    record = {"student_action": answer, "provider_response": {"choices": [{"message": answer}]}}
    require_restatement_evidence(record)
    with pytest.raises(ValueError):
        require_restatement_evidence({**record, "extra": answer})
