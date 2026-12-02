"""The workspace rules, against OpenRouter's own answers recorded from the live API on December 1 2026."""
import pytest

from lead_order_vault import privacy

WORKSPACE = "11111111-2222-4333-8444-555555555555"
GENERATION = "gen-1764563000-AbCdEfGhIjKlMnOpQrSt"


def workspace(**changes):
    data = {
        "id": WORKSPACE, "name": "logging-test", "slug": "logging-test", "description": None,
        "is_observability_io_logging_enabled": False, "is_observability_broadcast_enabled": False,
        "is_data_discount_logging_enabled": False, "io_logging_sampling_rate": 1, "io_logging_api_key_ids": None,
    }
    data.update(changes)
    return {"data": data}


NO_DESTINATIONS = {"data": [], "total_count": 0}
ONE_DESTINATION = {"data": [{"id": "dst_1", "type": "webhook", "name": "hook", "enabled": False}], "total_count": 1}


def test_a_workspace_that_keeps_nothing_may_fund_work():
    assert privacy.refusal(WORKSPACE, workspace(), NO_DESTINATIONS) is None
    # OpenRouter leaves the broadcast flag on after the last destination is deleted.
    assert privacy.refusal(WORKSPACE, workspace(is_observability_broadcast_enabled=True), NO_DESTINATIONS) is None


@pytest.mark.parametrize("answers,reason", [
    ((workspace(is_observability_io_logging_enabled=True), NO_DESTINATIONS), privacy.LOGGING_ENABLED),
    # Sampled logging still stores some prompts.
    ((workspace(is_observability_io_logging_enabled=True, io_logging_sampling_rate=0.01), NO_DESTINATIONS),
     privacy.LOGGING_ENABLED),
    ((workspace(is_data_discount_logging_enabled=True), NO_DESTINATIONS), privacy.DATA_SHARING_ENABLED),
    # A destination that is switched off is one click from forwarding every prompt.
    ((workspace(), ONE_DESTINATION), privacy.TRACE_DESTINATION_PRESENT),
    ((workspace(), {"data": [], "total_count": 3}), privacy.TRACE_DESTINATION_PRESENT),
])
def test_a_workspace_that_stores_or_forwards_prompts_is_refused(answers, reason):
    assert privacy.refusal(WORKSPACE, *answers) == reason


@pytest.mark.parametrize("answers", [
    (workspace(id="99999999-2222-4333-8444-555555555555"), NO_DESTINATIONS),  # another workspace's answer
    (workspace(is_observability_io_logging_enabled=None), NO_DESTINATIONS),
    (workspace(is_data_discount_logging_enabled="false"), NO_DESTINATIONS),
    ({"data": {"id": WORKSPACE}}, NO_DESTINATIONS),  # a switch OpenRouter stopped reporting
    ({"error": {"message": "Workspace not found", "code": 404}}, NO_DESTINATIONS),
    (workspace(), {"data": None, "total_count": 0}),
    (workspace(), {"data": []}),
    (workspace(), {"data": [], "total_count": True}),
    (workspace(), []),
])
def test_an_answer_that_is_not_the_recorded_shape_proves_nothing(answers):
    with pytest.raises(privacy.Unreadable):
        privacy.refusal(WORKSPACE, *answers)


def test_the_workspace_comes_from_the_key_and_must_be_an_id():
    assert privacy.workspace_id({"workspace_id": WORKSPACE, "limit_remaining": 5}) == WORKSPACE
    for key in ({}, {"workspace_id": None}, {"workspace_id": "default"}, {"workspace_id": WORKSPACE + "/x"}, None):
        with pytest.raises(privacy.Unreadable):
            privacy.workspace_id(key)


def test_only_the_prompt_itself_proves_a_call_was_stored():
    stored = {"data": {"input": {"messages": [{"role": "user", "content": "hi"}]}, "output": {"choices": []}}}
    assert privacy.content_verdict(200, stored) == privacy.STORED
    assert privacy.content_verdict(200, {"data": {"input": None, "output": "Hello"}}) == privacy.STORED
    not_stored = {"error": {"message": "Content not available for this generation", "code": 404}}
    assert privacy.content_verdict(404, not_stored) == privacy.CLEAN
    not_written = {"error": {"message": f"Generation {GENERATION} not found", "code": 404}}
    assert privacy.content_verdict(404, not_written) == privacy.PENDING


@pytest.mark.parametrize("status,document", [
    (200, {"data": {}}),
    # An answer that carries no prompt and no reply is not proof either way.
    (200, {"data": {"input": None, "output": None}}),
    (200, {"ok": True}),
    (400, {"error": {"message": "id: Invalid generation ID", "code": 400}}),
    (401, {"error": {"message": "User not found.", "code": 401}}),
    (404, {"error": {"message": "Not Found", "code": 404}}),
    (404, {"error": "Content not available for this generation"}),
    (429, {"error": {"message": "Rate limit exceeded", "code": 429}}),
    # The not-stored words under another status are not OpenRouter's not-stored answer.
    (500, {"error": {"message": "Content not available for this generation", "code": 500}}),
    (404, None),
])
def test_any_other_answer_about_a_call_proves_nothing(status, document):
    assert privacy.content_verdict(status, document) == privacy.UNKNOWN
