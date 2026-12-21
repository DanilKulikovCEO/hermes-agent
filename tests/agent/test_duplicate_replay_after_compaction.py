"""Regression for #75145: active history assembly must not duplicate the kept tail.

Partial rotation compaction (``compression.in_place=False`` + ``/compress here N``) adopts
the durable parent transcript and then re-joins the same verbatim tail, so the next outgoing
request carries the kept tool call/results and repeated user turns twice.
"""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest

from agent.context_compressor import _DB_PERSISTED_MARKER, _fresh_compaction_message_copy
from agent.conversation_compression import CompressionCommitFence
from agent.conversation_compression_manual import compress_now, parse_compress_args
from hermes_cli.partial_compress import split_history_for_partial_compress
from persistence.conversation.messages import ConversationRequest
from persistence_assembly import open_persistence, profile_scope
from run_agent import AIAgent
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages, seed_session

_BIG_TOOL_RESULT = "BIG_TOOL_RESULT_START\n" + ("payload line\n" * 4_000) + "BIG_TOOL_RESULT_END"
_DUP_USER_TEXT = "same follow-up"


def _usage():
    return SimpleNamespace(
        prompt_tokens=100,
        completion_tokens=1,
        total_tokens=101,
        prompt_tokens_details=SimpleNamespace(cached_tokens=60),
    )


class _Wire:
    def __init__(self):
        self.requests = []

    def __call__(self, api_kwargs):
        self.requests.append(copy.deepcopy(api_kwargs))
        return SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content="ok", tool_calls=None),
                finish_reason="stop",
            )],
            model="test/model",
            usage=_usage(),
        )


def _agent(monkeypatch, db, wire, session_id):
    monkeypatch.setattr(
        "agent.process_bootstrap.OpenAI",
        lambda **kw: SimpleNamespace(api_key=kw.get("api_key"), base_url=kw.get("base_url"), close=lambda: None),
    )
    monkeypatch.setattr("agent.model_metadata.fetch_model_metadata", lambda *a, **kw: {})
    monkeypatch.setattr("agent.title_generator.maybe_auto_title", lambda *a, **kw: None)
    agent = AIAgent(
        api_key="***",
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        model="test/model",
        api_mode="chat_completions",
        persistence=db,
        session_id=session_id,
        enabled_toolsets=["file"],
        platform="cli",
        quiet_mode=True,
        max_iterations=10,
        skip_context_files=True,
        skip_memory=True,
    )
    agent._disable_streaming = True
    agent.compression_enabled = True
    agent._compression_feasibility_checked = True
    monkeypatch.setattr(agent, "_interruptible_api_call", wire)
    return agent


def _request_counts(request):
    rows = request["messages"]
    return {
        "tool_call_ids": [
            call["id"] for message in rows for call in message.get("tool_calls") or []
        ],
        "tool_result_ids": [
            message["tool_call_id"] for message in rows if message.get("tool_call_id")
        ],
        "identical_user_turns": sum(
            1 for message in rows
            if message.get("role") == "user" and message.get("content") == _DUP_USER_TEXT
        ),
    }


def _seed_history(db, session_id):
    seed_session(db, session_id, "cli", model="test/model")
    seed_messages(
        db,
        session_id,
        *[
            message
            for i in range(6)
            for message in (
                {"role": "user", "content": f"warmup question {i} " + ("detail " * 400)},
                {"role": "assistant", "content": f"warmup answer {i} " + ("detail " * 400)},
            )
        ],
        {"role": "user", "content": "Read the big file twice"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_a", "type": "function",
             "function": {"name": "read_file", "arguments": json.dumps({"path": "a.txt"})}},
            {"id": "call_b", "type": "function",
             "function": {"name": "read_file", "arguments": json.dumps({"path": "b.txt"})}},
        ]},
        {"role": "tool", "tool_call_id": "call_a", "tool_name": "read_file", "content": _BIG_TOOL_RESULT},
        {"role": "tool", "tool_call_id": "call_b", "tool_name": "read_file", "content": _BIG_TOOL_RESULT},
        {"role": "assistant", "content": "read both copies"},
        {"role": "user", "content": _DUP_USER_TEXT},
        {"role": "assistant", "content": "normal follow-up answer"},
        {"role": "user", "content": _DUP_USER_TEXT},
        {"role": "assistant", "content": "second duplicate follow-up answer"},
    )


def _summary():
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
        content="## Goal\nSynthetic history.\n## Progress\nWarmups done.",
    ))])


def _big_tool_results(request):
    return [
        message["content"] for message in request["messages"] if message.get("tool_call_id")
    ]


def test_partial_rotation_compaction_keeps_kept_tail_once(monkeypatch, tmp_path):
    db = open_persistence(profile_scope(home=tmp_path))
    try:
        session_id = "s1"
        _seed_history(db, session_id)

        wire = _Wire()
        agent = _agent(monkeypatch, db, wire, session_id)
        agent.compression_in_place = False

        history = conversation(db, session_id, ConversationRequest(repair_alternation=True))
        result = agent.run_conversation("normal follow-up", conversation_history=history)
        expected = {
            "tool_call_ids": ["call_a", "call_b"],
            "tool_result_ids": ["call_a", "call_b"],
            "identical_user_turns": 2,
        }
        assert _request_counts(wire.requests[-1]) == expected
        assert _big_tool_results(wire.requests[-1]) == [_BIG_TOOL_RESULT, _BIG_TOOL_RESULT]

        monkeypatch.setattr("agent.context_compressor.call_llm", lambda **_kw: _summary())
        compacted = compress_now(agent, result["messages"], parse_compress_args("here 4"), system_message="")
        assert compacted.status == "compressed"

        agent.run_conversation("after compaction", conversation_history=compacted.after_messages)
        after_compaction = _request_counts(wire.requests[-1])
        big_after_compaction = _big_tool_results(wire.requests[-1])

        resumed_history = [
            message.as_openai_message()
            for message in db.messages.read_resume_conversations(agent.session_id).model
        ]
        resumed = _agent(monkeypatch, db, wire, agent.session_id)
        resumed.run_conversation("after resume", conversation_history=resumed_history)
        after_resume = _request_counts(wire.requests[-1])
        big_after_resume = _big_tool_results(wire.requests[-1])

        assert {"after_compaction": after_compaction, "after_resume": after_resume} == {
            "after_compaction": expected,
            "after_resume": expected,
        }
        assert {"after_compaction": big_after_compaction, "after_resume": big_after_resume} == {
            "after_compaction": [_BIG_TOOL_RESULT, _BIG_TOOL_RESULT],
            "after_resume": [_BIG_TOOL_RESULT, _BIG_TOOL_RESULT],
        }
    finally:
        db.close()


def _wire_shape(message):
    tool_calls = message.get("tool_calls")
    return (
        message.get("role"),
        message.get("content"),
        message.get("tool_call_id"),
        tuple(call.get("id") for call in tool_calls or ()) or None,
    )


def _assert_tail_uids_once_in_order(rows, tail_uids):
    uids = [message.get("message_uid") for message in rows]
    for uid in tail_uids:
        assert uids.count(uid) == 1, uid
    positions = [uids.index(uid) for uid in tail_uids]
    assert positions == list(range(positions[0], positions[0] + len(positions)))


def _assert_tail_in_request(request_messages, tail):
    expected = [_wire_shape(message) for message in tail]
    actual = [_wire_shape(message) for message in request_messages]
    starts = [
        index for index in range(len(actual) - len(expected) + 1)
        if actual[index:index + len(expected)] == expected
    ]
    assert len(starts) == 1, starts
    start = starts[0]
    call_message = next(message for message in tail if message.get("tool_calls"))
    call_index = start + tail.index(call_message)
    result_indices = [
        start + index for index, message in enumerate(tail) if message.get("tool_call_id")
    ]
    assert result_indices == [call_index + 1, call_index + 2]
    assert [request_messages[index].get("tool_call_id") for index in result_indices] == [
        "call_a", "call_b",
    ]


@pytest.mark.parametrize("new_parent_row", [None, "before_summary", "during_summary"])
def test_partial_rotation_preserves_tail_uids_order_and_new_parent_row(
    monkeypatch, tmp_path, new_parent_row,
):
    db = open_persistence(profile_scope(home=tmp_path))
    try:
        session_id = "s1"
        _seed_history(db, session_id)
        wire = _Wire()
        agent = _agent(monkeypatch, db, wire, session_id)
        agent.compression_in_place = False

        history = conversation(db, session_id, ConversationRequest(repair_alternation=True))
        result = agent.run_conversation("normal follow-up", conversation_history=history)
        original = copy.deepcopy(result["messages"])
        _, tail = split_history_for_partial_compress(original, 4)
        tail_uids = [message["message_uid"] for message in tail]
        expected_counts = {
            "tool_call_ids": ["call_a", "call_b"],
            "tool_result_ids": ["call_a", "call_b"],
            "identical_user_turns": 2,
        }

        new_uid = None
        if new_parent_row == "before_summary":
            seed_messages(db, session_id, {"role": "user", "content": "new parent record"})
            new_uid = conversation(db, session_id)[-1].get("message_uid")

        def fake_llm(**_kwargs):
            nonlocal new_uid
            if new_parent_row == "during_summary":
                seed_messages(db, session_id, {"role": "user", "content": "new parent record"})
                new_uid = conversation(db, session_id)[-1].get("message_uid")
            return _summary()

        monkeypatch.setattr("agent.context_compressor.call_llm", fake_llm)
        compacted = compress_now(agent, result["messages"], parse_compress_args("here 4"), system_message="")
        assert compacted.status == "compressed"

        _assert_tail_uids_once_in_order(compacted.after_messages, tail_uids)
        child_history = conversation(db, agent.session_id)
        _assert_tail_uids_once_in_order(child_history, tail_uids)
        if new_uid is not None:
            assert sum(message.get("message_uid") == new_uid for message in child_history) == 1
            assert _position_by_uid(child_history, new_uid) > _position_by_uid(child_history, tail_uids[-1])
            if new_parent_row == "before_summary":
                assert sum(message.get("message_uid") == new_uid for message in compacted.after_messages) == 1
                assert _position_by_uid(compacted.after_messages, new_uid) > _position_by_uid(
                    compacted.after_messages, tail_uids[-1]
                )

        agent.run_conversation("after compaction", conversation_history=compacted.after_messages)
        after_compaction_request = wire.requests[-1]["messages"]
        _assert_tail_in_request(after_compaction_request, tail)
        assert _request_counts(wire.requests[-1]) == expected_counts
        if new_parent_row == "before_summary":
            assert sum(
                "new parent record" in str(message.get("content") or "")
                for message in after_compaction_request
            ) == 1

        resumed_history = [
            message.as_openai_message()
            for message in db.messages.read_resume_conversations(agent.session_id).model
        ]
        _assert_tail_uids_once_in_order(resumed_history, tail_uids)
        if new_uid is not None:
            assert sum(
                "new parent record" in str(message.get("content") or "")
                for message in resumed_history
            ) == 1

        resumed = _agent(monkeypatch, db, wire, agent.session_id)
        resumed.run_conversation("after resume", conversation_history=resumed_history)
        after_resume_request = wire.requests[-1]["messages"]
        _assert_tail_in_request(after_resume_request, tail)
        assert _request_counts(wire.requests[-1]) == expected_counts
        if new_uid is not None:
            assert sum(
                "new parent record" in str(message.get("content") or "")
                for message in after_resume_request
            ) == 1
    finally:
        db.close()


def test_partial_rotation_retry_after_adoption_keeps_new_parent_row_once(monkeypatch, tmp_path):
    db = open_persistence(profile_scope(home=tmp_path))
    try:
        session_id = "s1"
        _seed_history(db, session_id)
        wire = _Wire()
        agent = _agent(monkeypatch, db, wire, session_id)
        agent.compression_in_place = False

        history = conversation(db, session_id, ConversationRequest(repair_alternation=True))
        result = agent.run_conversation("normal follow-up", conversation_history=history)
        original = copy.deepcopy(result["messages"])
        head, tail = split_history_for_partial_compress(original, 4)
        tail_rows = []
        for message in tail:
            row = _fresh_compaction_message_copy(message)
            if not message.get(_DB_PERSISTED_MARKER):
                row.pop("_row_id", None)
            tail_rows.append(row)
        initial_tail_len = len(tail_rows)

        seed_messages(db, session_id, {"role": "user", "content": "new parent record"})
        new_uid = conversation(db, session_id)[-1].get("message_uid")
        aborted_fence = CompressionCommitFence()
        llm_calls = []

        def fake_llm(**_kwargs):
            llm_calls.append(1)
            if len(llm_calls) == 1:
                aborted_fence.cancel_before_commit()
            return _summary()

        monkeypatch.setattr("agent.context_compressor.call_llm", fake_llm)

        aborted = agent._compress_context(
            copy.deepcopy(head), "", approx_tokens=80_000, force=True,
            verbatim_tail=tail_rows, commit_fence=aborted_fence,
        )
        assert aborted[0] is not None
        assert llm_calls == [1]
        assert agent.session_id == session_id
        assert len(tail_rows) == initial_tail_len + 1
        assert tail_rows[-1].get("message_uid") == new_uid

        retried = agent._compress_context(
            copy.deepcopy(head), "", approx_tokens=80_000, force=True,
            verbatim_tail=tail_rows, commit_fence=CompressionCommitFence(),
        )
        assert retried[0] is not None
        assert llm_calls == [1, 1]
        assert agent.session_id != session_id

        child_history = conversation(db, agent.session_id)
        assert sum(message.get("message_uid") == new_uid for message in child_history) == 1
        assert sum(
            "new parent record" in str(message.get("content") or "")
            for message in child_history
        ) == 1

        resumed_history = [
            message.as_openai_message()
            for message in db.messages.read_resume_conversations(agent.session_id).model
        ]
        assert sum(message.get("message_uid") == new_uid for message in resumed_history) == 1
        resumed = _agent(monkeypatch, db, wire, agent.session_id)
        resumed.run_conversation("after resume", conversation_history=resumed_history)
        assert sum(
            "new parent record" in str(message.get("content") or "")
            for message in wire.requests[-1]["messages"]
        ) == 1
    finally:
        db.close()


def _position_by_uid(rows, uid):
    return next(index for index, message in enumerate(rows) if message.get("message_uid") == uid)


def test_partial_rotation_preserves_uidless_tail_record(monkeypatch, tmp_path):
    db = open_persistence(profile_scope(home=tmp_path))
    try:
        session_id = "s1"
        _seed_history(db, session_id)
        wire = _Wire()
        agent = _agent(monkeypatch, db, wire, session_id)
        agent.compression_in_place = False

        history = conversation(db, session_id, ConversationRequest(repair_alternation=True))
        result = agent.run_conversation("normal follow-up", conversation_history=history)
        passed = copy.deepcopy(result["messages"])
        _, tail = split_history_for_partial_compress(passed, 4)
        assert tail[0]["content"] == "Read the big file twice"
        for key in ("message_uid", "_row_id", "_db_persisted", "_db_row_snapshot"):
            tail[0].pop(key, None)
        expected_counts = {
            "tool_call_ids": ["call_a", "call_b"],
            "tool_result_ids": ["call_a", "call_b"],
            "identical_user_turns": 2,
        }

        monkeypatch.setattr("agent.context_compressor.call_llm", lambda **_kw: _summary())
        compacted = compress_now(agent, passed, parse_compress_args("here 4"), system_message="")
        assert compacted.status == "compressed"
        assert sum(
            message.get("content") == "Read the big file twice"
            for message in compacted.after_messages
        ) == 1

        agent.run_conversation("after compaction", conversation_history=compacted.after_messages)
        _assert_tail_in_request(wire.requests[-1]["messages"], tail)
        assert _request_counts(wire.requests[-1]) == expected_counts

        resumed_history = [
            message.as_openai_message()
            for message in db.messages.read_resume_conversations(agent.session_id).model
        ]
        assert sum(
            message.get("content") == "Read the big file twice"
            for message in resumed_history
        ) == 1
        uidless = next(
            message for message in resumed_history
            if message.get("content") == "Read the big file twice"
        )
        assert uidless.get("message_uid")

        resumed = _agent(monkeypatch, db, wire, agent.session_id)
        resumed.run_conversation("after resume", conversation_history=resumed_history)
        _assert_tail_in_request(wire.requests[-1]["messages"], tail)
        assert _request_counts(wire.requests[-1]) == expected_counts
    finally:
        db.close()
