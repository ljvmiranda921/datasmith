import json
import pytest


@pytest.fixture
def output_records():
    with open("data/test_output.jsonl") as f:
        records = [json.loads(line) for line in f]
    assert len(records) > 0, "Output file is empty — pipeline likely failed"
    return records


def test_conversation_count(output_records):
    assert len(output_records) == 3


@pytest.mark.parametrize(
    "field", ["id", "messages", "agent_trace", "seed_prompt", "language", "model"]
)
def test_required_fields(output_records, field):
    for record in output_records:
        assert field in record, f"Record {record.get('id')} missing '{field}'"


def test_messages_agent_trace_aligned(output_records):
    for record in output_records:
        msgs = record["messages"]
        trace = record["agent_trace"]
        assert len(msgs) == len(
            trace
        ), f"Record {record['id']}: {len(msgs)} messages vs {len(trace)} trace entries"
        for m, t in zip(msgs, trace):
            assert (
                m["role"] == t["role"]
            ), f"Record {record['id']}: role mismatch {m['role']} vs {t['role']}"


def test_alternating_roles(output_records):
    for record in output_records:
        msgs = record["messages"]
        assert (
            msgs[0]["role"] == "user"
        ), f"Record {record['id']}: first message should be user"
        assert (
            msgs[-1]["role"] == "assistant"
        ), f"Record {record['id']}: last message should be assistant"
        for i in range(len(msgs) - 1):
            assert (
                msgs[i]["role"] != msgs[i + 1]["role"]
            ), f"Record {record['id']}: consecutive same role at index {i}"


def test_trace_entries_have_valid_types(output_records):
    valid_types = {"thinking", "tool_call", "tool_result", "text"}
    for record in output_records:
        for entry in record["agent_trace"]:
            for step in entry["trace"]:
                assert (
                    step["type"] in valid_types
                ), f"Record {record['id']}: unknown trace type '{step['type']}'"


def test_trace_ends_with_text(output_records):
    for record in output_records:
        for entry in record["agent_trace"]:
            assert (
                entry["trace"][-1]["type"] == "text"
            ), f"Record {record['id']}: trace for {entry['role']} should end with 'text'"
