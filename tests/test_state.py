
import json

import pytest

from src.state import (
    RunStatus,
    StateConflictError,
    create_budget,
    create_initial_state,
    is_terminal,
    merge_by_id,
)


def make_state():
    return create_initial_state(
        run_id="run_001",
        case_id="case_0001",
        input_hash="source_hash",
        contract_hash="contract_hash",
        reference_hashes={"customers": "ref_hash"},
        incident_description="Investigate order data",
    )


class TestReducers:

    def test_merge_different_ids(self):
        left = {"ev_1": {"count": 2}}
        right = {"ev_2": {"count": 3}}

        result = merge_by_id(left, right)

        assert result == {
            "ev_1": {"count": 2},
            "ev_2": {"count": 3},
        }

    def test_identical_records_deduplicated(self):
        record = {"ev_1": {"count": 2}}

        assert merge_by_id(record, record) == record

    def test_conflicting_records_rejected(self):
        left = {"ev_1": {"count": 2}}
        right = {"ev_1": {"count": 5}}

        with pytest.raises(StateConflictError):
            merge_by_id(left, right)

    def test_original_inputs_not_mutated(self):
        left = {"ev_1": {"count": 2}}
        right = {"ev_2": {"count": 3}}

        result = merge_by_id(left, right)
        result["ev_1"]["count"] = 100
        result["ev_2"]["count"] = 200

        assert left["ev_1"]["count"] == 2
        assert right["ev_2"]["count"] == 3

    def test_merge_empty(self):
        assert merge_by_id({}, {}) == {}

    def test_merge_associative(self):
        a = {"ev_1": {"count": 1}}
        b = {"ev_2": {"count": 2}}
        c = {"ev_3": {"count": 3}}

        assert merge_by_id(merge_by_id(a, b), c) == (
            merge_by_id(a, merge_by_id(b, c))
        )

    def test_merge_commutative(self):
        a = {"ev_1": {"count": 1}}
        b = {"ev_2": {"count": 2}}

        assert merge_by_id(a, b) == merge_by_id(b, a)


class TestInitialState:

    def test_initial_status(self):
        state = make_state()

        assert state["status"] == RunStatus.INITIALIZED.value

    def test_initial_identity(self):
        state = make_state()

        assert state["run_id"] == "run_001"
        assert state["case_id"] == "case_0001"
        assert state["input_hash"] == "source_hash"

    def test_initial_empty_fields(self):
        state = make_state()

        assert state["evidence"] == {}
        assert state["branch_results"] == {}
        assert state["findings"] == []
        assert state["plan"] is None
        assert state["approval"] is None
        assert state["verification"] is None

    def test_independent_state_defaults(self):
        first = make_state()
        second = make_state()

        first["evidence"]["ev_1"] = {"count": 1}
        first["findings"].append({"issue": "duplicate"})
        first["budget"]["model_calls"] = 5

        assert second["evidence"] == {}
        assert second["findings"] == []
        assert second["budget"]["model_calls"] == 0

    def test_json_serializable(self):
        state = make_state()

        serialized = json.dumps(state)
        restored = json.loads(serialized)

        assert restored == state

    def test_initial_budget(self):
        budget = create_budget()

        assert all(value == 0 for value in budget.values())

    def test_reference_hashes_copied(self):
        hashes = {"customers": "original"}

        state = create_initial_state(
            run_id="run_1",
            case_id="case_1",
            input_hash="source",
            contract_hash="contract",
            reference_hashes=hashes,
        )

        hashes["customers"] = "modified"

        assert state["reference_hashes"]["customers"] == "original"


class TestRunStatus:

    @pytest.mark.parametrize(
        "status",
        [
            RunStatus.NO_REPAIR_NEEDED,
            RunStatus.VERIFIED,
            RunStatus.ESCALATED,
            RunStatus.REJECTED,
            RunStatus.ERROR,
        ],
    )
    def test_terminal_statuses(self, status):
        assert is_terminal(status)

    @pytest.mark.parametrize(
        "status",
        [
            RunStatus.INITIALIZED,
            RunStatus.INVESTIGATING,
            RunStatus.PLANNING,
            RunStatus.REVIEWING,
            RunStatus.AWAITING_APPROVAL,
            RunStatus.EXECUTING,
            RunStatus.VERIFYING,
        ],
    )
    def test_nonterminal_statuses(self, status):
        assert not is_terminal(status)
