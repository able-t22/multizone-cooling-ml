import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from online_rls import MultiOutputRLS  # noqa: E402
from transactional_rls import TransactionalRLS  # noqa: E402


def make_estimator():
    model = MultiOutputRLS(2, 1, forgetting_factor=1.0, delta=100.0)
    model.partial_fit([[0.0, 0.0], [1.0, 1.0]], [[0.0], [2.0]])
    return model


def test_rejected_candidate_leaves_live_estimator_unchanged():
    model = make_estimator()
    before = model.get_state()
    transaction = TransactionalRLS(model)

    result = transaction.update([[2.0, 2.0]], [[4.0]], validator=lambda _: False)

    assert not result.accepted
    assert result.reason == "validator_rejected"
    assert model.samples_seen == before.samples_seen
    np.testing.assert_array_equal(model.get_state().coefficients, before.coefficients)
    np.testing.assert_array_equal(model.get_state().covariance, before.covariance)


def test_accepted_candidate_commits_new_state():
    model = make_estimator()
    transaction = TransactionalRLS(model)

    result = transaction.update([[2.0, 2.0]], [[4.0]], validator=lambda candidate:
                                np.isfinite(candidate.predict([[3.0, 3.0]])).all())

    assert result.accepted
    assert result.reason == "committed"
    assert model.samples_seen == 3


def test_validator_exception_does_not_mutate_live_estimator():
    model = make_estimator()
    before = model.get_state()
    transaction = TransactionalRLS(model)

    def broken_validator(_):
        raise RuntimeError("validation failed")

    with pytest.raises(RuntimeError):
        transaction.update([[2.0, 2.0]], [[4.0]], validator=broken_validator)
    np.testing.assert_array_equal(model.get_state().coefficients, before.coefficients)
    np.testing.assert_array_equal(model.get_state().covariance, before.covariance)


def test_non_callable_validator_is_rejected():
    with pytest.raises(TypeError):
        TransactionalRLS(make_estimator()).update([[1.0, 2.0]], [[3.0]], validator=None)



def test_numerically_failed_candidate_is_rejected_without_live_mutation():
    model = make_estimator()
    before = model.get_state()
    result = TransactionalRLS(model).update(
        [[1e308, 1e308]], [[1.0]], validator=lambda _: True
    )

    assert not result.accepted
    assert result.reason == "candidate_update_failed"
    assert model.samples_seen == before.samples_seen
    np.testing.assert_array_equal(
        model.get_state().coefficients, before.coefficients
    )
    np.testing.assert_array_equal(
        model.get_state().covariance, before.covariance
    )
