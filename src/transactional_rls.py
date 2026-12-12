"""Transactional wrapper for guarded online RLS parameter updates."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import numpy as np
from numpy.typing import ArrayLike

from online_rls import MultiOutputRLS


@dataclass(frozen=True)
class UpdateResult:
    accepted: bool
    samples_seen: int
    reason: str


class TransactionalRLS:
    """Apply RLS updates to a candidate copy and commit only after validation.

    The validator receives the candidate estimator and must return True only
    when application-specific checks pass (for example, held-out error and
    predicted thermal safety constraints). The live estimator is untouched
    unless the candidate is accepted.
    """

    def __init__(self, estimator: MultiOutputRLS) -> None:
        self.estimator = estimator

    def update(
        self,
        X: ArrayLike,
        y: ArrayLike,
        *,
        validator: Callable[[MultiOutputRLS], bool],
    ) -> UpdateResult:
        if not callable(validator):
            raise TypeError("validator must be callable")
        candidate = MultiOutputRLS(
            self.estimator.n_features,
            self.estimator.n_outputs,
            forgetting_factor=self.estimator.forgetting_factor,
            delta=self.estimator.delta,
            fit_intercept=self.estimator.fit_intercept,
        )
        candidate.set_state(self.estimator.get_state())
        try:
            candidate.partial_fit(X, y)
        except FloatingPointError:
            return UpdateResult(
                False, self.estimator.samples_seen, "candidate_update_failed"
            )

        if not (
            np.isfinite(candidate.get_state().coefficients).all()
            and np.isfinite(candidate.get_state().covariance).all()
        ):
            return UpdateResult(False, self.estimator.samples_seen, "non_finite_candidate")

        if not bool(validator(candidate)):
            return UpdateResult(False, self.estimator.samples_seen, "validator_rejected")

        self.estimator.set_state(candidate.get_state())
        return UpdateResult(True, self.estimator.samples_seen, "committed")
