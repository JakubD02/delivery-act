"""Unit and mutation-oriented tests for delivery_act.core.metrics."""

from __future__ import annotations

import pytest

from delivery_act.core.contracts import SolverResult
from delivery_act.core.metrics import ComparisonMetrics, calculate_metrics


def _make_result(
    cost: float = 100.0,
    feasible: bool = True,
    execution_time_ms: float = 5.0,
) -> SolverResult:
    return SolverResult(
        routes=[[0, 1, 0]] if feasible else [],
        cost=cost,
        feasible=feasible,
        execution_time_ms=execution_time_ms,
        convergence_history=[],
    )


class TestCalculateMetrics:
    def test_exact_metric_values(self) -> None:
        exact = _make_result(cost=40.0, feasible=True, execution_time_ms=12.5)
        aco = _make_result(cost=46.0, feasible=True, execution_time_ms=3.25)

        metrics = calculate_metrics(aco_result=aco, exact_result=exact)

        assert isinstance(metrics, ComparisonMetrics)
        assert metrics.exact_cost == pytest.approx(40.0)
        assert metrics.aco_cost == pytest.approx(46.0)
        assert metrics.absolute_error == pytest.approx(6.0)
        assert metrics.relative_error == pytest.approx(0.15)
        assert metrics.gap_percent == pytest.approx(15.0)
        assert metrics.exact_time_ms == pytest.approx(12.5)
        assert metrics.aco_time_ms == pytest.approx(3.25)

    def test_zero_error_when_aco_matches_exact(self) -> None:
        exact = _make_result(cost=25.0, feasible=True, execution_time_ms=1.5)
        aco = _make_result(cost=25.0, feasible=True, execution_time_ms=2.0)

        metrics = calculate_metrics(aco_result=aco, exact_result=exact)

        assert metrics.absolute_error == pytest.approx(0.0)
        assert metrics.relative_error == pytest.approx(0.0)
        assert metrics.gap_percent == pytest.approx(0.0)

    def test_infeasible_exact_result_raises(self) -> None:
        exact = _make_result(cost=float("inf"), feasible=False)
        aco = _make_result(cost=50.0, feasible=True)
        with pytest.raises(ValueError, match="exact_result"):
            calculate_metrics(aco_result=aco, exact_result=exact)

    def test_infeasible_aco_result_raises(self) -> None:
        exact = _make_result(cost=50.0, feasible=True)
        aco = _make_result(cost=float("inf"), feasible=False)
        with pytest.raises(ValueError, match="aco_result"):
            calculate_metrics(aco_result=aco, exact_result=exact)

    @pytest.mark.parametrize("bad_exact_cost", [0.0, -10.0, float("inf"), float("nan")])
    def test_invalid_exact_cost_raises(self, bad_exact_cost: float) -> None:
        exact = _make_result(cost=bad_exact_cost, feasible=True)
        aco = _make_result(cost=50.0, feasible=True)
        with pytest.raises(ValueError, match="exact_result.cost"):
            calculate_metrics(aco_result=aco, exact_result=exact)

    @pytest.mark.parametrize(
        "bad_aco_cost", [float("inf"), float("-inf"), float("nan")]
    )
    def test_non_finite_aco_cost_raises(self, bad_aco_cost: float) -> None:
        exact = _make_result(cost=50.0, feasible=True)
        aco = _make_result(cost=bad_aco_cost, feasible=True)
        with pytest.raises(ValueError, match="aco_result.cost"):
            calculate_metrics(aco_result=aco, exact_result=exact)
