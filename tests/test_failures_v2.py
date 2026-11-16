"""Regression tests for typed generated-mission failures."""

import pytest

from mobile_fusion.industrial import generated_mission
from mobile_fusion.industrial.benchmark_v2 import _failure
from mobile_fusion.industrial.failures import (
    LocalizationDivergence,
    NavigationTimeout,
    NoRoute,
    Stalled,
    TransferFailure,
)
from mobile_fusion.industrial.generated import generate_world


@pytest.mark.parametrize(
    ("failure_type", "category"),
    [
        (NoRoute, "no_route"),
        (Stalled, "stalled"),
        (NavigationTimeout, "timeout"),
        (TransferFailure, "transfer"),
        (LocalizationDivergence, "localization_divergence"),
    ],
)
def test_mission_failure_subclass_has_category(failure_type, category):
    assert failure_type.category == category


def test_benchmark_classifier_uses_exception_type_not_message():
    assert _failure(Stalled("route unavailable")) == "stalled"
    assert _failure(NoRoute("controller stalled")) == "no_route"


def test_untyped_runtime_error_propagates_from_generated_mission(monkeypatch):
    def raise_untyped_runtime_error(*args, **kwargs):
        raise RuntimeError("x")

    monkeypatch.setattr(generated_mission, "_navigate", raise_untyped_runtime_error)
    spec = generate_world(seed=9001, family="parallel")

    with pytest.raises(RuntimeError, match="^x$"):
        generated_mission.run_generated_mission(
            spec=spec, order="bay_a", policy="baseline", late_blockage=False
        )
