"""Typed failures for generated industrial missions."""


class MissionFailure(RuntimeError):
    """A generated mission failure with a stable reporting category."""

    category: str


class NoRoute(MissionFailure):
    category = "no_route"


class Stalled(MissionFailure):
    category = "stalled"


class NavigationTimeout(MissionFailure):
    category = "timeout"


class TransferFailure(MissionFailure):
    category = "transfer"


class LocalizationDivergence(MissionFailure):
    category = "localization_divergence"
