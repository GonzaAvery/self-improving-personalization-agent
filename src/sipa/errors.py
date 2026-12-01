"""Error types. Spec §8 and §9."""


class SipaError(Exception):
    """Base error for expected operational failures."""


class UnequalBudgetError(SipaError):
    """Raised when a comparison is asked to run arms under different caps."""


class BudgetInvariantError(SipaError):
    """Raised when a finished evaluation breaks the equal-budget invariants."""


class LatentLeakError(SipaError):
    """Raised when agent-visible context contains a ground-truth field."""


class ProviderError(SipaError):
    """Raised when a model provider cannot complete a call."""
