"""Opt-in Explore-EQA exploration component; the benchmark-setup loop retains stopping/answering."""

__all__ = ["ExploreEQASelector", "Selector"]


def __getattr__(name):
    # Keep discovery/import inert until the shared registry requests a selector.
    if name in __all__:
        from .policy import ExploreEQASelector
        return ExploreEQASelector
    raise AttributeError(name)
