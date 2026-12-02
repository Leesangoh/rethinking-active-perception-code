"""Lazy action-selector registry, compatible with the stdlib namesake.

The actor directory is also a script search path. Keep stdlib selectors usable
by socket/subprocess when this package is found first. The pipeline loads this
package as ``esi_selectors`` (see selector_runtime) when stdlib is already loaded.
"""
import importlib

if __name__ == "selectors":
    import importlib.util
    from pathlib import Path
    import sysconfig

    _spec = importlib.util.spec_from_file_location(
        "_stdlib_selectors", Path(sysconfig.get_path("stdlib")) / "selectors.py")
    _stdlib = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_stdlib)
    for _key in dir(_stdlib):
        if not _key.startswith("__"):
            globals()[_key] = getattr(_stdlib, _key)


REGISTRY = {
    "random": ".random",
    "fixed_scan": ".fixed_scan",
    "entropy_lookahead": ".entropy_lookahead",
    "explore_eqa": ".explore_eqa.policy",
    "vg_avs": ".vg_avs",
}


def get_selector(name):
    """Return a fresh selector; optional baseline modules are imported on demand."""
    if name not in REGISTRY:
        raise ValueError(f"Unknown ESI_SELECTOR {name!r}; choose from {', '.join(REGISTRY)}")
    try:
        module = importlib.import_module(REGISTRY[name], __name__)
    except ModuleNotFoundError as exc:
        raise ImportError(f"Selector {name!r} is not installed in this actor checkout") from exc
    classes = {value for value in vars(module).values()
               if isinstance(value, type) and getattr(value, "name", None) == name
               and callable(getattr(value, "reset", None)) and callable(getattr(value, "select", None))}
    if len(classes) != 1:
        raise ValueError(f"Selector module {module.__name__} must define one Selector named {name!r}")
    return classes.pop()()
