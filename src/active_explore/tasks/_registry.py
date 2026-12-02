"""Map ESI-Bench task names and question payloads to task modules (17 evaluated tasks)."""
from __future__ import annotations

from typing import Any


def _key(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().replace("&", "and").split())


LEGACY_TASK_MODULES = {
    "angle_confusion": "tasks.perceptual_grounding.view_hallucination",
    "cognitivemap": "tasks.cognitive_mapping.connectivity",
    "distance": "tasks.metric_comparison.spatial_distance",
    "line": "tasks.spatial_relations.linear_alignment",
    "mirror": "tasks.specular_reflection.correspondence",
    "slope": "tasks.physical_dynamics.inclined_plane",
    "stacking": "tasks.physical_dynamics.stacking_stability",
    "storage": "tasks.physical_structure.rigid_containment",
    "touching": "tasks.spatial_relations.physical_contact",
    "transparent": "tasks.perceptual_grounding.material_transparency",
    "triangle": "tasks.spatial_relations.geometric_configuration",
    "unobserved_changes": "tasks.temporal_understanding.unobserved_change",
}


SMALL_TASK_MODULES = {
    ("cognitive mapping", "connectivity"): "tasks.cognitive_mapping.connectivity",
    ("cognitive mapping", "long-term navigation"): "tasks.cognitive_mapping.long_term_navigation",
    ("cognitive mapping", "regional boundary"): "tasks.cognitive_mapping.regional_boundary",
    ("cognitive mapping", "traversable passage"): "tasks.cognitive_mapping.traversable_passage",
    ("metric comparison", "spatial distance"): "tasks.metric_comparison.spatial_distance",
    ("perceptual grounding", "material transparency"): "tasks.perceptual_grounding.material_transparency",
    ("perceptual grounding", "view hallucination"): "tasks.perceptual_grounding.view_hallucination",
    ("physical dynamics", "inclined plane"): "tasks.physical_dynamics.inclined_plane",
    ("physical dynamics", "stacking and stability"): "tasks.physical_dynamics.stacking_stability",
    ("physical structure", "rigid containment"): "tasks.physical_structure.rigid_containment",
    ("spatial relations", "geometric configuration"): "tasks.spatial_relations.geometric_configuration",
    ("spatial relations", "linear alignment"): "tasks.spatial_relations.linear_alignment",
    ("spatial relations", "physical contact"): "tasks.spatial_relations.physical_contact",
    ("specular reflection", "correspondence"): "tasks.specular_reflection.correspondence",
    ("specular reflection", "reflection authoring"): "tasks.specular_reflection.reflection_authoring",
    ("specular reflection", "spatial relations"): "tasks.specular_reflection.spatial_relations",
    ("temporal understanding", "unobserved change"): "tasks.temporal_understanding.unobserved_change",
}


def module_for_payload(payload: dict[str, Any]) -> str | None:
    big_task = _key(payload.get("big_task") or payload.get("_hf_big_task"))
    small_task = _key(payload.get("small_task") or payload.get("_hf_small_task"))
    if not big_task or not small_task:
        return None
    return SMALL_TASK_MODULES.get((big_task, small_task))


def module_for_name(task_name: str) -> str:
    normalized = str(task_name or "").strip()
    if "." in normalized:
        return normalized if normalized.startswith("tasks.") else f"tasks.{normalized}"
    if normalized in LEGACY_TASK_MODULES:
        return LEGACY_TASK_MODULES[normalized]
    for module_name in SMALL_TASK_MODULES.values():
        if module_name.rsplit(".", 1)[-1] == normalized:
            return module_name
    return f"tasks.{normalized}"
