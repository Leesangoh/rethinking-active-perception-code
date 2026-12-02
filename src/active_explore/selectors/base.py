"""Shared baseline interface. No simulator or model SDK imports."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


@dataclass
class Preview:
    action: str
    image_path: Path
    camera_pos: list[float]
    camera_quat_xyzw: list[float]
    ok: bool
    seconds: float


class SimHandle:
    def camera_pose(self) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def preview(self, action: str, out_path: Path) -> Preview:
        raise NotImplementedError

    def capture_rgbd(self, out_dir: Path) -> dict:
        raise NotImplementedError

    def primitive_pose(self, pos, quat, action: str) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError


class ReaderClient:
    def option_distribution(self, images: list[Path], question: str, options: list[str]) -> list[float]:
        raise NotImplementedError

    def yes_probability(self, images: list[Path], prompt: str) -> float:
        raise NotImplementedError

    def choose_letter(self, images: list[Path], prompt: str, letters: list[str]) -> list[float]:
        raise NotImplementedError


@dataclass
class RoundContext:
    step: int
    max_steps: int
    task_name: str
    payload: dict
    question: str
    options: list[str]
    image_path: Path
    reference_image_paths: list[Path]
    history: list[dict]
    actions: list[str]
    proposed: dict | None
    sim: SimHandle
    reader: ReaderClient
    work_dir: Path


@dataclass
class Decision:
    action: str | None
    stop: bool = False
    cost: dict = field(default_factory=dict)
    notes: dict = field(default_factory=dict)


class Selector:
    name: str
    replaces_stop: bool = False

    def reset(self, episode: dict) -> None:
        pass

    def select(self, ctx: RoundContext) -> Decision:
        raise NotImplementedError
