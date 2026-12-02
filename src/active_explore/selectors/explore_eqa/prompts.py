"""Letter-marked local and yes-probability global semantic value prompts."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .tsdf import Map2D, project_points


# SV = exp(tau_LSV * LSV + tau_GSV * GSV), Explore-EQA paper Eq. (3). The
# paper's Sec. VII-C sweeps tau in {1, 3, 5}; the middle setting is used for
# both terms. This implementation follows the paper equation.
TAU_LSV = 3.0
TAU_GSV = 3.0
LETTERS = ("A", "B", "C")


def lsv_prompt(question):
    return (
        f"You are gathering evidence to answer this question: {question}\n"
        "The black letters A, B, and C mark visible free-space locations. "
        "Which marked direction is most worth exploring to answer the question? "
        "Reply with one letter: A, B, or C."
    )


def gsv_prompt(question):
    return (
        f"You are gathering evidence to answer this question: {question}\n"
        "Is there something worth exploring here for the question? "
        "Consider whether a direction visible in this image could provide useful evidence. "
        "Reply Yes or No."
    )


def farthest_sample(points, count, rng, pixels=None, pixel_spacing=0):
    """Seeded farthest point sampling in map space, with legible image markers."""
    points = np.asarray(points, dtype=float)
    if not len(points) or count <= 0:
        return np.empty(0, dtype=int)
    chosen = []
    available = np.ones(len(points), dtype=bool)
    distances = np.full(len(points), np.inf)
    next_index = int(rng.integers(len(points)))
    while available.any() and len(chosen) < count:
        chosen.append(next_index)
        available[next_index] = False
        distances = np.minimum(distances, np.sum((points - points[next_index]) ** 2, axis=1))
        if pixels is not None:
            available &= np.linalg.norm(pixels - pixels[next_index], axis=1) >= pixel_spacing
        if available.any():
            next_index = int(np.argmax(np.where(available, distances, -np.inf)))
    return np.asarray(chosen, dtype=int)


def marker_radius(image_shape):
    return max(5, min(18, min(image_shape[:2]) // 16))


def visible_prompt_points(grid: Map2D, depth, intrinsics, cam2world, rng, reachable=None):
    """Find three free map points visible and unoccluded in the current RGB.

    Points are displayed 0.5 m below the camera, rather than on its horizon.
    Projection and the current depth image check visibility, including occlusion
    by objects below the navigation band.
    """
    depth = np.asarray(depth)
    available = grid.free if reachable is None else grid.free & reachable
    cells = np.argwhere(available)
    points = np.column_stack((grid.cell_to_world(cells), np.full(len(cells), cam2world[2, 3] - 0.5)))
    pixels, z = project_points(points, intrinsics, cam2world)
    height, width = depth.shape
    radius = marker_radius(depth.shape)
    margin = radius + 2
    in_view = (z > 0) & (pixels[:, 0] >= margin) & (pixels[:, 0] < width - margin)
    in_view &= (pixels[:, 1] >= margin) & (pixels[:, 1] < height - margin)
    in_view &= np.linalg.norm(points[:, :2] - cam2world[:2, 3], axis=1) >= 0.5
    points, pixels, z = points[in_view], pixels[in_view], z[in_view]
    uv = np.rint(pixels).astype(int)
    measured = depth[uv[:, 1], uv[:, 0]]
    visible = np.isfinite(measured) & (measured > 0) & (z < measured - grid.voxel_size / 2)
    points, pixels = points[visible], pixels[visible]
    indices = farthest_sample(points[:, :2], 3, rng, pixels=pixels, pixel_spacing=2 * radius + 3)
    # Give the VLM a stable left-to-right letter ordering after spatial sampling.
    indices = indices[np.argsort(pixels[indices, 0], kind="stable")]
    return points[indices], pixels[indices]


def draw_markers(image_path, pixels, output_path):
    """Save an annotated copy; never change the observation used by the benchmark loop."""
    with Image.open(image_path) as original:
        annotated = original.convert("RGB")
    if len(pixels) != 3:
        raise ValueError("The local semantic prompt requires exactly three markers")
    radius = marker_radius((annotated.height, annotated.width))
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", size=radius + 4)
    except OSError:
        font = ImageFont.load_default()
    draw = ImageDraw.Draw(annotated)
    for letter, pixel in zip(LETTERS, pixels):
        x, y = np.rint(pixel).astype(int)
        if x < radius or y < radius or x >= annotated.width - radius or y >= annotated.height - radius:
            raise ValueError("A letter marker lies outside the image")
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=(230, 230, 230), outline="black", width=2)
        left, top, right, bottom = draw.textbbox((0, 0), letter, font=font)
        draw.text((x - (right + left) / 2, y - (bottom + top) / 2), letter, font=font, fill="black")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    annotated.save(output_path)
    return output_path


def semantic_values(lsv, gsv, tau_lsv=TAU_LSV, tau_gsv=TAU_GSV):
    lsv = np.asarray(lsv, dtype=float)
    if (lsv.shape != (3,) or not np.isfinite(lsv).all() or np.any(lsv < 0)
            or not np.isfinite(lsv.sum()) or lsv.sum() <= 0):
        raise ValueError("ReaderClient.choose_letter must return three valid probabilities")
    if not np.isfinite(gsv) or not 0 <= gsv <= 1:
        raise ValueError("ReaderClient.yes_probability must return a probability in [0, 1]")
    if not np.isfinite([tau_lsv, tau_gsv]).all() or min(tau_lsv, tau_gsv) < 0 or tau_lsv + tau_gsv > 20:
        raise ValueError("Semantic temperatures must be nonnegative with sum at most 20")
    lsv = lsv / lsv.sum()
    return lsv, np.exp(tau_lsv * lsv + tau_gsv * float(gsv))


@dataclass
class SemanticResult:
    points: np.ndarray
    values: np.ndarray
    calls: int
    seconds: float
    notes: dict


def score_view(reader, question, rgb_path, depth, intrinsics, cam2world, grid, rng,
               output_path, reachable=None, tau_lsv=TAU_LSV, tau_gsv=TAU_GSV):
    points, pixels = visible_prompt_points(grid, depth, intrinsics, cam2world, rng, reachable)
    notes = {"prompt_points": points.tolist(), "prompt_pixels": pixels.tolist(),
             "tau_lsv": tau_lsv, "tau_gsv": tau_gsv}
    if len(points) != 3:
        notes["skipped"] = "fewer_than_three_visible_free_space_markers"
        return SemanticResult(points, np.empty(0), 0, 0.0, notes)
    with Image.open(rgb_path) as rgb:
        if rgb.size != (depth.shape[1], depth.shape[0]):
            raise ValueError("Captured RGB and depth must have the same pixel dimensions")
    marked_path = draw_markers(rgb_path, pixels, output_path)
    started = time.perf_counter()
    lsv = reader.choose_letter([marked_path], lsv_prompt(question), list(LETTERS))
    lsv_seconds = time.perf_counter() - started
    started = time.perf_counter()
    gsv = reader.yes_probability([Path(rgb_path)], gsv_prompt(question))
    gsv_seconds = time.perf_counter() - started
    lsv, values = semantic_values(lsv, gsv, tau_lsv, tau_gsv)
    notes.update({"lsv": lsv.tolist(), "gsv": float(gsv), "sv": values.tolist(),
                  "marker_image": str(marked_path), "lsv_seconds": lsv_seconds, "gsv_seconds": gsv_seconds})
    return SemanticResult(points, values, 2, lsv_seconds + gsv_seconds, notes)
