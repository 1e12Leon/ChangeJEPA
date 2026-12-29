"""RGB measurement functions used in both supervision and planning."""

from dataclasses import dataclass

import cv2
import numpy as np


def red_agent(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Measure the red Gaussian center directly from RGB, including on neutral walls."""
    red, green, blue = np.moveaxis(rgb.astype(np.int16), -1, 0)
    chroma = red - np.maximum(green, blue)
    mask = chroma >= 50
    y, x = np.nonzero(mask)
    if not len(x):
        return mask, None
    weights = chroma[mask]
    return mask, np.array([np.average(x, weights=weights), np.average(y, weights=weights)])


def wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


T_BODY_TO_CENTROID_WORLD = (120 * 30 * 15 + 30 * 90 * 75) / (120 * 30 + 30 * 90)


@dataclass(frozen=True)
class Region:
    mask: np.ndarray
    center: np.ndarray
    axis: np.ndarray

    @property
    def present(self) -> bool:
        return bool(self.mask.any())


def _main_component(mask: np.ndarray, min_area: int) -> np.ndarray:
    filled = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(filled)
    if count <= 1:
        return np.zeros(mask.shape, bool)
    label = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
    return (labels == label) & (stats[label, cv2.CC_STAT_AREA] >= min_area)


def regions(rgb: np.ndarray) -> tuple[Region, Region]:
    """Segment the two foreground colors in the default PushT renderer."""
    red, green, blue = np.moveaxis(rgb.astype(np.int16), -1, 0)
    saturated_blue = (blue > 120) & (blue - red > 55) & (blue - green > 38)
    muted_blue = (blue - green >= 6) & (green - red >= 6) & (blue - red > 18) & ~saturated_blue
    masks = (_main_component(saturated_blue, 22), _main_component(muted_blue, 180))
    result = []
    for mask in masks:
        yy, xx = np.nonzero(mask)
        xy = np.stack((xx, yy), axis=-1).astype(np.float32)
        center = xy.mean(0) if len(xy) else np.array(rgb.shape[1::-1], np.float32) / 2
        axis = np.array([1.0, 0.0], np.float32)
        if len(xy):
            offset = xy - center
            _, vectors = np.linalg.eigh(offset.T @ offset)
            axis = vectors[:, -1]
            # For the T silhouette the longer, narrower side fixes the sign.
            if np.power(offset @ axis, 3).sum() < 0:
                axis = -axis
        result.append(Region(mask, center, axis))
    return tuple(result)


def body_pose_references(block: Region, centers: np.ndarray) -> np.ndarray:
    """Refer the rigid change to the released T's body origin rather than its silhouette centroid."""
    references = centers.copy()
    if block.present:
        references[1] -= block.axis * (T_BODY_TO_CENTROID_WORLD * block.mask.shape[1] / 512)
    return references


LENGTH_M = 0.12
ORIGIN = np.array([111.5, 111.5])
PIXELS_PER_M = (224 / 2) / ((0.75 - 0.01) * np.tan(np.deg2rad(45 / 2)))
ANGLES = np.deg2rad(np.arange(360))
DIRECTIONS = np.stack((np.cos(ANGLES), np.sin(ANGLES)), axis=-1)
LENGTH_PX = LENGTH_M * PIXELS_PER_M
ARM_SAMPLES = np.linspace(6, LENGTH_PX - 2, 14)[:, None]
HAND_LENGTH_PX = 0.10 * PIXELS_PER_M
LINK_RADIUS_PX = 0.01 * PIXELS_PER_M
ANGLE_OFFSETS = np.array([(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)])


def arm_mask(rgb):
    red, _, blue = np.moveaxis(rgb.astype(np.int16), -1, 0)
    return (red > 158) & (red - blue > 64)


def _sample_score(image, points):
    x, y = np.moveaxis(np.rint(points).astype(np.intp), -1, 0)
    h, w = image.shape
    return image[y.clip(0, h - 1), x.clip(0, w - 1)]


def link_distance(points, start, stop):
    vector = stop - start
    along = np.sum((points - start) * vector, axis=-1) / np.sum(vector * vector, axis=-1)
    return np.linalg.norm(points - (start + np.clip(along, 0.0, 1.0)[..., None] * vector), axis=-1)


@dataclass(frozen=True)
class ArmCorrespondence:
    elbow: np.ndarray
    finger: np.ndarray
    angles: np.ndarray
    support: float


def rgb_pose(rgb):
    """Fit both link directions to the visible silhouette without using qpos."""
    if rgb.shape != (224, 224, 3):
        return None
    mask = arm_mask(rgb)
    if mask.sum() < 90:
        return None
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    arm_vectors = DIRECTIONS[:, None] * ARM_SAMPLES
    first_samples = ORIGIN + arm_vectors
    first_quality = np.minimum(_sample_score(dist, first_samples), 4).mean(axis=-1)
    # Preserve alternative shoulder angles when both links point into the same quadrant.
    available = first_quality.copy()
    first = []
    for _ in range(14):
        candidate = int(available.argmax())
        first.append(candidate)
        available[(candidate + np.arange(-3, 4)) % 360] = -1
    shoulders = np.asarray(first)
    elbows = ORIGIN + LENGTH_PX * DIRECTIONS[shoulders]
    hand_samples = elbows[:, None, None] + arm_vectors[None]
    second_quality = np.minimum(_sample_score(dist, hand_samples), 4).mean(axis=-1)
    hands = np.argsort(second_quality, axis=-1)[:, -4:]
    fingers = elbows[:, None] + LENGTH_PX * DIRECTIONS[hands]
    xy = np.argwhere(mask)[::2, ::-1]
    # The projected pair must explain both legs of the observed silhouette.
    first_error = link_distance(xy, ORIGIN, elbows[:, None])
    second_error = link_distance(xy, elbows[:, None, None], fingers[:, :, None])
    unexplained = np.maximum(np.minimum(first_error[:, None], second_error) - 3.5, 0.0).mean(
        axis=-1
    )
    path_quality = first_quality[shoulders, None] + np.take_along_axis(
        second_quality, hands, axis=-1
    )
    score = path_quality - 4 * unexplained
    row, col = np.unravel_index(score.argmax(), score.shape)
    elbow, finger = elbows[row], fingers[row, col]
    visibility = np.r_[
        _sample_score(mask, first_samples[shoulders[row]]),
        _sample_score(mask, hand_samples[row, hands[row, col]]),
    ].mean()
    if visibility < 0.85:
        return None
    clockwise = ANGLES[[shoulders[row], hands[row, col]]]
    return ArmCorrespondence(
        elbow,
        finger,
        wrap(-np.array((clockwise[0], clockwise[1] - clockwise[0]))),
        float(visibility),
    )


def gripper_mask(red, green, blue):
    return (red - green > 17) & (blue - green > 18) & (blue > 50)


def visible_regions(rgb):
    red, green, blue = np.moveaxis(rgb.astype(np.int16), -1, 0)
    masks = {
        "block": (red > 60) & (red - green > 35) & (red - blue > 25),
        "visible_gripper": gripper_mask(red, green, blue),
    }
    result = {}
    for name, mask in masks.items():
        count, components, stats, centers = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=8
        )
        if count > 1:
            index = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
            if stats[index, cv2.CC_STAT_AREA] >= 8:
                result[name] = (centers[index], components == index)
    return result


STRIDE = 5
STEPS = 25
# Pose coordinates (image pixels, log apparent scale, radians). The periodic
# dimensions and task goal subset describe the observed change in each dataset.
DIMS = {"tworoom": 2, "reacher": 2, "pusht": 5, "cube": 6}
PERIODIC = {"tworoom": (), "reacher": (0, 1), "pusht": (4,), "cube": ()}
GOAL = {"tworoom": (0, 1), "reacher": (0, 1), "pusht": (0, 1, 2, 3, 4), "cube": (0, 1, 2)}


def measure(task, image):
    if image.shape != (224, 224, 3) or image.dtype != np.uint8:
        raise ValueError((image.shape, image.dtype))
    if task == "tworoom":
        _, p = red_agent(image)
        return np.full(2, np.nan) if p is None else p
    if task == "reacher":
        fit = rgb_pose(image)
        return np.full(2, np.nan) if fit is None else fit.angles
    if task == "pusht":
        a, b = regions(image)
        pos = body_pose_references(b, np.stack([a.center, b.center]))
        if not a.present:
            pos[0] = np.nan
        if not b.present:
            pos[1] = np.nan
        return np.r_[pos.ravel(), np.arctan2(b.axis[1], b.axis[0]) if b.present else np.nan]
    if task == "cube":
        masks = visible_regions(image)
        q = np.full((2, 3), np.nan)
        for j, name in enumerate(["block", "visible_gripper"]):
            if name in masks:
                center, mask = masks[name]
                q[j, :2] = center
                q[j, 2] = 0.5 * np.log(mask.sum())
        return q.ravel()
    raise KeyError(task)
