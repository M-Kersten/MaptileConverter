"""The kit's modelled pieces, as src/kit_models.py packs them (kit_models.npz).

Blender reads no glTF here: the Python side has read the .glb files already,
Z up with the origin at each piece's foot. This turns a piece into a `Part`
standing in the scene -- turned, scaled, stretched -- with an atlas patch per
face, which `furniture.py` gathers into its objects like its boxes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

# Patches a model's swap_ material becomes, chosen per object.
SWAP_FRAME = ("black", "blue", "green", "red", "grey")
SWAP_CANVAS = ("canvas", "green", "red", "blue", "black")


@dataclass(frozen=True)
class Model:
    name: str
    vertices: np.ndarray       # (V, 3)
    normals: np.ndarray        # (V, 3)
    faces: np.ndarray          # (F, 3)
    face_material: tuple       # (F,) material names
    extras: dict

    @property
    def height(self) -> float:
        return float(self.vertices[:, 2].max())

    def stretched_z(self, height: float) -> "Model":
        """`height` tall, the stretch zone (kit_stretch_z) taking the change;
        scaled in Z when there is no zone."""
        zone = self.extras.get("kit_stretch_z")
        z = self.vertices[:, 2]
        if zone is None:
            z = z * (height / self.height)
        else:
            s0, s1 = float(zone[0]), float(zone[1])
            z = z + np.clip((z - s0) / max(s1 - s0, 1e-9), 0.0, 1.0) * (height - self.height)
        return replace(self, vertices=np.column_stack([self.vertices[:, :2], z]))


@dataclass
class Part:
    """Geometry ready for an object: a normal per vertex, a patch per face."""

    vertices: np.ndarray
    faces: np.ndarray
    face_uv: np.ndarray       # (F, 2)
    normals: np.ndarray       # (V, 3)


def load_models(path: Path) -> dict[str, Model]:
    """Every piece in kit_models.npz, by name; nothing without the file."""
    if not Path(path).is_file():
        return {}
    data = np.load(path)
    materials = [str(m) for m in data["materials"]]
    models = {}
    for i, (name, extras) in enumerate(zip(data["names"], data["extras"])):
        models[str(name)] = Model(
            str(name),
            np.asarray(data[f"vertices_{i}"], dtype=np.float64),
            np.asarray(data[f"normals_{i}"], dtype=np.float64),
            np.asarray(data[f"faces_{i}"], dtype=np.int64),
            tuple(materials[k] for k in data[f"material_{i}"]),
            json.loads(str(extras)),
        )
    return models


def place(model: Model, x: float, y: float, z: float, spin: float, uv: dict,
          scale=1.0, pitch: float = 0.0, swaps: dict | None = None) -> Part:
    """`model` scaled (a number or three), tipped `pitch` about its own Y (its
    +X end up), turned `spin` about Z and stood at (x, y, z). Each face takes
    the atlas patch of its material; a swap_ material the patch `swaps`
    names, else the first of its colours."""
    scale = np.broadcast_to(np.asarray(scale, dtype=np.float64), 3)
    cp, sp = np.cos(pitch), np.sin(pitch)
    tip = np.array([[cp, 0.0, -sp], [0.0, 1.0, 0.0], [sp, 0.0, cp]])
    c, s = np.cos(spin), np.sin(spin)
    turn = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    linear = turn @ tip @ np.diag(scale)
    vertices = model.vertices @ linear.T + np.array([x, y, z])
    normals = model.normals @ np.linalg.inv(linear)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    faces = model.faces if np.linalg.det(linear) > 0 else model.faces[:, ::-1]
    return Part(vertices, faces, face_patches(model.face_material, uv, swaps), normals)


def face_patches(names, uv: dict, swaps: dict | None = None) -> np.ndarray:
    """(F, 2): the atlas patch of each face's material."""
    swaps = swaps or {}
    defaults = {"swap_frame": SWAP_FRAME[0], "swap_canvas": SWAP_CANVAS[0],
                "swap_container": "grey", "swap_crane": "blue"}
    table = {}
    for name in set(names):
        patch = swaps.get(name, defaults.get(name, name))
        table[name] = uv.get(patch, uv["metal"])
    return np.array([table[n] for n in names], dtype=np.float64).reshape(-1, 2)


def box_part(vertices, faces, patch) -> Part:
    """A proxy's box (or prism) as a Part: flat, a normal per face corner."""
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    corners = vertices[faces]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    # Every corner its own vertex, so each face keeps its own normal.
    return Part(corners.reshape(-1, 3), np.arange(len(faces) * 3).reshape(-1, 3),
                np.tile(np.asarray(patch, dtype=np.float64), (len(faces), 1)),
                np.repeat(normal, 3, axis=0))


__all__ = ["Model", "Part", "SWAP_CANVAS", "SWAP_FRAME", "box_part", "face_patches",
           "load_models", "place"]
