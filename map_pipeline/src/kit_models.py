"""The kit's models: the .glb files in assets/kit, read with numpy alone.

They are modelled in Blender (blender/kit/) and exported one piece per file,
the crane's parts as the nodes of crane_kit.glb. Each node becomes a `Piece`:
its triangles, a normal per vertex, a material name per triangle, and the
extras the modeller left on it (kit_stretch_z, kit_top_m, ...). Z up, metres,
the origin at the foot, as modelled; glTF's Y-up is undone on the way in.

Two kinds of reader use them. The harbour (src/harbour_kit.py) places them
here, in RD. The street furniture is placed in Blender, which only gets what
it bundles: `write_kit_models` packs every piece into one .npz beside
scene.json for it (blender/scene/kit_models.py reads it back).
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

KIT_DIR = Path(__file__).resolve().parents[1] / "assets" / "kit"
MODELS_FILE = "kit_models.npz"

_COMPONENTS = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
_TRIANGLES = 4


@dataclass(frozen=True)
class Piece:
    """One modelled piece, or one part of the crane kit."""

    name: str
    vertices: np.ndarray        # (V, 3), Z up
    normals: np.ndarray         # (V, 3), unit
    faces: np.ndarray           # (F, 3) into vertices, counter-clockwise seen from outside
    face_material: np.ndarray   # (F,) into materials
    materials: tuple[str, ...]
    extras: dict = field(default_factory=dict)

    @property
    def height(self) -> float:
        return float(self.vertices[:, 2].max()) if len(self.vertices) else 0.0

    def face_material_names(self) -> np.ndarray:
        return np.asarray(self.materials, dtype=object)[self.face_material]

    def stretched_z(self, height: float) -> "Piece":
        """As tall as `height`, the stretch zone (kit_stretch_z) taking it all,
        so a lamp's head and foot keep their size. Scaled evenly in Z when the
        piece has no zone."""
        zone = self.extras.get("kit_stretch_z")
        if zone is None:
            return self.scaled(1.0, 1.0, height / self.height) if self.height > 0 else self
        z = stretch(self.vertices[:, 2], float(zone[0]), float(zone[1]), self.height, height)
        return replace(self, vertices=np.column_stack([self.vertices[:, :2], z]))

    def stretched_x(self, length: float) -> "Piece":
        """A crane member as long as `length`, along its stretch zone (kit_stretch_x)."""
        s0, s1 = self.extras.get("kit_stretch_x", (0.0, self.extras.get("kit_length_m", 1.0)))
        x = stretch(self.vertices[:, 0], float(s0), float(s1),
                    float(self.extras.get("kit_length_m", s1)), length)
        return replace(self, vertices=np.column_stack([x, self.vertices[:, 1:]]))

    def scaled(self, sx: float, sy: float, sz: float) -> "Piece":
        return self.transformed(np.diag([sx, sy, sz]))

    def transformed(self, linear, offset=(0.0, 0.0, 0.0)) -> "Piece":
        """Through `linear` (3x3) then moved by `offset`. Normals follow the
        inverse transpose; a mirroring matrix turns the faces round as well."""
        linear = np.asarray(linear, dtype=np.float64)
        vertices = self.vertices @ linear.T + np.asarray(offset, dtype=np.float64)
        normals = self.normals @ np.linalg.inv(linear)
        length = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = normals / np.where(length > 0, length, 1.0)
        faces = self.faces if np.linalg.det(linear) > 0 else self.faces[:, ::-1]
        return replace(self, vertices=vertices, normals=normals, faces=faces)

    def placed(self, x: float, y: float, z: float, spin: float = 0.0, scale=1.0) -> "Piece":
        """Turned `spin` about Z, scaled (one number or three), stood at (x, y, z)."""
        c, s = np.cos(spin), np.sin(spin)
        turn = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        return self.transformed(turn @ np.diag(np.broadcast_to(scale, 3)), (x, y, z))

    def triangles(self) -> np.ndarray:
        """(F, 3, 3): each triangle's corners."""
        return self.vertices[self.faces]

    def corner_normals(self) -> np.ndarray:
        """(F, 3, 3): each triangle's corners' normals."""
        return self.normals[self.faces]


def stretch(v: np.ndarray, s0: float, s1: float, length: float, target: float) -> np.ndarray:
    """Lengthen along one axis by `target - length`, all of it between s0 and s1:
    what lies before s0 stays, what lies past s1 moves by the whole change."""
    v = np.asarray(v, dtype=np.float64)
    grow = target - length
    if s1 <= s0:
        return np.where(v >= s1, v + grow, v)
    t = np.clip((v - s0) / (s1 - s0), 0.0, 1.0)
    return v + t * grow


def _accessor(gltf: dict, binary: bytes, index: int) -> np.ndarray:
    accessor = gltf["accessors"][index]
    view = gltf["bufferViews"][accessor["bufferView"]]
    dtype = np.dtype(_COMPONENTS[accessor["componentType"]])
    width = _WIDTHS[accessor["type"]]
    count = int(accessor["count"])
    start = int(view.get("byteOffset", 0)) + int(accessor.get("byteOffset", 0))
    item = dtype.itemsize * width
    stride = int(view.get("byteStride", 0)) or item
    if stride == item:
        values = np.frombuffer(binary, dtype, count=count * width, offset=start)
    else:
        rows = np.frombuffer(binary, np.uint8, count=stride * (count - 1) + item, offset=start)
        rows = np.lib.stride_tricks.as_strided(rows, shape=(count, item), strides=(stride, 1))
        values = np.frombuffer(rows.copy().tobytes(), dtype)
    return values.reshape(count, width) if width > 1 else values


def _node_matrix(node: dict) -> np.ndarray:
    """The node's own transform (no parents: the kit's nodes have none)."""
    if "matrix" in node:
        return np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4).T
    x, y, z, w = node.get("rotation", (0.0, 0.0, 0.0, 1.0))
    turn = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    matrix = np.eye(4)
    matrix[:3, :3] = turn @ np.diag(node.get("scale", (1.0, 1.0, 1.0)))
    matrix[:3, 3] = node.get("translation", (0.0, 0.0, 0.0))
    return matrix


# glTF is Y up, the pipeline Z up: (x, y, z) in the file is (x, -z, y) here.
_Y_UP_TO_Z_UP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


def read_glb(path: Path) -> dict[str, Piece]:
    """Every node with a mesh in one .glb, by node name."""
    data = Path(path).read_bytes()
    magic, version, length = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF" or version != 2:
        raise ValueError(f"{path}: not a glTF 2.0 binary")
    gltf, binary, offset = None, b"", 12
    while offset < length:
        size, kind = struct.unpack_from("<I4s", data, offset)
        chunk = data[offset + 8:offset + 8 + size]
        if kind == b"JSON":
            gltf = json.loads(chunk)
        elif kind == b"BIN\x00":
            binary = chunk
        offset += 8 + size
    if gltf is None:
        raise ValueError(f"{path}: no JSON chunk")

    names = [m.get("name", f"material_{i}") for i, m in enumerate(gltf.get("materials", []))]
    pieces = {}
    for node in gltf.get("nodes", []):
        if "mesh" not in node:
            continue
        verts, norms, faces, face_mat, mats = [], [], [], [], []
        base = 0
        for primitive in gltf["meshes"][node["mesh"]]["primitives"]:
            if primitive.get("mode", _TRIANGLES) != _TRIANGLES:
                raise ValueError(f"{path}: {node.get('name')} is not triangles")
            attributes = primitive["attributes"]
            p = _accessor(gltf, binary, attributes["POSITION"]).astype(np.float64)
            n = _accessor(gltf, binary, attributes["NORMAL"]).astype(np.float64)
            if "indices" in primitive:
                tri = _accessor(gltf, binary, primitive["indices"]).astype(np.int64).reshape(-1, 3)
            else:
                tri = np.arange(len(p), dtype=np.int64).reshape(-1, 3)
            material = names[primitive["material"]] if "material" in primitive else "metal"
            if material not in mats:
                mats.append(material)
            verts.append(p)
            norms.append(n)
            faces.append(tri + base)
            face_mat.append(np.full(len(tri), mats.index(material), dtype=np.int64))
            base += len(p)
        matrix = _node_matrix(node)
        linear = _Y_UP_TO_Z_UP @ matrix[:3, :3]
        vertices = np.vstack(verts) @ linear.T + _Y_UP_TO_Z_UP @ matrix[:3, 3]
        normals = np.vstack(norms) @ np.linalg.inv(linear)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        name = node.get("name", f"node_{len(pieces)}")
        pieces[name] = Piece(name, vertices, normals, np.vstack(faces), np.concatenate(face_mat),
                             tuple(mats), dict(node.get("extras", {})))
    return pieces


@lru_cache(maxsize=4)
def _load(kit_dir: str) -> dict[str, Piece]:
    pieces: dict[str, Piece] = {}
    for path in sorted(Path(kit_dir).glob("*.glb")):
        pieces.update(read_glb(path))
    return pieces


def load_kit(kit_dir: Path = KIT_DIR) -> dict[str, Piece]:
    """Every piece in the kit folder, by name: each file's nodes."""
    return dict(_load(str(Path(kit_dir).resolve())))


def write_kit_models(work_dir: Path, kit_dir: Path = KIT_DIR) -> Path | None:
    """Pack every piece into one .npz for the Blender stage, which cannot read
    glTF without the add-on and should not need to. None with no kit."""
    pieces = load_kit(kit_dir)
    if not pieces:
        return None
    materials = sorted({m for p in pieces.values() for m in p.materials})
    arrays = {
        "names": np.array(list(pieces), dtype=str),
        "materials": np.array(materials, dtype=str),
        "extras": np.array([json.dumps(p.extras) for p in pieces.values()], dtype=str),
    }
    for i, piece in enumerate(pieces.values()):
        to_global = np.array([materials.index(m) for m in piece.materials], dtype=np.int16)
        arrays[f"vertices_{i}"] = piece.vertices.astype(np.float32)
        arrays[f"normals_{i}"] = piece.normals.astype(np.float32)
        arrays[f"faces_{i}"] = piece.faces.astype(np.int32)
        arrays[f"material_{i}"] = to_global[piece.face_material]
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    path = work_dir / MODELS_FILE
    np.savez_compressed(path, **arrays)
    return path


__all__ = ["KIT_DIR", "MODELS_FILE", "Piece", "load_kit", "read_glb", "stretch",
           "write_kit_models"]
