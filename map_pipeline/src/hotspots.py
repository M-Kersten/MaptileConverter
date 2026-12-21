"""Hotspots: the places in a model someone has to look at after every build.

A bridge end that went missing, a platform cut off at an underpass, a tunnel
mouth in the street: each was found by flying round the 3D view, and each
came back after a later change, because nothing looked there again. A hotspot
is such a place with a camera on it, kept so every build is looked at from
there. The 3D view takes a picture from each (the board, *Controlebord*), and
sets it beside the picture the build before took.

**The spots are in RD and NAP**, one file per place under `golden/hotspots/`
(``utrecht.json``), not in a model's own metres. The same square of Utrecht
is built as ``utrecht-fix-test``, ``re-check`` and ``uuuuu``, each with its
own origin; a spot in RD is on every build whose square holds it.

    {"place": "Utrecht", "spots": [
      {"id": "hc-brug-zuid", "title": "...", "note": "...",
       "rd": [136251.6, 455888.5], "nap": 3.4,
       "distance": 60.0, "yaw": 0.5, "pitch": 0.7,
       "hide": ["Buildings"], "added": "2026-12-21"}]}

`rd` and `nap` are the point the camera looks at; `distance`, `yaw` and
`pitch` are the 3D view's own (metres, and radians: yaw 0 looks north, pitch
from level). `hide` names layers (collections of the .blend) switched off for
the picture: the buildings, to see a deck under them.

**The pictures** are a cache, under `work/_hotspots/<id>/`, one per spot and
build: ``<model mtime ns>_<area>.jpg``. The model's time is the `model.blend`
the 3D view was written from (`viewer.json`), so a picture says which build it
is of, and the one before is the newest picture of an older build, whatever
the area was called.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

# The 3D view's camera, clamped as the page clamps it.
MIN_DISTANCE_M = 2.0
MAX_DISTANCE_M = 5000.0
SHOT_SUFFIX = ".jpg"
# A spot id: what `slug` makes, and nothing that leaves its folder.
_ID = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
_SHOT = re.compile(r"^(\d{1,20})_([A-Za-z0-9._-]+)\.jpg$")


@dataclass
class Spot:
    id: str
    title: str
    rd: tuple[float, float]
    nap: float
    distance: float
    yaw: float
    pitch: float
    note: str = ""
    hide: list[str] = field(default_factory=list)
    added: str = ""
    place: str = ""

    def to_json(self) -> dict:
        out = asdict(self)
        out.pop("place")
        out["rd"] = [round(self.rd[0], 2), round(self.rd[1], 2)]
        out["nap"] = round(self.nap, 2)
        out["distance"] = round(self.distance, 1)
        out["yaw"] = round(self.yaw, 3)
        out["pitch"] = round(self.pitch, 3)
        return out

    def inside(self, bbox_rd) -> bool:
        x0, y0, x1, y1 = (float(v) for v in bbox_rd)
        return x0 <= self.rd[0] <= x1 and y0 <= self.rd[1] <= y1

    def camera(self, origin) -> dict:
        """The 3D view's camera on this spot, in a model with `origin`
        (``origin_rd`` x and y, ``ground_z_offset_nap``): X east of the
        origin, Y up from the offset, Z south of the origin."""
        ox, oy, oz = (float(v) for v in origin)
        return {
            "target": [self.rd[0] - ox, self.nap - oz, oy - self.rd[1]],
            "distance": self.distance,
            "yaw": self.yaw,
            "pitch": self.pitch,
        }


def spot_from_camera(camera: dict, origin, *, title: str, note: str = "",
                     hide=(), place: str = "", spot_id: str = "") -> Spot:
    """A spot where the 3D view's `camera` looks, in a model with `origin`."""
    ox, oy, oz = (float(v) for v in origin)
    x, y, z = (float(v) for v in camera["target"])
    distance = min(max(float(camera["distance"]), MIN_DISTANCE_M), MAX_DISTANCE_M)
    title = str(title).strip()
    if not title:
        raise ValueError("geef de plek een naam")
    return Spot(
        id=spot_id or slug(title),
        title=title,
        note=str(note or "").strip(),
        rd=(x + ox, oy - z),
        nap=y + oz,
        distance=distance,
        # The view turns the short way round, so its yaw wanders past 2 pi.
        yaw=math.remainder(float(camera["yaw"]), 2 * math.pi),
        pitch=float(camera["pitch"]),
        hide=[str(h) for h in hide],
        added=date.today().isoformat(),
        place=place,
    )


def slug(text: str) -> str:
    """A spot id from its title: lower case, a-z 0-9 and dashes."""
    plain = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    words = re.sub(r"[^a-z0-9]+", "-", plain.lower()).strip("-")
    return (words or "plek")[:48].rstrip("-")


def id_ok(spot_id: str) -> bool:
    return bool(_ID.match(str(spot_id)))


def place_ok(place: str) -> bool:
    """A place file's name: one file inside the hotspot folder."""
    return bool(place) and bool(re.match(r"^[a-z0-9][a-z0-9_-]{0,47}$", place))


def _spot(entry: dict, place: str) -> Spot | None:
    try:
        rd = entry["rd"]
        spot = Spot(
            id=str(entry["id"]),
            title=str(entry.get("title") or entry["id"]),
            note=str(entry.get("note") or ""),
            rd=(float(rd[0]), float(rd[1])),
            nap=float(entry.get("nap", 0.0)),
            distance=float(entry.get("distance", 60.0)),
            yaw=float(entry.get("yaw", 0.0)),
            pitch=float(entry.get("pitch", 0.6)),
            hide=[str(h) for h in entry.get("hide") or []],
            added=str(entry.get("added") or ""),
            place=place,
        )
    except (KeyError, TypeError, ValueError, IndexError):
        return None
    return spot if id_ok(spot.id) else None


def read_place(path: Path) -> tuple[str, list[Spot]]:
    """A place file's title and its spots; a spot that does not parse is
    left out rather than taking the board down with it."""
    data = json.loads(path.read_text(encoding="utf-8"))
    spots = [s for s in (_spot(e, path.stem) for e in data.get("spots") or []) if s is not None]
    return str(data.get("place") or path.stem), spots


def load_spots(folder: Path) -> list[Spot]:
    """Every spot of every place file in `folder`, ids unique across them
    (the first file in name order keeps one that is in two)."""
    out, seen = [], set()
    for path in sorted(Path(folder).glob("*.json")):
        try:
            _, spots = read_place(path)
        except (OSError, ValueError):
            continue
        for spot in spots:
            if spot.id not in seen:
                seen.add(spot.id)
                out.append(spot)
    return out


def places(folder: Path) -> list[str]:
    return sorted(p.stem for p in Path(folder).glob("*.json"))


def add_spot(folder: Path, spot: Spot) -> Spot:
    """Write `spot` into its place's file, making the file if it is new and
    the id unique among all places (``-2``, ``-3`` and so on)."""
    if not place_ok(spot.place):
        raise ValueError("de plaats mag alleen kleine letters, cijfers, - en _ bevatten")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    taken = {s.id for s in load_spots(folder)}
    base, n = spot.id if id_ok(spot.id) else slug(spot.title), 1
    spot.id = base
    while spot.id in taken:
        n += 1
        spot.id = f"{base[:60]}-{n}"
    path = folder / f"{spot.place}.json"
    data = {"place": spot.place, "spots": []}
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        data.setdefault("spots", [])
    data["spots"].append(spot.to_json())
    partial = path.with_name(path.name + ".part")
    partial.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    partial.replace(path)
    return spot


def shot_name(built_ns: int, area: str) -> str:
    return f"{int(built_ns)}_{area}{SHOT_SUFFIX}"


def shots_of(folder: Path, spot_id: str) -> list[dict]:
    """The pictures taken of a spot, oldest build first:
    ``{"file", "built_ns", "area"}``."""
    root = Path(folder) / spot_id
    if not id_ok(spot_id) or not root.is_dir():
        return []
    out = []
    for path in root.iterdir():
        match = _SHOT.match(path.name)
        if match:
            out.append({"file": path.name, "built_ns": int(match[1]), "area": match[2]})
    return sorted(out, key=lambda s: (s["built_ns"], s["area"]))


def this_and_before(shots: list[dict], built_ns: int, area: str) -> tuple[dict | None, dict | None]:
    """This build's picture, and the newest of a build older than it."""
    now = next((s for s in shots if s["built_ns"] == built_ns and s["area"] == area), None)
    older = [s for s in shots if s["built_ns"] < built_ns]
    return now, (older[-1] if older else None)
