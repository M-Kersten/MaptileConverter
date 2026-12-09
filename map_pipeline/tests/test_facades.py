"""Tests for src/facades/: the stage, the rows, the style table, and the
buildings Blender makes of what the stage writes."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import shapely

from src.materials import material
from tests.helpers import HAVE_BPY, REPO_ROOT
from tests.test_facets import box


def _area(buildings):
    from src.buildings import BuildingSet, assign_archetypes

    result = BuildingSet(buildings=list(buildings))
    assign_archetypes(result)
    return result


def _surfaces(*polygons):
    rings = [[np.asarray(p.exterior.coords)] for p in polygons]
    return types.SimpleNamespace(roads=[types.SimpleNamespace(rings=r) for r in rings])


class TestStyles(unittest.TestCase):
    """Appendix B as data."""

    def test_every_material_the_styles_and_palette_name_is_a_table_row(self):
        from src.facades.roofs import PALETTE_MATERIALS
        from src.facades.styles import FRAME_MATERIALS, STYLES, WALL_MATERIALS

        self.assertEqual(set(WALL_MATERIALS), set(STYLES))
        names = {n for names in (*WALL_MATERIALS.values(), *FRAME_MATERIALS.values()) for n in names}
        names |= {n for kind in PALETTE_MATERIALS.values() for n in kind.values()}
        for name in names:
            material(name)  # raises for a name the table does not have

    def test_eras_keep_the_year_boundaries_of_the_painted_facades(self):
        from src.buildings import ARCH_HOUSE, ARCH_INDUSTRIAL, ARCH_MONUMENTAL, ARCH_STRUCTURE
        from src.facades.styles import era_of

        for year, era in ((1650, "historic"), (1920, "historic"), (1921, "interbellum"),
                          (1945, "interbellum"), (1946, "postwar"), (1975, "postwar"),
                          (2000, "modern"), (2001, "contemporary"), (None, "modern")):
            self.assertEqual(era_of(year, ARCH_HOUSE), era, year)
        self.assertEqual(era_of(1650, ARCH_MONUMENTAL), "monumental")
        self.assertEqual(era_of(1990, ARCH_INDUSTRIAL), "industrial")
        self.assertEqual(era_of(1911, ARCH_INDUSTRIAL), "historic")
        self.assertEqual(era_of(2014, ARCH_STRUCTURE), "structure")


class TestRows(unittest.TestCase):
    """A terrace of one build year is one design."""

    def test_touching_buildings_of_one_year_share_a_seed(self):
        from src.facades import row_seeds

        a, b = box("0001"), box("0002", at=(10.0, 0.0))
        c = box("0003", at=(20.0, 0.0))
        c.build_year = 1931
        apart = box("0004", at=(60.0, 0.0))
        items = [a, b, c, apart]
        seeds = row_seeds(items, [x.footprint for x in items])
        self.assertEqual(seeds[0], seeds[1])
        self.assertNotEqual(seeds[1], seeds[2])
        self.assertNotEqual(seeds[0], seeds[3])
        again = row_seeds(items[::-1], [x.footprint for x in items[::-1]])
        self.assertEqual(list(again[::-1]), list(seeds))


class TestStage(unittest.TestCase):
    """What `build_facades` writes for Blender."""

    def _build(self, buildings, surfaces=None):
        from src.facades import build_facades

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        section = build_facades(
            _area(buildings), usage=None, surfaces=surfaces or _surfaces(), aerial=None,
            work_dir=Path(tmp.name),
        )
        return section, dict(np.load(Path(tmp.name) / section["file"]))

    def test_every_face_wears_a_table_material_with_metre_uvs(self):
        west, east = box("0001"), box("0002", at=(10.0, 0.0))
        section, data = self._build([west, east], _surfaces(shapely.box(-5, -12, 25, -2)))
        names = [str(n) for n in data["materials"]]
        for name in names:
            material(name)
        self.assertNotIn("M_aerial", names)
        self.assertEqual(section["facets"], {"blind": 2, "street": 2, "yard": 4})
        self.assertEqual(len(data["tris"]), section["triangles"])
        self.assertEqual(set(data["owner"].tolist()), {0, 1})
        self.assertEqual(list(data["function"]), ["unknown", "unknown"])
        self.assertEqual(list(data["archetype"]), ["house", "house"])
        # The two share a row, so a wall material.
        walls = {names[m] for m, t in zip(data["material"], data["tris"])
                 if np.ptp(t[:, 2]) > 0 and names[m].startswith("Gevel_")}
        self.assertEqual(len(walls), 1)
        # Walls: metres round the footprint and up from the ground.
        wall = np.array([n.startswith("Gevel_") for n in names])[data["material"]]
        uv = data["uvs"][wall & (data["owner"] == 0)]
        self.assertAlmostEqual(float(np.ptp(uv[..., 0])), 32.0, places=4)
        self.assertAlmostEqual(float(uv[..., 1].min()), 0.0, places=4)
        self.assertAlmostEqual(float(uv[..., 1].max()), 9.0, places=4)

    def test_a_turbine_is_a_plain_mast(self):
        """Appendix C's turbine as a made-up building: 136 m on 20 m2, no
        storeys, no function. Concrete or steel all over, roof included."""
        turbine = box("0879100000024198", size=(4.5, 4.5, 136.0))
        turbine.build_year = 2014
        section, data = self._build([turbine])
        self.assertEqual(list(data["archetype"]), ["structure"])
        self.assertEqual(len(data["materials"]), 1)
        self.assertIn(str(data["materials"][0]), ("Beton", "Staal"))
        self.assertEqual(section["roof_faces"], {str(data["materials"][0]): 1})


_BUILD = """
import json
import sys
from pathlib import Path

sys.path[:0] = sys.argv[1:3]
import bpy
from scene.buildings import build_buildings

bpy.ops.wm.read_factory_settings(use_empty=True)
work = Path(sys.argv[3])
scene = {"facade": {"file": "buildings.npz"}, "origin_rd": [5.0, 3.0], "ground_z_offset_nap": 0.0}
objects = build_buildings(scene, work, work)
print(json.dumps({obj.name: {
    "props": {k: obj[k] for k in ("bag_id", "build_year", "function", "archetype")},
    "materials": [m.name for m in obj.data.materials],
    "triangles": len(obj.data.polygons),
    "location": list(obj.location),
} for obj in objects}))
"""


@unittest.skipUnless(HAVE_BPY, "needs the pip bpy module")
class TestBuildingsInBlender(unittest.TestCase):
    """One `Pand_<BAG id>` per building, on table materials, with the
    properties of contract 4.4."""

    def test_one_object_per_building_with_its_properties(self):
        from src.facades import build_facades

        buildings = _area([box("0344100000000001"), box("0344100000000002", at=(30.0, 0.0))])
        buildings.buildings[0].function = 0  # residential
        with tempfile.TemporaryDirectory() as tmp:
            section = build_facades(buildings, usage=None, surfaces=_surfaces(), aerial=None,
                                    work_dir=Path(tmp))
            result = subprocess.run(
                [sys.executable, "-c", _BUILD, str(REPO_ROOT), str(REPO_ROOT / "blender"), tmp],
                capture_output=True, text=True, timeout=600,
            )
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])
        made = json.loads(result.stdout.strip().splitlines()[-1])
        self.assertEqual(sorted(made), ["Pand_0344100000000001", "Pand_0344100000000002"])
        first = made["Pand_0344100000000001"]
        self.assertEqual(first["props"], {
            "bag_id": "NL.IMBAG.Pand.0344100000000001", "build_year": 1930,
            "function": "residential", "archetype": "house",
        })
        self.assertEqual(made["Pand_0344100000000002"]["props"]["function"], "unknown")
        self.assertEqual(sum(m["triangles"] for m in made.values()), section["triangles"])
        for name in (n for m in made.values() for n in m["materials"]):
            material(name)
        # Standing on its origin, on the ground under its middle.
        np.testing.assert_allclose(first["location"], [0.0, 0.0, 0.0], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
