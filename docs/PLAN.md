# TerreinLab: plan for a high-quality Unity result

Written 2026-12-08 on branch `ccr-071d37a0-g6swxq`. Companion file: `docs/ASSETS.md`.

This file is the plan and the state. An orchestrating agent reads it in full,
runs the phases in order, hands each work package to a sub-agent and writes
what happened into the progress log at the end. A new session resumes from
that log. Nothing here has been built yet, apart from `map_pipeline/tools/review_render.py`.

Contents

1. Decisions
2. The design in short
3. Where the project stands
4. Contract v1
5. Rules for every agent
6. How work is checked
7. Phases and work packages
8. Orchestration
9. Decisions and defaults
10. Kick-off prompt
11. Progress log
Appendix A. Material table v1
Appendix B. Facade style table
Appendix C. Golden areas

---

## 1. Decisions

Taken by the owner on 2026-12-08.

1. The Blender file keeps the clean flat style the modellers work in. Unity gets the high quality look.
2. Shadow removal from the aerial photo goes.
3. Renders are not a product. NVIDIA FLIP is dropped.
4. Assets that must come from outside are listed in `docs/ASSETS.md`.
5. Materials get an upgrade.
6. Facades get a facelift.
7. The code gets simpler, not larger.

Added by the owner later that day, after reading the plan:

8. No cars and no boats. The feature leaves the pipeline.
9. No skies. The Unity project brings its own.
10. Unity 6000.7 with URP.
11. A Unity importer package is the way in.
12. The survey style is retired.
13. The owner supplies the trees, from 2026-12-09.

## 2. The design in short

**One geometry, two looks. Material names are the contract.**

The pipeline keeps writing one model. Every face carries a material with a
name from one table (`Asfalt`, `Gevel_Baksteen_Rood`, `Dak_Pannen_Oranje`,
`Glas`). In Blender that name is a flat colour, as the modellers have it
today. In Unity the same name is a PBR material from a shared library, put on
by an import script. The pipeline paints no textures any more. It writes
geometry, material names, UVs in metres and a list of placements.

Three things follow.

- **Ground and roofs** stop wearing the aerial photo at eye level. They get
  tiling materials at true scale. The photo stays on the ground no layer
  covers and decides which roof material a roof gets.
- **Facades** become geometry: real openings with reveals, frames, glass,
  sills and doors, laid out per wall from the building's age and use. The
  painted window tiles go.
- **Repeated objects** (trees, street furniture) are placements in one
  manifest. The model carries simple stand-ins. Unity swaps a stand-in for a
  prefab as soon as one exists for its key, and reports what is still missing.

The Unity side is a small package of editor scripts in this repository. It
sets the import options, builds the material library, spawns prefabs and
saves screenshots from fixed spots. No hand-made `.mat`,
`.prefab` or shader graph files.

## 3. Where the project stands

Measured on 2026-12-08 at commit `45467c9`.

### Code

`map_pipeline/` holds 48,939 lines. The large files:

| File | Lines | Note |
|---|---|---|
| `tests/test_pipeline.py` | 12,247 | 593 tests in 77 classes, one file |
| `blender/process.py` | 3,468 | the whole scene build |
| `README.md` | 2,272 | |
| `src/terrain_mesh.py` | 1,924 | survey terrain; the layered mesher imports helpers from it |
| `src/roads.py` | 1,489 | survey-style road meshes |
| `src/validate.py` | 1,472 | |
| `src/barriers.py` | 1,398 | |
| `src/buildings.py` | 1,328 | 3DBAG reader, archetypes |
| `pipeline.py` | 1,269 | the stage list |
| `src/trees.py` | 1,239 | |
| `src/surfaces.py` | 1,223 | BGT surfaces, land cover |
| `src/layered_mesh.py` | 1,201 | the `quads` mesher |
| `src/facade.py` | 1,200 | paints facade tiles |
| `blender/maptile_tools.py` | 1,168 | the modellers' Blender add-on, shipped with each model |
| `src/layered.py` | 1,018 | layers, flat materials, priority |
| `src/relight.py` | 585 | shadow removal |
| `src/ribcage_mesh.py` | 484 | alternative mesher |
| `src/textures.py` | 286 | fetches wall photos from Poly Haven |
| `blender/preview.py` | 189 | preview render |
| `src/facade_uv.py` | 156 | fits painted bays to walls |

There is no Unity code, no CI and no licence file. The README says: "The
pipeline stops there: no Unity layer and no WebGL build". It names no Unity
version and no render pipeline.

### What a build produces

`output/<area>/`: `model.blend`, `model.fbx`, `aerial.png`, facade PNGs with
normal maps, atlas PNGs (`tree.png`, `fence.png`, `furniture.png`,
`structure.png`, `rail.png`), `trees.json`, `vehicles.json` (when cars are
on), `landcover.png` with `landcover.json`, `metadata.json`,
`maptile_tools.py`, `ATTRIBUTION.txt`.

Three areas were built for the review:

| | Utrecht centre 800 m | Hazeldonk 1 km | Arnhem Bronbeek 1 km |
|---|---|---|---|
| Style | layered | layered | survey |
| Mesh objects | 4,775 | 3,106 | 12,145 |
| Triangles | 731,093 | 335,580 | 1,431,216 |
| Buildings | 2,044 | 50 | 1,245 |
| Trees (registered) | 2,708 (908) | 3,038 (228) | 10,697 (589) |
| Street furniture | 1,829 | 211 | 185 |
| Cars | off | off | 955 |
| Materials | 38 | 24 | 37 |

Lights, cameras and LOD objects: none in any of them.

### What is wrong with the look

Found in the review, with pictures, at eye level (1.7 m):

1. Ground is a flat colour or a blurred photo. No material has a scale.
2. Facades are one painted tile repeated. There is no door on any house. Brick courses come out about 0.13 m high where real ones are 0.0625 m.
3. Roofs wear the aerial photo, shadows included.
4. Shadow removal leaves colour blocks and teal and pink casts. It ran at a fit of r = 0.16 on Hazeldonk.
5. A wind turbine of 136 m is classed as a tower block of 45 storeys and gets windows. Distribution sheds get house windows.
6. Trees are 12 shapes of 52 to 84 triangles.
7. Nothing in the process looks at the result from the street.

### Facts about the code that the plan leans on

- `src/buildings.py` `_extract_feature` (line 414) reads the 3DBAG CityJSON
  surfaces with their semantics. The wall polygons exist as rings there,
  before `triangulate_surface` (line 289) turns them into triangles. The
  facade work starts from those rings.
- `classify_archetype` (line 750) sends anything tall with an unknown storey
  count to `ARCH_APARTMENT`. That is the turbine bug.
- `blender/scene/ground.py` `build_layered` (`blender/process.py` line 1245
  before P0.5): the ground is one sheet in
  pieces. Every ground face is in exactly one object. The terrain object
  holds what no layer covers and wears `M_aerial`. The layer objects
  (`<Prefix>_Wegen`, `_Snelweg`, `_Voetpaden`, `_Gras`) wear flat materials.
  All of them carry one UV set, the planar photo UV.
- `build_buildings` (line 1534) makes one object `Pand_<BAG id>` per building
  with custom properties `bag_id` and `build_year`. Roofs use `M_aerial`.
- `src/layered.py` holds the seven flat materials and the priority list that
  maps BGT surfaces to them. The names come from the modellers' file:
  `Asfalt`, `Bakstenen`, `Fietspad`, `Verharding`, `Beton_Geel`, `Beton`,
  `Gras`. Others in use: `Hout`, `Staal`, `Meerpaal`, `Water`.
- `src/furniture.py` reads BGT `paal`, `straatmeubilair`, `kast`, `bak` and
  `mast` and merges everything into one mesh. There is no manifest for it.
- `FBX_SETTINGS` (line 3024) exports meshes and empties with custom
  properties, axis conversion left on the root objects. Unity takes it off
  with "Bake Axis Conversion".
- The FBX layers are parents: `Buildings`, `Trees`, `Street furniture`,
  `Barriers`, `Structures`, `Rail`, and the ground objects.
- Shadow removal is used from: `pipeline.py` lines 100 to 107 and the stage
  at 876, `src/roads.py` 1428 and 1448 (`burn_triangles`), `src/trees.py`
  1114 (`bake_canopy_shade`), `src/surfaces.py` 1083
  (`blend_surface_detail`), `src/config.py` 96, 238 and 328, `ui/server.py`
  350 and 351.
- Module ties that make deleting the survey style more than removing files:
  `src/layered_mesh.py` imports `_ccw`, `_fill`, `_key`, `_snap`,
  `_quad_score`, `_parts` and `GRID_SIZE` from `src/terrain_mesh.py`.
  `src/surfaces.py` line 604 imports `build_road_mesh` from `src/roads.py`,
  and line 1104 imports `_value_noise` from `src/facade.py`.
- The tests are `unittest`, one file per module since P0.5.
  `TERREINLAB_OFFLINE=1 python -m unittest discover -s tests -t .` skips
  the network tests. The README asks for a run on NumPy 1 and NumPy 2.
- The Blender stage runs through the pip module `bpy` 5.2 on Python 3.13, or
  through a Blender executable passed with `--blender`.

### The machines

- **Cloud container** (where this plan was written): 4 cores, 15 GB, no GPU,
  no display, no Unity. PDOK, 3DBAG and Poly Haven are reachable. The
  Workbench preview fails for lack of libEGL. Cycles on the CPU works.
  `map_pipeline/.venv` is not in git: create it with Python 3.13 and
  `pip install -r requirements.txt`.
- **A machine with the Unity Editor** is needed for package D and for the
  final check. Unity runs there in batch mode. See section 6. The owner
  uses Unity 6000.7 with URP.

## 4. Contract v1

Phase 1 turns this section into code and tests. Until Phase 1 is merged this
is a draft and the phase may change it. After that, a change to the contract
goes through the orchestrator and is written here.

### 4.1 Materials

One table in one place: `map_pipeline/src/materials.py`. Each entry has:

| Field | Meaning |
|---|---|
| `name` | the material name in Blender, in the FBX and in Unity |
| `rgb`, `roughness` | the flat look in Blender (linear RGB) |
| `texture` | library texture set, or none for a plain material |
| `size_m` | real size of one repeat of that set |
| `tint` | multiplies the texture in Unity |
| `kind` | `opaque`, `cutout`, `glass` or `water` |
| `metallic`, `smoothness` | used when there is no mask map |

The seven names from the modellers' file stay as they are, with their
colours. New names follow their style: Dutch, capitals, underscores.
Appendix A holds the first table.

Rules:

- Every face in the model has a material from the table. The exception is
  `M_aerial`, the photo, which is one material per area.
- The pipeline generates no texture images. The atlas PNGs and facade PNGs
  disappear from the output.
- A material is added by adding one row. Code never names a material that is
  not in the table. A test checks both.
- A `cutout` material (mesh fence, railing) shows in Blender as its flat
  colour at half opacity. The pattern exists only in the library.

Until the Phase 2 packages are merged, faces still carry the textured
materials of before: `M_facade_*` (package B), `M_tree` (C), `M_furniture`
(C for the furniture, A for the walls and hedges that share it), `M_fence`,
`M_structure` and `M_rail` (A), and the survey style's `M_water`, `M_road_*`
and `M_vehicle` (P0.4). `tests/test_materials.py` lists them with the package
that removes each, and the check `materials_in_table` names them in every
build. A package takes its names off the list when it removes them.

### 4.2 The library

`map_pipeline/tools/build_library.py` writes `map_pipeline/library/`
(not in git):

```
library/
  materials.json            the table, as data
  textures/<set>_albedo.jpg   as served; PNG with alpha for a drawn cutout
  textures/<set>_normal.png   OpenGL convention, as Unity wants it
  textures/<set>_mask.png     R metallic, G occlusion, B 0, A smoothness
  ATTRIBUTION.txt
```

`materials.json` holds `contract` (1), `resolution` and `materials`: one
entry per row of the table, in its order, with the row's fields (`name`,
`rgb`, `roughness`, `texture`, `size_m`, `tint`, `kind`, `metallic`,
`smoothness`) and the paths of its three files, relative to `library/`.
A plain row has empty paths. `rgb` and `tint` are linear, and a tint above 1
is applied unclamped.

Source: Poly Haven, CC0, through `https://api.polyhaven.com`. For each set
the tool takes the `Diffuse`, `nor_gl` and `arm` maps (`arm` is occlusion,
roughness, metallic in R, G, B) and repacks the mask: R = metallic,
G = occlusion, A = 1 minus roughness. One resolution per run: 1k by default,
2k with `--size 2k`. At 2 m per repeat, 1k is 2 mm per pixel. The albedo is
copied as served; the tint stays in `materials.json`. With `--offline` the
tool sends no request and stops at the first missing file. `--list <word>`
searches the cached catalogue.

The two fences, `hek_gaas` and `hek_spijlen`, are drawn by the tool: an RGBA
albedo in the row's colour with the pattern in alpha, a flat normal, and a
tile of whole repeats, so it has no seam.

Downloads are cached in `work/_textures/`. The fetcher,
`fetch_texture(slug, cache, map_name=..., resolution=...)` and
`catalogue(cache)`, stays in `src/textures.py`. The wall-photo code beside
it goes with `src/facade.py` (package B).

The library is shared by all areas. An area's output holds no textures
except `aerial.png`.

### 4.3 UVs

Every mesh has one UV set. Its meaning follows the material of the face:

| Face | UV |
|---|---|
| Ground with a tiling material | u = local x in metres, v = local y in metres |
| Ground with `M_aerial` | the planar photo UV, as today |
| Wall | u = metres along the wall, running on round the footprint; v = metres above the building's ground |
| Roof | u = metres along the eaves, v = metres up the slope |
| Window, door and trim parts | metres, any consistent way |

A material's tiling in Unity is `1 / size_m`. The second UV channel stays
empty, so Unity can generate lightmap UVs into it. `RoadUV` goes with the
survey style.

Known limit, accepted for v1: paving patterns follow the map grid, not the
street. Section 7, Phase 4 has the follow-up.

### 4.4 Model

- `model.blend`: as today, flat colours, the modellers' tools inside.
- `model.fbx`: the same geometry. Roots as today.
- Buildings: one object per building, `Pand_<BAG id>`, custom properties
  `bag_id`, `build_year`, `function`, `archetype`.
- Stand-ins: trees as today (instances under `Trees`). Street furniture as
  one mesh per kind, named `Furniture_<kind>`, under `Street furniture`.
- `Collision_*` objects as today.

### 4.5 Placements

`output/<area>/placements.json` replaces `trees.json`. It holds trees,
street furniture and landmarks. Coordinates are Unity's: x east, y up, z north, metres from the model origin.
Flat fields only, so Unity's `JsonUtility` reads it without a library.

```json
{
  "version": 1,
  "origin_rd": [136700.0, 455800.0],
  "ground_z_offset_nap": 2.4,
  "items": [
    {"key": "tree.deciduous.l", "id": "t000123", "x": 12.3, "y": 1.2, "z": -40.2,
     "yaw": 0.0, "h": 14.2, "w": 8.0, "species": ""},
    {"key": "furniture.lamppost", "id": "f000017", "x": 3.1, "y": 1.3, "z": 8.8,
     "yaw": 270.0, "h": 8.0, "w": 0.0, "species": ""}
  ]
}
```

- `yaw` in degrees, clockwise seen from above, 0 = north (Unity's +Z).
- `h` height, `w` crown diameter. Zero means unknown.
- `id` is stable between runs of the same area.
- Keys are listed in `docs/ASSETS.md`. The pipeline owns the list
  (`src/placements.py`), and a test checks that the two agree.

### 4.6 Metadata

`metadata.json` keeps what it has, loses `aerial_relighting`, and gains:

- `contract`: 1
- `review_spots`: six eye-level camera spots on roads, `{x, y, z, yaw}` in
  Unity coordinates. The same spots serve the Unity screenshots and the
  development render, so pictures can be laid side by side. `y` is the eye,
  1.7 m above the road. The camera looks along `yaw`, 1.7 degrees up (a rise
  of 0.03 per metre), through a 24 mm lens on a 36 mm sensor: 73.7 degrees
  across. A Unity capture uses the same.
- `materials_used`: the material names in this model, read from the
  evaluated meshes (so the kerbs' `Beton`, which the curb generator assigns,
  is in it).

### 4.7 Unity

- Unity 6000.7 with URP: the owner's versions. Read the scripting
  documentation of that version before writing a call.
- Package `unity/com.terreinlab.importer`, editor scripts plus one small
  runtime assembly.
- Prefabs are found by file name: `Assets/TerreinLab/Prefabs/<key>.prefab`,
  variants as `<key>_01.prefab`, `<key>_02.prefab`. Species first:
  `tree.deciduous.l.tilia.prefab` wins over `tree.deciduous.l.prefab`. A tree
  key with no prefab falls back to the nearest size of the same form that
  has one, then to any tree.
- A kind with a prefab loses its stand-in. A kind without one keeps it.

## 5. Rules for every agent

Simplicity is a requirement here, with the same weight as the feature.

1. **Delete before you add.** Each package removes the code it replaces in the same package. No old path kept "for now".
2. **One way to do each thing.** One ground style, one mesher, one facade system, one material table, one manifest.
3. **Tables over branches.** Materials, facade styles and placement keys are data. Code reads the table.
4. **No new configuration key** unless a user would change it per area. Constants stay in the module that uses them.
5. **No compatibility layer.** A removed key goes into `RETIRED` in `src/config.py` with one line telling the user what replaced it. Old output files are not written beside the new ones.
6. **Functions over classes, and no new file above 800 lines.** A package that owns a larger file leaves it smaller than it found it.
7. **Tests check behaviour that can break.** One test file per module, `tests/test_<module>.py`; where a module's tests pass 800 lines they split by subject into `tests/test_<module>_<subject>.py`. A test that only repeats the code is not written.
8. **Measure, then claim.** A report gives numbers from a run: tests passed, triangles, seconds, lines added and removed. "Should work" is not a result.
9. **Look at the result.** A package that changes geometry or materials ends with pictures from the review spots, before and after. The worker looks at them and says what is still wrong.
10. **Stay in your files.** Each package lists what it owns. `pipeline.py`, `src/config.py` and the scene files no package lists (`blender/scene/main.py`, `common.py`, `materials.py`, `collision.py`, `export.py`) are the orchestrator's, and so is every module no package lists, with its tests. A worker that needs a change there describes it in its report.
11. **Look things up.** For the Blender Python API and the Unity scripting API, read the documentation of the installed version before writing a call. Both changed often and training data is behind.
12. **Do not touch** `blender/assets/curb_generator.blend` and the behaviour of `blender/maptile_tools.py` without asking. They belong to the modellers.

Targets for the whole plan:

- Python outside tests ends smaller than it started, new features included.
- `tests/` is split and stays under one third of the code.
- The README drops from 2,272 lines to under 400. Detail moves to `docs/` only where someone needs it.

## 6. How work is checked

Two tracks. The first runs anywhere. The second needs Unity.

### 6.1 Anywhere: tests, golden areas, review pictures

- **Tests**: until the split in Phase 0, from `map_pipeline/`:
  `.venv/bin/python tests/test_pipeline.py --offline`. After it:
  `TERREINLAB_OFFLINE=1 .venv/bin/python -m unittest discover -s tests -t .`
- **Golden areas**: squares of 400 m, see Appendix C. Small enough to
  rebuild often, and together they hold every building type. Build with
  `.venv/bin/python pipeline.py --config golden/<name>.json --skip-preflight`.
- **Numbers**: `blender_summary.json` and `metadata.json` give objects,
  triangles and materials. Every package compares them with the baseline.
- **Pictures**: `tools/review_render.py` renders a `model.blend` from eye
  height with Cycles on the CPU. It exists and was run on 2026-12-08: about
  a minute a view on the cloud machine at 1600 by 900 and 32 samples. From
  Phase 1 on it dresses the scene with the library first, so the picture
  shows the materials Unity will show. It is a development tool. The
  pipeline does not call it, and the UI and the README for users do not
  mention it.

  ```
  .venv/bin/python tools/review_render.py --library library \
      --blend output/<area>/model.blend --out work/_review/<label>/<area> \
      --board work/_review/<label>/board_<area>.jpg
  ```

  `--library` dresses a flat material only on the objects whose UVs are one
  scale in metres; it prints what it dressed and what it left. The street
  views stand at the model's `review_spots` when it has them; `--at` stands
  at the spots of an earlier set (`views.json`), and `--before` sets that
  set's pictures beside the new ones on the board. Measured on 2026-12-09:
  34 to 51 s a view at 1600 by 900 and 32 samples.

  Pictures go to `work/_review/`, which is not in git. The orchestrator sends
  the boards to the owner at each gate.

A picture from Cycles is not the Unity result. It shows geometry, scale and
material choice. Light, shadow quality and performance are only judged in Unity.

### 6.2 With Unity: import and screenshots

Package D delivers `TerreinLab.Editor.Review.Capture`. One command imports an
area, builds the scene and saves a screenshot from each review spot plus a
text report (triangles, renderers, materials, placement keys without a prefab):

```
<Unity> -batchmode -projectPath <project> \
    -executeMethod TerreinLab.Editor.Review.Capture \
    -terreinlabArea <path to output/<area>> -quit -logFile -
```

No `-nographics`: screenshots need a graphics device.

This is the check that counts. It replaces every plan for image metrics.
A person or an agent lays the screenshots beside the previous set and looks.

### 6.3 What "better" means

Judged from the six review spots of each golden area, at 1.7 m:

- A door on every house that has a street side.
- Window size, sill height and storey height believable for the building's age.
- No window on a wall that touches a neighbour.
- Brick, tiles and paving at true scale: a brick course between 0.06 and 0.08 m, a walkway tile between 0.2 and 0.4 m.
- No photo visible on a road, a walkway or a roof.
- No shed, mast or turbine with house windows.
- No holes, no flipped faces, no flicker where two faces share a plane.

## 7. Phases and work packages

Phases 0 and 1 run one step at a time. Phase 2 runs in parallel.

### Phase 0. Clear the ground

Goal: less code, files small enough that agents do not collide, and a
baseline to compare with. No change to the look except P0.3.

**P0.1 Baseline.**
Create the venv. Run the offline tests and record count, failures and
seconds. Add the configs of Appendix C under `map_pipeline/golden/`, the
fourth square included. Build them. Render the review pictures into
`work/_review/baseline/`. Record per area: objects, triangles, materials,
build time per stage.
Done when: the numbers are in the progress log and the owner has the boards.

**P0.2 Builds without the network.**
Add `--offline` to `pipeline.py`: use what is in `work/<area>/`, fail with a
clear message when a file is missing. Agents rebuild the golden areas many
times and must not load PDOK and 3DBAG each time. First read how the stages
cache today (`src/bgt.py` `use_cache`, the AHN and aerial stages) and build
on that.
Done when: a second build of each golden area runs with the network blocked.

**P0.3 Remove shadow removal.**
Delete `src/relight.py`, `bake_canopy_shade` in `src/trees.py`,
`blend_surface_detail` in `src/surfaces.py`, the "aerial relighting" stage in
`pipeline.py`, the two `burn_triangles` users in `src/roads.py`, the config
keys `aerial.deshadow`, `trees.ground_shade` and `surfaces.detail_strength`
(into `RETIRED`), the two fields in `ui/server.py` and their controls in
`ui/index.html`, `aerial_relighting` in the metadata, the README chapter, and
the test classes `TestDeShadowing`, `TestShadowCasting` and `TestCanopyShade`.
Expect about 2,100 lines gone and the slowest stage with them (48 to 72 s a
build). `aerial.png` is now the photo as PDOK serves it.
Done when: tests pass, the golden areas build, `grep -ri relight` finds
nothing outside `RETIRED`.

**P0.4 One ground style, one mesher, no vehicles.** Decided by the owner.
Retire the survey style, the `ribcage` and `triangles` meshers and the
preview render (`blender/preview.py`, `--preview`). Do it by measurement:
run the golden builds and the tests under `coverage`, list the functions
never reached, delete those, and move the helpers that
`src/layered_mesh.py` imports from `src/terrain_mesh.py` to where they are
used. Keys go into `RETIRED`. Candidates: `src/roads.py` (1,489 lines),
`src/ribcage_mesh.py` (484), `blender/preview.py` (189), most of
`src/terrain_mesh.py` (1,924), `blender/scene/survey.py` (405, the survey
branches of the old `blender/process.py`), and their tests; `burn_triangles`,
`road_top` and `road_underside` in `src/roads.py` serve only the survey style
too. The coverage run decides what goes whole and what in part.

Cars and boats go in the same step: `src/vehicles.py` (555 lines), its stage
in `pipeline.py`, `blender/scene/vehicles.py` and the `Vehicles` layer in
`blender/scene/main.py`, `src/checks/vehicles.py`, the vehicle
atlas in `src/facade.py`, the `vehicles` section of the config (into
`RETIRED`), its controls in `ui/server.py` and `ui/index.html`,
`vehicles.json`, the test class `TestVehiclePlacement` and the README
chapter "Cars and boats". Mooring posts stay: they come from
`src/harbour.py`, not from the vehicles.
Done when: tests pass, the golden areas build to the same numbers as P0.3
apart from what was removed, and `grep -ri vehicle` finds nothing outside
`RETIRED`.

**P0.5 Split the two large files.**
`tests/test_pipeline.py` becomes `tests/test_<module>.py`, one per source
module, with shared helpers in `tests/helpers.py`. The switch for the
network tests becomes the environment variable `TERREINLAB_OFFLINE=1`, so
plain `unittest` discovery works. `blender/process.py` becomes a package
`blender/scene/`:
`materials.py`, `ground.py`, `buildings.py`, `placed.py` (trees, furniture),
`structures.py` (rails, bridges, harbour, barriers), `collision.py`,
`export.py`, `common.py` (what every builder uses), `main.py`, and until P0.4
`survey.py` and `vehicles.py`. `src/validate.py` (1,472 lines) is split the same
way into `src/checks/`, one file per subject, so each Phase 2 package owns
its checks. Pure moves, no behaviour change, one commit each.
Done when: the same number of tests pass, and a golden build gives the same
`blender_summary.json` as before the split.

**P0.6 CI.**
A GitHub Actions workflow that runs the offline tests on Python 3.13 with
NumPy 1 and NumPy 2. If the push of a workflow file is refused for lack of
permission, leave it out and say so.

**Gate 0.** Report to the owner: lines before and after, test count, build
times, baseline boards.

### Phase 1. The contract

One agent, or the orchestrator. Everything in Phase 2 builds on this.

**P1.1 Material table.** `src/materials.py` with the table of Appendix A.
`src/layered.py` and the Blender scene code read it. Test: every material
name used anywhere in the code is in the table.

**P1.2 Library tool.** `tools/build_library.py` as in 4.2, with
`--list <word>` to search the Poly Haven catalogue (id, size in metres,
categories) so a worker can pick a set by looking. Fill the gaps in
Appendix A marked "pick". Build the library once into `map_pipeline/library/`.

**P1.3 Review tool learns the library.** `tools/review_render.py --library
library/` replaces each flat material in memory with a Principled material
from the table (base colour, normal, roughness from the set, mapping scale
`1 / size_m`), then renders. It does not save the `.blend`. It reads
`review_spots` from `metadata.json` when present. Add `--board` to tile the
views into one captioned JPEG.

**P1.4 Manifest skeleton.** `src/placements.py` with the schema of 4.5 and
the key list, writing trees from the data that `trees.json` holds today.
Package C completes it.

**P1.5 Hooks.** In `pipeline.py`, `src/config.py` and
`blender/scene/main.py`, put in the calls the Phase 2 packages will fill, so
the workers do not need to edit those files: a facade stage that hands
buildings to `src/facades/`, a ground stage that takes materials from the
table, a placements stage.

**Gate 1.** The contract section of this file matches the code. The owner
gets a board of one golden area dressed with the library: same geometry as
the baseline, new materials on the ground only where the UVs already allow.

### Phase 2. Four packages in parallel

Each brief below stands alone with sections 4, 5 and 6. A package owns the
files it lists, the tests of those files and its part of `src/checks/`.

---

#### Package A. Ground

**Goal.** Everything that is not a building or a placed object has a
material with a real scale: ground, barriers, water edges, bridges, rails.

**Owns.** `src/layered.py`, `src/layered_mesh.py`, `src/surfaces.py`,
`src/barriers.py`, `src/harbour.py`, `src/structures.py`, `src/rails.py`,
`src/railings.py`, `blender/scene/ground.py`, `blender/scene/structures.py`,
their tests.

**Steps.**
1. List the distinct BGT values the golden areas hold (`fysiek_voorkomen`
   and `plus_fysiek_voorkomen`, per feature type). Map every one to a
   material of the table. Open paving in concrete stones gets
   `Klinkers_Grijs`, baked clinkers `Bakstenen`, tiles `Beton_Geel`, half
   paved `Grind`, unpaved `Aarde`, planting `Beplanting`, forest `Bosgrond`,
   sand `Zand`. Nothing falls through to a default without a log line.
2. UVs in metres on every layer object (4.3). The terrain object keeps the
   photo UV.
3. Named surfaces that the terrain object holds today under the photo
   (yards, planting, fields, forest floor) get a table material. Do it with
   extra material slots on the objects that exist, cut along the BGT
   outlines the way roads are cut by material today. The modellers' file
   keeps its ground objects. The photo stays only where BGT says nothing.
4. Barriers: one table material per kind, UVs in metres along and up. Garden
   walls `Tuinmuur`, wooden fences `Schutting`, hedges `Haag`, mesh fences
   `Hek_Gaas`, railings `Hek_Spijlen`, noise barriers `Geluidsscherm`. The
   `M_fence` atlas goes. The two cutout patterns are drawn by
   `tools/build_library.py`, not by the pipeline.
5. Water: material `Water` from the table. Quay walls and sheet piling get
   table materials with metre UVs.
6. Kerbs keep coming from the modellers' curb generator. Check that their
   faces carry `Beton` and some UV.
7. Bridges, tunnels and rails: table materials with metre UVs (`Beton`,
   `Staal`, `Grind` for ballast). The `M_structure` and `M_rail` atlases go.

**Done when.**
- A test proves: every ground and barrier face has a table material, and UV
  spans match metres within 1 percent on a known square.
- In the review pictures of all golden areas no road, walkway, grass or yard
  shows the photo, and walkway tiles measure between 0.2 and 0.4 m.
- Triangles of the ground are reported against the baseline. A rise above
  30 percent comes with the reason.

**Not in this package.** Road markings, signs, paving that follows the street.

---

#### Package B. Buildings

The largest package and the one the look depends on most. It has three
milestones. Send pictures after each.

**Goal.** Facades with real openings and parts, laid out from the building's
age and use. Roofs with roof materials. No painted tiles.

**Owns.** `src/buildings.py`, `src/usage.py`, a new package `src/facades/`,
`blender/scene/buildings.py`, their tests. Deletes `src/facade.py`,
`src/facade_uv.py`, the facade PNGs in the output, and the wall-photo code
in `src/textures.py` (`wall_base`, `load_wall_bases`, `texture_size_m` and
their helpers, with `TestPhotoTextures`), and gives the orchestrator the
list of `facade` config keys that only painted tiles needed.

**B1. Walls as facets, roofs as roofs.**
1. In `_extract_feature`, keep each wall surface as a polygon. Group the
   polygons of one building that lie in one vertical plane into a facet: an
   outline in (u along the wall, v up), with holes if there are any. Use
   shapely for the union.
2. Class each facet:
   - `blind`: a neighbour's footprint lies within 0.5 m in front of it.
     Test points every metre along its base, 0.5 m out, against the other
     footprints with an STRtree.
   - `street`: free in front, and public ground (BGT road or walkway) within
     25 m along its normal.
   - `yard`: free in front, no public ground.
   - `narrow`: under 2.5 m wide, whatever else.
3. Rows: buildings that touch and share a build year form a row and share
   one seed, so a terrace looks like one design. Union-find on touching
   footprints.
4. Fix the classes: add `ARCH_STRUCTURE` for slender things (height over 6
   times the square root of the footprint area) and send masts, chimneys and
   turbines there. No openings, material `Beton` or `Staal`. Sheds stay
   industrial and get industrial fronts in B2.
5. Roofs: each roof face gets a material by slope and colour. Under 10
   degrees is flat: `Dak_Bitumen`, `Dak_Grind` or `Dak_Sedum`. Steeper:
   `Dak_Pannen_Oranje`, `Dak_Pannen_Antraciet`, `Dak_Leien` or `Dak_Riet`.
   Industrial: `Dak_Staal` or `Dak_Bitumen`. Colour comes from the aerial
   photo inside the roof outline: take the median of the brighter half of
   the pixels, since the photo has shadows, and pick the nearest palette
   entry in Lab. UVs along the eaves and up the slope, in metres.
6. Walls get a wall material from the style table (Appendix B) by era and
   seed, with metre UVs that run on round the corner. Still no openings.

Milestone picture: brick at true scale, tiled roofs, no photo on any roof,
the turbine a plain mast.

**B2. Openings.**
1. For each `street` and `yard` facet find the largest rectangle that stands
   on the facet's base inside its outline. What is left over (gables, steps)
   stays plain wall.
2. Storeys: from `b3_bouwlagen` when known, else rectangle height divided by
   the era's storey height. Ground storey taller for shops.
3. Bays: rectangle width divided by the era's bay width, at least 0.45 m of
   wall at both ends.
4. Build the rectangle as a grid of quads. A cell is wall or opening. An
   opening is set back by the era's reveal depth, with four reveal faces.
   Add the border vertices of the grid to the leftover polygon before
   triangulating it, so no T-junction is left.
5. Doors: one on the street facet of each house, more on a long facet by the
   BAG address count, never above the ground storey. `src/usage.py` reads
   the BAG use of each building; add the address count there if it is missing. A building with no
   street facet gets its door on the longest yard facet.
6. `narrow` facets get no openings. `blind` facets get none. Gable ends get
   one window per storey at most.

Milestone picture: openings with depth, a door per house, nothing on blind walls.

**B3. Parts.**
All parts are generated meshes merged into the building, each on a table material.
1. Windows: frame, glass, sill, and the division the era asks for (a
   mullion and a transom for old houses, a top light row for the thirties,
   one pane for new work).
2. Doors: frame, leaf set back, a top light where the era has one, a step.
3. Shops (`ARCH_RETAIL` ground storey): glazing between piers, a low plinth,
   a fascia band above. No text.
4. Industry: cladding, roller doors on the street facet, a personnel door, a
   concrete plinth of 1 m.
5. Offices: window bands with mullions on a 1.8 m module.
6. Edges: a gutter box along the eaves of pitched roofs with the era's
   overhang, a trim along flat roofs, a plinth band at the foot of brick
   walls, a cornice on old street fronts.
7. Balconies on apartment facets where the era has them: a slab and a
   balustrade panel.
8. Landmarks: a config list of BAG ids. Those buildings stay plain, get the
   material `Landmark` and a placement `landmark.<BAG id>`, so a hand-made
   model can replace them in Unity.

**Done when.**
- Tests on made-up facets prove: a 6 by 9 m wall gives the expected storeys
  and bays, a blind wall gives none, a gable gives a rectangle plus a plain
  triangle, every facet is closed (each inner edge shared by two faces),
  normals point outward, no opening sits within the end margin.
- On the golden areas: at least 95 percent of the houses with a street
  facet have a door, no opening on a blind facet, every building face has a
  table material.
- Triangles: the buildings of `golden/centrum` stay under 1.5 million (619
  buildings; today the whole 800 m area has 156,286 wall triangles for
  2,044). Report the number per area and the ten heaviest buildings.
- Review pictures of all golden areas pass the list in 6.3.
- `src/facade.py` and `src/facade_uv.py` are gone and the package is smaller
  than what it replaced plus 600 lines.
- The collision mesh of a building stays its plain shell. Openings and
  parts do not enter it.

**Not in this package.** Chimneys, bay windows, arched windows, interiors
behind glass, signs on shops.

---

#### Package C. Placements

**Goal.** One manifest for everything that repeats, with keys that say what
to put there, and stand-ins a kind at a time.

**Owns.** `src/placements.py`, `src/trees.py`, `src/furniture.py`,
`blender/scene/placed.py`, `src/export.py`, their tests.

**Steps.**
1. Trees: key `tree.<form>.<size>`. Size from height: `s` under 8 m, `m` to
   14, `l` to 22, `xl` above. Form `conifer` inside BGT coniferous forest,
   half of them inside mixed forest by seed, else `deciduous`. Carry height,
   crown diameter and trunk height.
2. Furniture: one key per kind of `src/furniture.py` `KIND_NAMES`, spaces as
   underscores. High-voltage pylons leave the catenary kind and get
   `furniture.pylon`. Yaw from the
   nearest road: a lamppost's arm points at the road, a bench faces it, a
   shelter stands along it. Height where BGT or the kind gives one.
3. Furniture stand-ins: one mesh per kind, `Furniture_<kind>`, with table
   materials. The `M_furniture` atlas goes.
4. Tree stand-ins: keep the twelve shapes, on table materials (`Boomstam`,
   `Blad`). The `M_tree` atlas goes. This changes how trees look in the
   modellers' file: send a before and after picture with the report.
5. Review spots: six points on public roads with buildings on both sides
   where the area has such, spread over the area, heading along the road.
   Pure geometry from the road axes and the footprints. Write them to
   `metadata.json`.
6. Remove `trees.json`. Check first that `blender/maptile_tools.py` does
   not read it. If it does, tell the orchestrator.
7. Keep `docs/ASSETS.md` in step with the key list. A test compares them.

**Done when.**
- The manifest of each golden area validates against the schema, ids are
  the same on a second run, and counts match the stand-ins in the model.
- No atlas PNG is left in the output.
- The review tool stands at the review spots.

**Not in this package.** Species from municipal registers, traffic signs,
bicycles. Cars and boats are out of the product.

---

#### Package D. Unity importer

Runs on a machine with the Unity Editor. Starts when Gate 1 has passed.

**Goal.** A person points Unity at an output folder and gets a lit scene
with PBR materials, prefabs where they exist and a report of what is missing.

**Owns.** `unity/com.terreinlab.importer/` and nothing else.

**Parts.**
1. `package.json`, an editor assembly, a small runtime assembly.
2. **Material library.** Menu "TerreinLab > Build Material Library": reads
   `library/materials.json`, copies the textures into
   `Assets/TerreinLab/Library/`, sets their import options (normal map type,
   linear for masks), and creates one URP Lit material per row: base map and
   tint, normal map, the mask as metallic and occlusion map, tiling
   `1 / size_m`, alpha clipping for `cutout`, a dark smooth opaque material
   for `glass`. After setting properties, let Unity validate the keywords
   the way the Lit inspector does, and compare one generated material with
   one saved from the inspector.
3. **Model import.** An `AssetPostprocessor` for `model.fbx` under
   `Assets/TerreinLab/Areas/`: scale 1 with unit conversion, bake axis
   conversion, 32-bit indices where needed, materials remapped by name to
   the library, Mesh LOD generation on, static flags, mesh colliders on
   `Collision_*` with their renderers off, and the custom properties
   (`bag_id`, `build_year`, `function`) stored on a small `BuildingInfo`
   component. These are the six manual steps of the README today.
4. **Area material.** `M_aerial` per area: base map `aerial.png`, plus a
   detail map from the library at a 2 m repeat, so the photo has grain up close.
5. **Spawner.** Reads `placements.json`, finds prefabs by the file name rule
   of 4.7, picks a variant by the id, scales a tree to its measured height (and
   reports a scale outside 0.6 to 1.6), places them under `Placements/<kind>`,
   hides the stand-ins of every kind that has a prefab. Writes
   `ImportReport.md`: per key the count and whether a prefab was found.
6. **Settings report.** One menu item lists the URP settings that hold the
   look back (shadow distance under 300 m, fewer than four cascades, hard
   shadows, no ambient occlusion, no GPU Resident Drawer). It changes
   nothing. There is no sky and no lighting rig in the package: the owner's
   scene has its own. The review capture adds a sun for its screenshots
   only when the scene has no directional light.
7. **Review.** `TerreinLab.Editor.Review.Capture` as in 6.2.
8. Edit-mode tests for the manifest reader, the key fallback and the material builder.

**Done when.**
- A clean Unity 6000.7 URP project with the package imports the golden
  areas by menu and by batch command with no console errors.
- Every material in the model resolves to a library material. The report
  lists none missing.
- Screenshots from all review spots exist and the worker has looked at them
  against 6.3.
- The package is under 1,500 lines of C#.

**Not in this package.** HDRP, runtime streaming, a custom shader. Water
with movement and interiors behind glass are Phase 4.

---

### Phase 3. Together

1. Merge A, B, C. Build the golden areas and two full areas: Utrecht centre
   (`136300 455400 137100 456200`, 2,044 buildings) and Hazeldonk
   (`109450 388600 110450 389600`, with the motorway and the turbine). Fix
   what the pictures show. Budget for the Utrecht area: 4 million triangles
   in all.
2. On the Unity machine: import all of them with package D, take the
   screenshots, read the import reports.
3. Performance in Unity on the full area: triangles, renderers, and frames
   per second on the owner's machine from two review spots. If it is too
   heavy, the first levers are Mesh LOD settings, shadow distance, and
   merging small parts per building.
4. Check that the browser view still shows the model
   (`blender/web_export.py`, `ui/viewer.js`): it now gets flat table
   materials and no atlases.
5. Rewrite the README: what it is, how to run it, how to bring it into
   Unity with the package, where the plan and the asset list are. Under 400 lines.
6. A critic agent that has seen none of the work gets the before and after
   boards and the list in 6.3, and writes down every defect it sees. Fix or
   log each one.

**Gate 3.** The owner gets Unity screenshots of the three areas, the numbers,
and the list of assets still missing per area.

### Phase 4. After that, in this order

1. **Assets in.** The owner's trees, and furniture from `docs/ASSETS.md`, as
   they arrive. No code: files with the right names.
2. **Road markings.** Centre lines, edge lines, cycle lane lines, zebra
   crossings and shark teeth as thin meshes on `Markering_Wit`, from NWB and
   WKD (`https://downloads.rijkswaterstaatdata.nl/wkd/`, CC0).
3. **Traffic signs.** NDW, CC0:
   `https://data.ndw.nu/api/rest/static-road-data/traffic-signs/v5/current-state`
   gives position, bearing and RVV code. Placements `sign.<rvv code>`.
4. **Paving follows the street.** Rotate the ground UVs per road section to
   the road axis.
5. **Tree species.** Municipal registers where they exist (Amsterdam, Rotterdam, Utrecht).
6. **Bicycles.** BGT bicycle racks as placements, with parked bikes.
7. **Water that moves, rooms behind glass.** One custom shader each. Only if
   the stock look falls short.
8. **Better sources.** Summer 25 cm photo for roof colours, AHN6 and the 8 cm
   3D Basisvoorziening for heights.

## 8. Orchestration

**Roles.** One orchestrator, which owns this file, the shared files
(`pipeline.py`, `src/config.py`, and in `blender/scene/` `main.py`,
`common.py`, `materials.py`, `collision.py` and `export.py`) and every merge.
Workers own their package's files.

**Sub-agents.** Start each Phase 2 worker with its own git worktree
(`isolation: "worktree"`), so four run at once without touching each other's
files. Workers commit in their worktree and do not push. The orchestrator
merges into the session's branch and pushes.

**A worker's brief** is: the package section above, sections 4, 5 and 6,
the paths it owns, and the report it must send back. Nothing else is needed.
Do not paste a hypothesis about what is wrong: give the goal and the checks.

**A worker's report** has: what changed, lines added and removed per file,
test count and result, the numbers its "Done when" asks for, the paths of
its review pictures, what it looked at and still finds wrong, and any change
it needs in a file it does not own.

**The orchestrator reads the pictures itself** before merging. A package is
not merged on its report alone.

**Fresh eyes.** After B2, B3 and at Gate 3, a separate agent gets only the
pictures and the list in 6.3. It has not seen the code or the reports.

**Order and overlap.**

```
Phase 0  P0.1 > P0.2 > P0.3 > P0.4 > P0.5 > P0.6        one at a time
Phase 1  P1.1 > P1.2 > P1.3 > P1.4 > P1.5               one at a time
Phase 2  A | B | C   in the cloud or anywhere, in parallel
         D           on the Unity machine, in parallel with A, B, C
Phase 3  merge, full area, Unity check
```

B is the long pole. If workers are free, give B1's roof step and B3's parts
to a second worker once B1's facets are merged, with `src/facades/roofs.py`
and `src/facades/parts.py` as its files.

**Package D and the Unity machine.** The cloud has no Unity. Two ways:
a session on the owner's computer in the local clone, or a cloud session
with the owner's project folder attached through Remote Control. Either way
the worker compiles and runs in the real Editor. C# written without a
compile is not delivered.

**Gates.** At each gate, report and go on. Stop and wait only for what
costs money and for anything on the owner's computer.

**The log.** After each step, add a line to section 11: date, step, commit,
the numbers. That is how the next session knows where things stand.

## 9. Decisions and defaults

Settled by the owner on 2026-12-08:

| # | Decision | Outcome |
|---|---|---|
| 1 | Unity version and render pipeline | Unity 6000.7, URP |
| 2 | How the model gets into Unity | an importer package, built and tested in a real Editor |
| 3 | The survey style, the two extra meshers, the preview render | retired |
| 4 | Trees | the owner supplies them, from 2026-12-09 |
| 5 | Cars and boats | out of the product |
| 6 | Skies | none; the Unity scene has its own |

Defaults that need no yes:

| # | Decision | Default |
|---|---|---|
| 7 | Names of the new materials | Appendix A; the modellers may rename before Gate 1 |
| 8 | Texture size | 1k, 2k on request |
| 9 | `trees.json` | replaced by `placements.json` |
| 10 | Street furniture | stand-ins until prefabs exist; free models to start, see `docs/ASSETS.md` |

Still open: in which form the trees arrive (Unity prefabs or model files).
The spawner needs prefabs named by key. When the trees are in, check them
against `docs/ASSETS.md` sections 2 and 4 and say what is missing.

## 10. Kick-off prompt

```
You are the orchestrator for the plan in docs/PLAN.md of this repository.
If the file is not in your checkout, fetch branch ccr-071d37a0-g6swxq and
merge it into your working branch first.

Read docs/PLAN.md and docs/ASSETS.md in full. Then run Phase 0 and Phase 1
in order, one step at a time, using sub-agents for the steps and checking
their work yourself: run the tests, build the golden areas, look at the
review pictures. After each step add a line to the progress log in the plan
and commit. After Gate 1, start packages A, B and C as parallel sub-agents
in separate worktrees, each with its section of the plan as its brief.

Follow section 5 without exception. Section 9 holds the owner's decisions:
they are settled, do not ask again. Package D needs a machine with Unity
6000.7. Do not write it blind: when Gate 1 has passed, tell the owner it is
ready to start there.

Report at each gate with numbers and pictures. Keep going between gates.
```

## 11. Progress log

| Date | Step | Commit | Result |
|---|---|---|---|
| 2026-12-08 | Plan written; `tools/review_render.py` added | 204794c | Baseline facts in section 3 |
| 2026-12-08 | Owner's decisions 8 to 13 written in | see git log | Cars, boats and skies out; Unity 6000.7 with URP; survey style retired; owner supplies trees |
| 2026-12-08 | P0.1 baseline | f1de3c1 (code of 45467c9) | Python 3.13.18, bpy 5.2.5, NumPy 2.5.5. Tests: 593 run, OK, 4 skipped, 22.8 s. Lines: Python outside tests 30,983, tests 12,247, README 2,272. Golden builds (mesh objects / triangles / materials used / buildings / seconds): centrum 1,082 / 183,652 / 30 / 635 / 89; woonwijk 1,978 / 146,626 / 24 / 673 / 107; bedrijven 741 / 68,879 / 15 / 27 / 46; nieuwbouw 1,220 / 108,901 / 24 / 586 / 76. Slowest stages: 3DBAG 4 to 40 s, BGT surfaces 9 to 20 s, aerial relighting 5 to 11 s, facade textures 1 to 9 s, Blender 2 to 6 s. Review: 8 views per area, 202 to 344 s per area at 1600 by 900 and 32 samples, in `work/_review/baseline/`; the baseline outputs are kept in `work/_baseline/`. Found on the way: the 3DBAG tile fallback cannot read the tiles `data.3dbag.nl` serves today (fixed in P0.2) |
| 2026-12-08 | P0.2 builds without the network | cf1abd3 | `--offline` builds from `work/` and sends no request; a missing file stops the run at once with its name (0.2 s for `ahn_dtm.tif`). Tests: 599, OK, 4 skipped, 17.5 s. Golden builds with the new code, online then offline under `unshare -n`: centrum 72 then 36 s, woonwijk 71 then 27 s, bedrijven 27 then 18 s, nieuwbouw 56 then 24 s. Offline models equal the baseline in mesh objects, triangles, materials, buildings and layers. BAG functions, 3DBAG answers and the tile index are now kept in `work/<area>/_bgt` like the BGT answers, so an online rerun reuses them too; delete `_bgt` to refresh. Tile reader fixed. Known, not changed: the first build of an area reads the AHN surface model over a 2 m smaller extent than later builds, so the lowest point can differ by a few mm between a first and a second build |
| 2026-12-08 | P0.3 shadow removal out | 2ce82ac | 2,540 lines removed, 207 added (`src/relight.py`, `bake_canopy_shade`, `blend_surface_detail`, the stage, three keys into `RETIRED`, two UI fields, metadata, README chapters, 55 tests). Tests: 544, OK, 4 skipped, 7.7 s. Offline golden builds: centrum 24 s, woonwijk 20 s, bedrijven 10 s, nieuwbouw 18 s; models equal the baseline in mesh objects, triangles, materials, buildings and layers. `aerial.png` is now the photo as served; roofs and the photo-covered ground show its shadows again. `ui/index.html` had no such controls. Not removed: `burn_triangles` moved from `relight.py` to `src/roads.py`, because `road_top` and `road_underside` there still serve the survey style; they belong to P0.4's list |
| 2026-12-09 | P0.5 checks split | 7bc7647 | `src/validate.py` (1,472 lines) is `src/checks/`: `common.py` (report type and writer), ground checks for package A (`terrain`, `layered`, `surfaces`, `barriers`, `harbour`, `structures`, `rails`), `buildings.py` for B, `trees`, `furniture` and `export` for C, `vehicles.py` alone; largest file 289 lines. Tests: 544, OK, 4 skipped. Offline golden builds: `validation.json` byte for byte the same, models the same. P0.4 can delete `src/checks/vehicles.py` whole; `check_roads` (survey only) never runs in a golden build |
| 2026-12-09 | P0.5 scene split | 67ad203 | `blender/process.py` (3,468 lines) is `blender/scene/`, eleven modules: `main.py` (357, the entry and the order of the build), `common.py` (150, what every builder uses), `materials.py` (126), `ground.py` (689), `buildings.py` (252), `placed.py` (574, trees and furniture), `structures.py` (377, harbour, rails, bridges and the walls, fences and hedges, which package A owns), `collision.py` (233), `export.py` (234), and for P0.4 to delete whole `survey.py` (405) and `vehicles.py` (177). Tests: 544, OK, 4 skipped, 6.6 s. Offline golden builds under `unshare -n`: centrum 22.4 s, woonwijk 19.7 s, bedrijven 8.4 s, nieuwbouw 16.9 s; `blender_summary.json` (all but the export time) and `validation.json` the same as before, models the same. The worker also ran each area through a `--blender` executable and `blender` on PATH (a stand-in over the pip module), and cars, boats and collision on two areas: the same. The survey style cannot be built offline from the golden caches (no NWB road file), so `survey.py` is checked by the tests only |
| 2026-12-09 | P0.5 tests split | c9f131f | `tests/test_pipeline.py` (11,097 lines) is 40 test files and `tests/helpers.py`, one file per module (`test_<module>.py`, `test_checks_<module>.py`, `test_scene_<module>.py`, `test_live_services.py`); `src/barriers.py` has three because its tests pass 800 lines, and `test_barriers_collision.py` (833) is one class of 820 lines. `tests/test_pipeline.py` now holds only the tests of `pipeline.py`. `TERREINLAB_OFFLINE=1 python -m unittest discover -s tests -t .`: 544, OK, 4 skipped, 8.1 s; the sorted test ids are the same 544 as before; every file passes on its own; without the variable the 4 live tests run and pass here. Python 3.12 with NumPy 1.26.4: 544, OK, 5 skipped (no bpy). Lines after Phase 0 without P0.4: Python outside tests 30,343 (30,983 at P0.1), tests 11,476 (12,247), README 2,161 (2,272). Under `unshare -n` the loopback is down, so the one UI test that talks to 127.0.0.1 fails there; the builds do not need it |
| 2026-12-09 | P0.6 CI | 3781d30 | `.github/workflows/tests.yml`, on every push and pull request: `TERREINLAB_OFFLINE=1 python -m unittest discover -s tests -t .` from `map_pipeline/` in two jobs. Python 3.13 with NumPy 2 (installs bpy 5.2.5 and the X and GL libraries it links to): 544, OK, 4 skipped, 69 s for the job. NumPy 1 has no wheels for Python 3.13, so its job runs Python 3.12 with NumPy 1.26.4, where bpy does not exist and the Blender tests skip themselves: 544, OK, 5 skipped, 35 s. First run green (run 48201301333). The push of the workflow file was accepted. Actions pinned to `actions/checkout@v7` and `actions/setup-python@v7` (Node 24) |
| 2026-12-09 | P1.1 material table | 615211d | `src/materials.py`: 58 rows, Appendix A plus `Ponton`; 32 rows have a set. The new rows take flat colour and roughness from the means of their set's 1k albedo and `arm`; the modellers' seven keep theirs. The Blender stage makes every flat material through one function, `flat_material(name)`, and stops on a name outside the table; `make_plain_material`, the colours in `src/layered.py`, `HARBOUR_OBJECTS` and `RAILING_MATERIAL` are gone, and the survey kerb's own grey is `Beton`. Material names in the config are checked against the table. `metadata.json` has `contract: 1` and `materials_used` (centrum 30, woonwijk 25, bedrijven 16, nieuwbouw 24); the new check `materials_in_table` warns about the legacy names (18, 16, 7, 14). Tests: 562, OK, 4 skipped, 9.6 s. Offline golden builds under `unshare -n`: same objects, triangles and buildings, and every material's colour, roughness, metallic and alpha the same as before, dumped from both `.blend` files. Python outside tests +268 −79; `src/config.py` and `pipeline.py` grew by 5 and 1 lines. Found: some sets average far from their names (`leafy_grass` brown, `herringbone_brick_02` beige for a grey paver, `box_profile_metal_sheet` red); P1.2 looks at each |
| 2026-12-09 | P1.2 library tool | 3a44859 | `tools/build_library.py` writes `map_pipeline/library/` (not in git) from the table: `materials.json` (contract 1, resolution, 58 rows with the paths of their files), per set an albedo, an OpenGL normal and a mask repacked from `arm`, and `ATTRIBUTION.txt`. At 1k: 35 sets (2 drawn), 107 files, 140.7 MB. First run 47.8 s, 63 files fetched (41 MB); rerun offline under `unshare -n` 24 s, the same 107 files byte for byte. The fetcher in `src/textures.py` takes any map at one resolution, with no other standing in, and checks the md5 Poly Haven lists. Picks: `Beplanting` and `Haag` `forest_leaves_03` tinted green, `Dak_Sedum` `aerial_grass_rock` tinted green, `Schutting` `wooden_planks`, `Geluidsscherm` `concrete_slab_wall_02`, `Hout` `old_wood_floor`; `Staal`, `Meerpaal`, `Ponton` plain. Replaced after flat test renders: `Gevel_Damwand` `corrugated_iron_03` and `Roldeur` `painted_metal_shutter` (the red `box_profile_metal_sheet` out), `Klinkers_Grijs` `herringbone_pavement_03` tinted grey (the beige `herringbone_brick_02` out), `Beton_Geel` `concrete_pavement_02` (30 cm tiles), `Dak_Leien` `grey_roof_tiles_02` (`roof_slates_03` has a flashing band every 3 m). The worker had given `Hout` the means of its set, which changed centrum's jetties; the orchestrator put the harbour's colour back. Tests: 583, OK, 4 skipped, 8.1 s. Offline golden builds equal P1.1 in validation, summary and the look of every material, with the same mesh objects and triangles: centrum 23 s, woonwijk 20 s, bedrijven 9 s, nieuwbouw 17 s |
| 2026-12-09 | P1.3 review tool learns the library | e80ace5 | `tools/review_render.py --library` dresses the scene in memory: albedo times tint, OpenGL normal, metallic and roughness from the mask, alpha for cutouts, a repeat every `size_m` metres, and only on objects whose UVs are one scale on 90 percent of their area or more; plain rows get colour, metallic and smoothness. The street views stand at `review_spots` when the model has them (tested with six made-up spots, cameras within 0.4 mm); `--board` and `--before` tile the pictures. Tests: 601, OK, 4 skipped, 8.5 s. Golden builds unchanged. Rendered from the baseline's spots: centrum 371 s, woonwijk 303 s. Dressed: `Asfalt`, `Bakstenen`, `Fietspad`, `Verharding` on the roads (400 m per UV unit), `Beton_Geel` and `Gras` on the walkways (1,000 m), `Gras` on the grass; left: `Beton` on the kerbs (0.72 m, not one scale), the quay walls and `Hout` on the jetties. Walkway tiles measure 0.30 m. Seen on the boards: walkways turn from flat yellow to grey tiles and clinker roads from mauve to salmon-red, since the modellers' colours of `Beton_Geel` and `Bakstenen` do not match their sets; asphalt shows almost no grain at eye level; kerbs stay the brightest surface; roofs, facades and yards are unchanged, as they wait for packages A and B. The baseline pictures predate P0.3, so roofs differ for that reason |

---

## Appendix A. Material table v1

Flat colours of the first seven rows are the modellers' (in `src/layered.py`
until P1.1). The other rows with a set take the mean of its 1k albedo and of
its `arm` roughness, except `Hout`, which keeps the harbour's colour;
`src/materials.py` holds the numbers. A tint may exceed
1: `Fietspad` multiplies grey asphalt by (3.36, 0.73, 0.56) to give the
modellers' red, and the importer sets such a colour by script, unclamped.
Poly Haven ids and sizes were read from the catalogue on 2026-12-08 and the
previews were looked at. The gaps of the first version were picked in P1.2
with `build_library.py --list`, which also replaced five sets (see the
progress log). "plain" means no texture: colour, metallic and smoothness
only.

### Ground

| Name | Used for | Library set | Size (m) |
|---|---|---|---|
| `Asfalt` | roads, motorway | `clean_asphalt` | 2.1 |
| `Bakstenen` | clinker roads | `herringbone_brick_03` | 1.98 |
| `Fietspad` | cycle paths | `clean_asphalt`, tinted red | 2.1 |
| `Verharding` | other closed paving | `asphalt_04` | 4.04 |
| `Beton_Geel` | walkways, 30 cm tiles | `concrete_pavement_02` | 1.8 |
| `Beton` | kerbs, concrete parts | `brushed_concrete` | 2.5 |
| `Gras` | grass | `leafy_grass`, tinted green | 2.0 |
| `Klinkers_Grijs` | concrete paving stones | `herringbone_pavement_03`, tinted grey | 2.4 |
| `Grind` | half paved, gravel | `gravel_ground_01` | 3.0 |
| `Aarde` | unpaved, fields | `farm_soil` | 2.0 |
| `Bosgrond` | forest floor | `forrest_ground_01` | 2.0 |
| `Zand` | sand | `coast_sand_01` | 15.0 |
| `Beplanting` | planting beds | `forest_leaves_03`, tinted green | 2.3 |
| `Water` | water | plain, kind `water` | |
| `Markering_Wit` | road markings (Phase 4) | plain | |

### Walls

| Name | Used for | Library set | Size (m) |
|---|---|---|---|
| `Gevel_Baksteen_Rood` | red brick | `brick_wall_09` | 2.01 |
| `Gevel_Baksteen_Bruin` | red-brown mix | `brick_wall_001` | 3.0 |
| `Gevel_Baksteen_Paars` | dark purple-brown | `brick_wall_10` | 1.9 |
| `Gevel_Baksteen_Geel` | ochre yellow | `brick_wall_12` | 1.9 |
| `Gevel_Baksteen_Grijs` | beige-grey, new work | `brick_wall_003` | 4.0 |
| `Gevel_Baksteen_Oud` | old orange mix | `brick_wall_07` | 1.7 |
| `Gevel_Stuc` | plaster | `white_plaster_02` | 1.0 |
| `Gevel_Beton` | concrete panels | `concrete_slab_wall` | 2.3 |
| `Gevel_Damwand` | profiled steel cladding | `corrugated_iron_03` | 2.0 |
| `Gevel_Natuursteen` | stone | `sandstone_blocks_04` | 3.0 |
| `Plint` | plinth band | `brick_wall_10`, darker | 1.9 |
| `Landmark` | buildings waiting for a hand-made model | plain | |

### Openings and trim

| Name | Used for | Library set |
|---|---|---|
| `Kozijn_Wit` | white frames | plain |
| `Kozijn_Donker` | anthracite frames | plain |
| `Kozijn_Hout` | dark stained wood frames | plain |
| `Glas` | glass | plain, kind `glass` |
| `Deur_Groen`, `Deur_Zwart`, `Deur_Hout` | door leaves | plain |
| `Roldeur` | roller doors | `painted_metal_shutter`, 2.0 m |
| `Hardsteen` | sills, steps, old plinths | plain |
| `Lijst_Wit` | cornices, fascias | plain |
| `Zink` | gutters, roof trim | plain |

### Roofs

| Name | Used for | Library set | Size (m) |
|---|---|---|---|
| `Dak_Pannen_Oranje` | clay pantiles | `clay_roof_tiles_02` | 2.5 |
| `Dak_Pannen_Antraciet` | dark tiles | `grey_roof_01` | 8.0 |
| `Dak_Leien` | slates | `grey_roof_tiles_02` | 1.5 |
| `Dak_Bitumen` | flat roofs | `bitumen` | 20.0 |
| `Dak_Grind` | gravel on flat roofs | `gravel_ground_01`, lighter | 3.0 |
| `Dak_Sedum` | green roofs | `aerial_grass_rock`, tinted green | 15.0 |
| `Dak_Staal` | steel roofs | `corrugated_iron_02` | 2.7 |
| `Dak_Riet` | thatch | `riet_01` | 2.5 |

### Barriers, structures, stand-ins

| Name | Used for | Library set |
|---|---|---|
| `Tuinmuur` | garden walls | `brick_wall_001`, 3.0 m |
| `Schutting` | wooden fences | `wooden_planks`, 2.0 m |
| `Haag` | hedges | `forest_leaves_03`, tinted green, 2.3 m |
| `Hek_Gaas` | mesh fences | drawn by the tool, kind `cutout` |
| `Hek_Spijlen` | railings | drawn by the tool, kind `cutout` |
| `Geluidsscherm` | noise barriers | `concrete_slab_wall_02`, 2.1 m |
| `Hout` | jetties, fenders | `old_wood_floor`, 3.0 m |
| `Staal`, `Meerpaal`, `Ponton` | as today; `Ponton` (pontoons) was added in P1.1 | plain |
| `Boomstam`, `Blad` | tree stand-ins | plain |

## Appendix B. Facade style table

Starting values. They are data in `src/facades/styles.py` and are tuned by
looking at the review pictures. The era keys are the ones `src/facade.py`
uses today; keep its year boundaries.

| Era | Wall materials | Frames | Storey (m) | Bay (m) | Window w by h (m) | Sill (m) | Reveal (m) | Extras |
|---|---|---|---|---|---|---|---|---|
| historic | `Oud`, `Bruin`, `Stuc` | `Wit` | 3.4 ground, 3.0 above | 1.6 | 1.05 by 2.0 | 0.7 | 0.10 | cornice, `Hardsteen` plinth 0.5 m, door with top light, mullion and transom |
| interbellum | `Rood`, `Bruin` | `Wit` | 3.0 | 2.2 | 1.3 by 1.7 | 0.8 | 0.10 | top light row, eaves overhang 0.5 m, dark plinth 0.4 m |
| postwar | `Geel`, `Rood`, `Beton` | `Wit` | 2.8 | 3.0 | 2.0 by 1.5 | 0.85 | 0.08 | concrete lintel band, balconies on flats |
| modern | `Bruin`, `Rood`, `Paars` | `Hout`, `Wit` | 2.7 | 2.7 | 1.8 by 1.5 | 0.85 | 0.08 | dark tiles |
| contemporary | `Paars`, `Grijs`, `Stuc` | `Donker` | 3.0 | 3.0 | 1.8 by 2.3 | 0.1 | 0.12 | flat roof trim, one pane |
| monumental | `Oud`, `Natuursteen` | `Wit` | 5.0 | 3.0 | 1.2 by 3.5 | 1.5 | 0.25 | landmark slot first |
| industrial | `Damwand`, `Beton` | `Donker` | 5.0 | none | roller door 4.0 by 4.2 | | 0.05 | concrete plinth 1 m, one personnel door |

Overrides by use:

- Shop on the ground storey: storey 3.8 m, glazing between piers of 0.45 m,
  plinth 0.4 m, fascia band 0.5 m.
- Office: window band 1.6 m high on a 1.8 m module, sill 0.9 m.
- Structure (`ARCH_STRUCTURE`): no openings.

A real brick in the Netherlands is 210 by 100 by 50 mm, a course with its
joint about 62.5 mm, sixteen to the metre. The library sets keep their own
brick size; tiling by `1 / size_m` shows them at the size they were scanned.

## Appendix C. Golden areas

Squares of 400 m in RD coordinates (EPSG:28992), cut from the three areas
built for the review. Contents were counted from those builds on 2026-12-08.

| Config | xmin ymin xmax ymax | What it holds |
|---|---|---|
| `golden/centrum.json` | 136500 455700 136900 456100 | Utrecht centre. 619 buildings: 294 shops, 155 houses, 86 monumental, 41 offices, 22 apartment blocks, 21 industrial. 316 built before 1900, 258 from 1900 to 1944. A canal (0.56 ha of water), 1.5 ha of clinker road, 2.0 ha of walkway tiles. Holds the Dom tower (pand `0344100000039864`, 104 m, built 1382) and the Dom church (`0344100000005581`, 78 m): the test case for the landmark slot. |
| `golden/woonwijk.json` | 193300 445300 193700 445700 | Arnhem Bronbeek. 397 buildings, 390 of them houses. 356 built from 1900 to 1944, 39 from 1945 to 1974. |
| `golden/bedrijven.json` | 109950 389000 110350 389400 | Hazeldonk. 25 buildings: 16 offices, 8 sheds, 1 house, built from 1975 to 2009. 4.1 ha of asphalt, 5.2 ha of grass, 1.4 ha of water. |
| `golden/nieuwbouw.json` | 132400 455800 132800 456200 | Parkwijk, Leidsche Rijn. 586 buildings: 551 houses, 34 blocks of flats of five to eight storeys, 1 office. 525 built from 2000 to 2009, 61 from 2010 to 2022. Chosen on 2026-12-08 from the 3DBAG attributes as the 400 m square in Leidsche Rijn with the most blocks of flats among squares built almost wholly after 2000. |

What the first three lack: buildings from after 1995 (19 in all) and blocks
of flats. The fourth square fills that gap.

Counted by the golden builds of P0.1 (every building that reaches into the
square): centrum 635, woonwijk 673, bedrijven 27, nieuwbouw 586.

The wind turbine (pand `0879100000024198`, RD 109472 389193, 136 m, classed
today as an apartment block of 45 storeys) lies outside the third square.
The test for `ARCH_STRUCTURE` uses its numbers as a made-up building. The
full Hazeldonk area shows it in Phase 3.

Config shape, as `map_pipeline/config.json` has it:

```json
{
  "name": "golden_centrum",
  "bbox": {"crs": "EPSG:28992", "xmin": 136500, "ymin": 455700, "xmax": 136900, "ymax": 456100},
  "detail": "standard"
}
```
