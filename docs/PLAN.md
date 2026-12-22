# TerreinLab: plan for a high-quality Unity result, version 2

Written 2026-12-09. **This plan applies to branch `claude/sweet-ride-cunlqm`**
(tip `919f63d` when written), not to the code on the branch this file sits
on. Companion file: `docs/ASSETS.md`.

Version 1 was written against `45467c9` and did not know the 67 commits that
`sweet-ride` holds after it. A first run of version 1 did Phase 0 and Phase 1
on the old base; that work is listed in section 8 as a reference to port
from. Nothing of it is merged.

An orchestrating agent reads this file in full, runs the phases in order,
hands steps to sub-agents and writes what happened into the progress log at
the end. A new session resumes from that log.

Contents

1. Decisions
2. The design in short
3. Where `sweet-ride` stands
4. Contract v2
5. Rules for every agent
6. How work is checked
7. Phases and work packages
8. The earlier run, to port from
9. Orchestration
10. Kick-off prompt
11. Progress log
Appendix A. Golden areas
Appendix B. Facade values where nothing was measured

---

## 1. Decisions

Taken by the owner on 2026-12-08 and 2026-12-09. Settled: do not ask again.

1. The Blender file keeps the clean, finished style the modellers work in. Unity gets the high quality look.
2. Shadow removal from the aerial photo goes.
3. Renders are not a product. No image metrics such as NVIDIA FLIP.
4. Materials get an upgrade.
5. Facades get a facelift.
6. The code gets simpler, not larger.
7. No cars and no boats. The feature leaves the pipeline.
8. No skies. The Unity scene brings its own.
9. Unity 6000.7 with URP. A Unity importer package is the way in.
10. The survey style is retired, with the `ribcage` and `triangles` meshers and the preview render.
11. The owner supplies the trees, from 2026-12-09.
12. The work builds on `claude/sweet-ride-cunlqm`.
13. The street photos stay: Mapillary, own photos, alignment, facade measurement, all of it.

Bicycles, traffic signs, road markings, solar panels, platforms and the rest
of what `sweet-ride` added stay. Decision 7 is about cars and boats only.

## 2. The design in short

`sweet-ride` already has the route from pipeline to Unity, and it stays:
textures beside the FBX, `materials.json` for what the FBX cannot carry, and
the importer package that applies it to URP Lit. The plan does not build a
second route. It finishes this one.

What is left to do:

- **One material table and one texture fetcher.** Today three modules fetch
  Poly Haven sets in three ways (`src/textures.py` for walls,
  `src/kit_materials.py` for furniture, `src/paving.py` for the ground).
  They become one table and one fetcher. Every material in the model gets a
  `materials.json` entry from that table.
- **Ground** that still wears the aerial photo where BGT names the surface
  (yards, planting, fields, forest floor, sand) gets table materials.
- **Facades become geometry.** `sweet-ride` already computes a layout per
  wall (storeys, bays, windows, door, shop front), from the street photos
  where they read the wall and from the registers elsewhere. Today that
  layout is painted onto atlas pages. It becomes real openings with depth,
  frames, glass, sills and doors, on wall materials at true scale.
- **Roofs**: pitched roofs get roof tile materials, coloured from the 8 cm
  roof photo. Flat roofs keep the 8 cm photo, which shows what stands on them.
- **Unity package**: compiled and tested on Unity 6000.7, the tree placer
  takes the owner's trees, an import report, Mesh LOD, a screenshot command.
- **Less code**: shadow removal, the survey style, two meshers, the preview
  render, cars and boats go. The largest files are split.

On decision 1: with `layered.paving` on (the default on `sweet-ride`) the
`.blend` shows the photographed paving too. The flat colours of the
modellers' file come back with `layered.paving: false`. One model serves
both; there is no separate flat export.

## 3. Where `sweet-ride` stands

Measured on 2026-12-09 at `919f63d`.

### Size

- Python outside tests: 66,159 lines. Tests: 22,024 (`tests/test_pipeline.py` alone 19,499, plus `test_street_photos.py`, `test_street_detail.py`, `test_facade_layout.py`). C# in the Unity package: 5,621. README: 4,178.
- Largest files: `tests/test_pipeline.py` 19,499, `blender/process.py` 5,074, `ui/index.html` 4,578, `ui/server.py` 2,428, `src/structures.py` 2,372, `pipeline.py` 2,330, `src/validate.py` 2,161, `src/terrain_mesh.py` 1,970, `src/traffic.py` 1,809, `src/tunnels.py` 1,787, `src/buildings.py` 1,779, `src/barriers.py` 1,727, `src/facade.py` 1,661, `src/roads.py` 1,643.
- Tests run with `.venv/bin/python tests/test_pipeline.py --offline` from `map_pipeline/`, and the three other test files the same way.

### What it does that this plan builds on

- **Unity package** `map_pipeline/unity/com.terreinlab.importer` (declares Unity 2021.3): import settings, texture settings, `materials.json` onto URP Lit, GPU instancing, custom properties on `TerreinLabProperties`, RD and NAP conversion on `TerreinLabModel`, *Reimport models*, *Place trees* (SpeedTree `.st` assets only, chosen by a palette `TreePalette.asset` on setting, height and crown), *Scatter plants* (Megascans, GPU instanced).
- **Materials**: `src/kit_materials.py` (`TEXTURE_SETS`, `SURFACES`, `M_kit_*`), `src/paving.py` (`PAVINGS` by layered material name), `src/textures.py` (wall photographs). `materials.json` is written by `blender/process.py`.
- **Ground**: `layered.paving` puts photographed paving on every road, walkway and lawn, coloured from the street photos or the aerial.
- **Buildings**: `src/kinds.py` (kind per building from OSM, TOP10NL, monuments, BAG), `src/facade_layout.py` (a layout per wall), `src/wall_atlas.py` (each exposed wall drawn for itself onto atlas pages, `facade.drawn_walls`), `src/facade_observed.py` and `src/facade_measure.py` (styles measured from photos), `src/doors.py` (doors as geometry on closed buildings), `src/roofs.py` (8 cm roof photo pages `roofs_*.png`), `src/landmarks.py`, `src/solar.py`.
- **Trees**: `trees.json` with a setting per tree (street, park, water, forest, yard).
- **Street detail**: traffic signs (NDW), lights, road markings, drain covers, street objects from OSM and Mapillary, terraces, bicycles, guardrails, platforms, tunnels, passages, werven, harbour kit.

### What goes against the decisions

- `src/relight.py` (728 lines) and its stage. `src/roofs.py` matches its pages to the relit ground (`relight.Relighting`), and `src/roads.py` calls `burn_triangles`.
- Cars and boats: `src/vehicles.py` (555), car colours from the RDW register, the vehicle atlas and car surfaces in `src/kit_materials.py`, `vehicles` in the config (on by default for the survey style), `vehicles.json`. Files that mention vehicles: `blender/process.py`, `pipeline.py`, `ui/server.py`, `src/facade.py`, `src/traffic.py`, `src/config.py`, `src/export.py`, `src/validate.py`, `src/kit_materials.py`, `src/sources.py`, `src/signs.py`, `src/furniture.py`, `Editor/TerreinLabImportSettings.cs`.
- The survey style and the `ribcage` and `triangles` meshers. Branch `claude/brave-keller-64ilbt` holds one commit (`bd6c5bd`, 2026-11-26) that makes `ribcage` the default layout. It was never merged into `sweet-ride` and goes with the retirement.

### Other branches

`claude/sweet-cori-v3ujcc` is a second run of plan version 1 on the old base
(20 commits on 2026-12-09, up to P1.2). Like the first run, it is reference
only.

## 4. Contract v2

### 4.1 Materials

One table, `map_pipeline/src/materials.py`, replaces `PAVINGS`,
`TEXTURE_SETS` and `SURFACES` and the wall photographs of `src/textures.py`.
One row per material:

| Field | Meaning |
|---|---|
| `name` | the material name in Blender, the FBX and Unity |
| `rgb`, `roughness` | the flat look (used with `layered.paving: false` and where no set loads) |
| `texture` | Poly Haven slug, `drawn:<name>`, or none |
| `size_m` | real size of one repeat |
| `neutral` | the photograph is reduced to grain and `rgb` gives the hue |
| `metallic`, `smoothness` | where the set has no map |
| `kind` | `opaque`, `cutout`, `glass` or `water` |
| `hue` | ground paving only: the colour its photograph is scaled to, where it differs from the modellers' flat `rgb` |
| `aerial_share` | ground paving only: how far the colour read from the aerial wins over `hue` |

Colours in the table are linear RGB; rows written in sRGB use the `srgb()`
helper. `ATLASES` in the same module lists each material still drawn on an
atlas, with the reason it stays one or the row that replaces it; `PHOTOS`
lists the photo materials.

Rules:

- Names stay as they are where they exist (`Asfalt`, `Bakstenen`, `M_kit_metal`, ...). Renaming is not part of this plan.
- Every material in the model has a row, or is one of the photo materials (`M_aerial`, `M_roof_*`, photo wall pages). A test checks it.
- One fetcher, `src/polyhaven.py`: download once into `work/_textures/`, colour, OpenGL normal and a mask with metal in R and smoothness in A (`*_ms.png`, the layout the importer expects), at `export.pbr_texture_px`. A drawn fallback when offline.
- `materials.json` keeps its present shape. Every row of the table used in the model is written to it.

New rows the packages need, with Poly Haven sets checked on 2026-12-08
(size of one repeat in metres):

| Use | Row | Set | Size |
|---|---|---|---|
| Red brick | `Gevel_Baksteen_Rood` | `brick_wall_09` | 2.01 |
| Red-brown brick | `Gevel_Baksteen_Roodbruin` | `brick_wall_001` | 1.0 |
| Purple-brown brick | `Gevel_Baksteen_Paars` | `brick_wall_10` | 1.9 |
| Yellow brick | `Gevel_Baksteen_Geel` | `brick_wall_12` | 1.9 |
| Grey modern brick (reads pale grey-beige) | `Gevel_Baksteen_Grijs` | `brick_wall_003` | 1.05 |
| Old orange brick | `Gevel_Baksteen_Oranje` | `brick_wall_07` | 1.7 |
| Plaster | `Gevel_Stuc` | `white_stucco` | 2.0 |
| Concrete panels | `Gevel_Betonpanelen` | `concrete_slab_wall` | 2.3 |
| Profiled steel cladding (the set is red: neutral, grey) | `Gevel_Staalplaat` | `box_profile_metal_sheet` | 2.0 |
| Stone | `Gevel_Natuursteen` | `sandstone_blocks_04` | 3.0 |
| Clay pantiles | `Dak_Pannen_Rood` | `clay_roof_tiles_02` | 2.5 |
| Dark roof tiles | `Dak_Pannen_Antraciet` | `grey_roof_01` | 8.0 |
| Slates | `Dak_Leien` | `roof_slates_03` | 3.0 |
| Thatch | `Dak_Riet` | `riet_01` | 2.5 |
| Corrugated steel roof | `Dak_Golfplaat` | `corrugated_iron_02` | 2.7 |
| Bare soil, fields | `Aarde` | `farm_soil` | 2.0 |
| Forest floor | `Bosgrond` | `forrest_ground_01` | 2.0 |
| Sand | `Zand` | `coast_sand_01` | 15.0 |
| Planting beds | `Beplanting` | `wood_chips` | 2.0 |

Every slug and size was checked against the Poly Haven catalogue on
2026-12-09 (`tests/test_live_services.py` repeats the check online). B1
measured the brick courses: `Gevel_Baksteen_Roodbruin` and `_Grijs` lay at 1.0
and 1.05 m, not the catalogue's 3 and 4 m. B3 moved `Gevel_Stuc` to
`white_stucco` (the plaster photograph read as blotches at eye height). More
wall rows: `Gevel_Baksteen_Historisch`, `_Modern`, `Gevel_Beton_Glad`,
`Gevel_Beton_Bekisting`, `Gevel_Hout`. Parts of the buildings (B2, B3):
`Pui_Bord`, `Glas` (opaque), `Kozijn`, `Deur`, `Staaldeur`, `Dorpel`,
`Roldeur`, `Goot_Zink`, `Daktrim`, `Plint`.

### 4.2 UVs

As `sweet-ride` has them: metres on paving and kit materials. New geometry
from this plan (walls, openings, roofs) gets UVs in metres too: walls along
the wall and up, roofs along the eaves and up the slope.

### 4.3 Files beside the FBX

- `trees.json` stays, with its setting per tree. It is what *Place trees* reads.
- `vehicles.json` goes.
- `metadata.json` gains `review_spots`: six eye-level spots on public roads, `{x, y, z, yaw}` in Unity coordinates, used by the review render and the Unity screenshot command. Three eye points 1.7 m above a road (`maptile_role` "road"), each with a level view down the street and one at the nearest wall, found in the Blender stage (`blender/scene/review_spots.py`). The frame is the one `unity_axis` names and `TerreinLabModel` converts with: x east, y up (the model's heights, NAP minus `ground_z_offset_nap`), z north, metres from the model origin; `yaw` in degrees clockwise from north, as `Quaternion.Euler(0, yaw, 0)` turns +z. Not yet seen in Unity: package C's first screenshot from spot 1 must show the street the review render's `spot_1` shows.

### 4.4 Unity

- Unity 6000.7 with URP. The package's `package.json` says so.
- Trees: the palette picks a species by setting, height and crown, as now. A species name resolves to a SpeedTree `.st` asset or to a prefab of that name, so the owner's trees work whatever form they come in. See `docs/ASSETS.md`.

## 5. Rules for every agent

1. **Delete before you add.** Each step removes what it replaces in the same step. No old path kept "for now".
2. **One way to do each thing.** One ground style, one mesher, one material table, one texture fetcher, one facade system.
3. **Tables over branches.** Materials and facade values are data.
4. **No new configuration key** unless a user would change it per area. A removed key goes into `RETIRED` in `src/config.py` with one line saying what replaced it.
5. **No new file above 800 lines.** A step that owns a larger file leaves it smaller than it found it.
6. **Tests check behaviour that can break.** A test that only repeats the code is not written.
7. **Measure, then claim.** Reports give numbers from a run: tests, triangles, seconds, lines added and removed.
8. **Look at the result.** A step that changes geometry or materials ends with review pictures before and after. The worker looks at them and says what is still wrong.
9. **Stay in your files.** Each package lists what it owns. `pipeline.py`, `src/config.py` and the Blender main module are the orchestrator's.
10. **Look things up.** For the Blender Python API and the Unity 6000.7 scripting API, read the documentation before writing a call.
11. **Do not touch** `blender/assets/curb_generator.blend` or the behaviour of `blender/maptile_tools.py` without asking. They belong to the modellers.
12. **The street photos stay.** A step may move or split their code, never drop a capability.

Targets for the whole plan: Python outside tests ends below 66,159 lines,
new work included. The README drops from 4,178 lines to under 1,500.

## 6. How work is checked

### 6.1 Anywhere

- **Tests**, offline, from `map_pipeline/`. After the split in P0.5: `TERREINLAB_OFFLINE=1 .venv/bin/python -m unittest discover -s tests -t .`
- **Golden areas**: four squares of 400 m, Appendix A. Rebuilt offline after P0.2.
- **Numbers**: `blender_summary.json` and `metadata.json`.
- **Pictures**: `tools/review_render.py` renders `model.blend` from eye height with Cycles on the CPU, about a minute a view on 4 cores. A development tool, not a product. Pictures go to `work/_review/`.
- **Street photos** need a Mapillary token (`MAPILLARY_TOKEN`, or `map_pipeline/.env`). Without one the stage is skipped and the model builds. Golden builds without a token are the baseline. If a step changes photo code and no token is set, say so in the report and ask the owner for one.

### 6.2 With Unity 6000.7

Package C delivers *Tools → TerreinLab → Review capture*, also callable in batch mode:

```
<Unity> -batchmode -projectPath <project> \
    -executeMethod TerreinLab.Editor.Review.Capture \
    -terreinlabArea <path to output/<area>> -quit -logFile -
```

It imports the area, places trees, saves a screenshot from each review spot
and writes `ImportReport.md` (triangles, renderers, materials without a
`materials.json` entry, palette species not found). No `-nographics`.

### 6.3 What "better" means

From the review spots of each golden area, at 1.7 m:

- A door on every house that has a street side.
- Windows with depth, frames and glass; storeys and bays as the layout says.
- No window on a wall that touches a neighbour.
- Brick, tiles and paving at true scale.
- No photo visible on a road, walkway, yard or pitched roof.
- No shed, mast or turbine with house windows.
- No holes, flipped faces or flicker.

## 7. Phases and work packages

### Phase 0. Clear the ground

One step at a time. Port from the earlier run (section 8) wherever its
commit fits; `sweet-ride` has more stages and more sources, so expect to
redo parts by hand.

**P0.1 Baseline.** Start a branch from the tip of `sweet-ride`. Create the
venv. Run all offline test files and record counts and seconds. Add the four
golden configs (take them from commit `63790ca`). Add `tools/review_render.py`
(take it from `318855d`; its `--library` option is replaced in P1.2). Build
the golden areas and render the baseline pictures. Record per area: objects,
triangles, materials, seconds per stage.

**P0.2 Builds without the network.** `--offline`: every download is read
back from `work/<area>/`, a missing file is named. Port `c71d7ef`, and cover
the sources `sweet-ride` added: OSM tiles, TOP10NL, monuments, NDW, RIVM,
BAG addresses, the roof WMS, Mapillary metadata and images.

**P0.3 Shadow removal out.** Port `57015b0`. Also: `src/roofs.py` matches
its pages to the plain aerial, the relighting notes in `ui/server.py` go,
the README chapter goes. The tree detection keeps what it needs from the
leaf-off photo; only the shadow removal goes.

**P0.4 Survey style, two meshers, preview render, cars and boats out.**
Port `b2e9a48` and `f269177`, decide what goes by a coverage run of the
golden builds and the tests. Cars and boats: everything listed in section 3,
the car surfaces and vehicle atlas in `src/kit_materials.py`, the RDW
colours. Where the photo code counted parked cars as occluders it reads BGT
parking bays: keep that. Bicycles stay. Done when `grep -ri vehicle` finds
nothing outside `RETIRED` and the golden areas build.

**P0.5 Split the large files.** `tests/test_pipeline.py` into one file per
module with `tests/helpers.py`; `blender/process.py` into `blender/scene/`;
`src/validate.py` into `src/checks/`. Model the splits on `f9bb794`,
`9c17ac6` and `ad87bef`. Pure moves. Done when the same tests pass and a
golden build gives the same `blender_summary.json`.

**P0.6 CI.** Take `3596a28`.

**Gate 0.** Report lines before and after, tests, build times, baseline
pictures.

### Phase 1. The contract

**P1.1 One material table, one fetcher.** As in 4.1. Port the fetcher idea
of `8ae6b0e` (`src/polyhaven.py`). Move every row of `PAVINGS`,
`TEXTURE_SETS`, `SURFACES` and the wall photographs into `src/materials.py`.
List the materials still drawn on atlases (`M_furniture`, `M_fence`,
`M_signs`, `M_traffic`, `M_traffic_symbols`, `M_rail`, `M_structure`,
`M_tree`, `M_water`, `M_werfmuur`, `M_bridge_brick`) and give each a row or
a reason to stay an atlas. Done when the three old fetchers are gone and
every material in the golden models has a `materials.json` entry or is a
photo material.

**P1.2 Review render from `materials.json`.** `tools/review_render.py`
dresses each material from `materials.json` and the textures beside the
FBX, so the picture shows what Unity will show. Review spots go into
`metadata.json` (4.3). Add `--board`.

**P1.3 Hooks.** Port `4da1c69`: one call per Phase 2 package in
`pipeline.py` and the Blender main module, so workers do not edit them.

**Gate 1.** Section 4 matches the code. The owner gets boards of the golden
areas, dressed, beside the baseline.

### Phase 2. In parallel

The hooks (P1.3): package A's stages are the functions of
`src/stages/ground.py` and `src/stages/structures.py`, its drawn atlases
`src/atlases.py` (moved out of `src/facade.py` so the packages share no file), its Blender builders
`add_ground` and `add_waterside` (`blender/scene/ground.py`), `add_barriers`,
`add_guardrails` and `add_railways_and_bridges` (`blender/scene/structures.py`);
package B's are `src/stages/buildings.py` and `add_buildings`
(`blender/scene/buildings.py`). Each package owns its files in `src/stages/`
and the `CHECKS` list of each of its check modules; `src/stages/__init__.py`
(the `Run` they share) is the orchestrator's.

#### Package A. Ground and structures

**Owns.** `src/layered.py`, `src/layered_mesh.py`, `src/surfaces.py`,
`src/paving.py`, `src/barriers.py`, `src/harbour.py`, `src/harbour_kit.py`,
`src/structures.py`, `src/rails.py`, `src/railings.py`, `src/werf.py`,
`blender/scene/ground.py`, `blender/scene/structures.py`, their tests and checks.

1. List the BGT surface values in the golden areas. Every value maps to a table material. The terrain object today wears the aerial wherever no layer covers it; named surfaces there (yards, planting, fields, forest floor, unpaved, sand) get table materials and metre UVs. The photo stays only where BGT says nothing.
2. The atlases of P1.1 that belong to this package get table materials.
3. Done when no road, walkway, lawn or named surface shows the photo at eye level, and ground triangles are reported against the baseline.

#### Package B. Buildings

The largest package. Three milestones, pictures after each.

**Owns.** `src/buildings.py`, `src/facade.py`, `src/facade_layout.py`,
`src/facade_uv.py`, `src/wall_atlas.py`, `src/facade_observed.py`,
`src/doors.py`, `src/kinds.py`, `src/roofs.py`, `src/usage.py`,
`src/addresses.py`, a new package `src/facades/` for the geometry,
`blender/scene/buildings.py`, their tests and checks. The photo modules
(`facade_measure`, `facade_capture`, `photo_*`, `pose_refine`, `mapillary`,
`street_photos`, `own_photos`) are read, not changed, unless a milestone
needs a change; say so in the report.

**B1. Walls and roofs.**
1. Walls get a table material by era and kind (brick, plaster, cladding, stone), tinted with the wall colour the layout holds (measured where photos read it), UVs in metres.
2. Roofs: steeper than 10 degrees get pantiles, dark tiles, slates or thatch, chosen by the median colour of the 8 cm roof photo inside the roof outline. Flat roofs keep the 8 cm photo. Industrial pitched roofs get corrugated steel.
3. Check the wind turbine of Hazeldonk (pand `0879100000024198`, 136 m, classed as a 45 storey apartment block on `45467c9`). Slender structures get no windows.

**B2. Openings.** The layout of each wall (`facade_layout`) becomes geometry:
the wall is a grid of quads, each opening set back by a reveal with four
reveal faces, no T-junctions left. Doors, shop fronts and roller doors from
the layout. Blind walls (against a neighbour) and narrow faces stay closed.
Appendix B gives values where the layout has none.

**B3. Parts.** Frames, glass, sills, mullions and transoms by era, door leaves
and steps, shop front piers and fascias, gutters along pitched eaves, trims
along flat roofs, plinths. All merged into the building, each on a table
material. Then the painted wall atlas goes: `wall_atlas` pages and the era
tiles of `src/facade.py`, except what the photo texture option
(`photos.textures`, off by default) still needs.

**Done when.**
- Tests on made-up walls: expected storeys and bays, a blind wall gets nothing, every wall closed, normals outward.
- Golden areas: at least 95 percent of houses with a street side have a door; no opening on a blind wall; every building face has a table material or a photo material.
- Buildings of `golden/centrum` under 1.5 million triangles; report per area and the ten heaviest buildings.
- Collision stays the plain shell.
- Pictures pass 6.3.

#### Package C. Unity package

Runs on the owner's machine with Unity 6000.7. **Its first step can start
now**, before Phase 0, because the owner's trees arrive on 2026-12-09.

**Owns.** `map_pipeline/unity/com.terreinlab.importer/` only.

1. **Trees first.** The palette resolves a species name to a SpeedTree `.st` asset or a prefab of that name. Prefabs are measured the same way for height and crown. Place the owner's trees on a golden area and look.
2. Set the package to Unity 6000.7. Compile, fix warnings and errors, run the edit-mode tests.
3. Remove what handled cars and boats.
4. `ImportReport.md` and *Review capture* (6.2).
5. Mesh LOD on import, where Unity 6000.7 offers it.
6. A settings report: URP settings that hold the look back (shadow distance, cascades, soft shadows, ambient occlusion). It changes nothing. No sky and no lighting rig.

**Done when** a clean Unity 6000.7 URP project imports the golden areas
without console errors, every material resolves, trees are placed, and
screenshots exist from every review spot.

### Phase 3. Together

1. Merge A, B and C. Build the golden areas and two full areas: Utrecht centre (`136300 455400 137100 456200`) and Hazeldonk (`109450 388600 110450 389600`). Fix what the pictures show.
2. On the owner's machine: import, place trees, screenshots, import reports, frames per second from two review spots.
3. Rewrite the README to under 1,500 lines.
4. A critic agent that has seen none of the work gets the before and after pictures and 6.3, and lists every defect.

### Phase 4. Later

Street furniture as prefabs where `docs/ASSETS.md` lists them; landmark
models swapped in by the `landmark` property; tree species from municipal
registers; paving that follows the street; water and glass shaders if the
stock look falls short.

## 8. The earlier run, to port from

On branch `ccr-071d37a0-g6swxq`, against `45467c9`. Read a commit with
`git show <hash>` and port its idea; a cherry-pick will conflict.

| Commit | What |
|---|---|
| `63790ca` | four golden area configs |
| `c71d7ef` | `--offline` builds from kept downloads |
| `57015b0` | shadow removal out (-2,475 lines) |
| `b2e9a48` | cars and boats out |
| `f269177` | survey style, two meshers, preview render out |
| `ad87bef` | `src/validate.py` into `src/checks/` |
| `f9bb794` | `blender/process.py` into `blender/scene/` |
| `9c17ac6` | tests split per module |
| `3596a28` | CI on NumPy 2 and NumPy 1 |
| `8ae6b0e` | one Poly Haven fetcher, `src/polyhaven.py` |
| `318855d` | review render with `--board` and review spots |
| `4da1c69` | hooks for the Phase 2 packages |

Its progress log (section 11 of `docs/PLAN.md` at `bf44dfc`) has the
measurements. Its Phase 2 work in progress is on branches `pkg-a-ground`,
`pkg-b-buildings` and `pkg-c-placements`, reference only. Its material
table and placements manifest are superseded by this plan.

## 9. Orchestration

- One orchestrator owns this file, `pipeline.py`, `src/config.py`, the Blender main module and every merge.
- Workers run as sub-agents; Phase 2 packages A and B each in its own git worktree. Workers commit in their worktree; the orchestrator merges and pushes.
- **`sweet-ride` can move.** Before each gate, fetch it; if it has new commits, merge them into the working branch first and say so in the log.
- A worker's brief is its section, sections 4, 5 and 6, and the files it owns. Its report: what changed, lines added and removed per file, tests, the numbers its finish line asks for, review picture paths, what still looks wrong.
- The orchestrator looks at the pictures itself before merging.
- After B2, B3 and Phase 3, a fresh agent that has seen only the pictures and 6.3 lists defects.
- Package C needs the owner's machine. Do not write C# that was never compiled. Tell the owner when a step of C is ready to run there.
- Stop and ask only for what costs money and for anything on the owner's machine.
- After each step, a line in section 11: date, step, commit, numbers.

## 10. Kick-off prompt

```
You are the orchestrator for docs/PLAN.md, version 2. The plan applies to
branch claude/sweet-ride-cunlqm. Your checkout starts from that branch. The
plan files are on branch ccr-071d37a0-g6swxq: copy them into your branch
first with
  git fetch origin ccr-071d37a0-g6swxq
  git checkout FETCH_HEAD -- docs/PLAN.md docs/ASSETS.md
and commit them.

Read docs/PLAN.md and docs/ASSETS.md in full. Run Phase 0 and Phase 1 in
order, one step at a time, with sub-agents, checking their work yourself.
After Gate 1, run packages A and B as parallel sub-agents in separate
worktrees. Package C needs the owner's machine with Unity 6000.7: do not
write it blind.

Follow section 5 without exception. Section 1 is settled. Log every step in
section 11 and push. Report at each gate with numbers and pictures; keep
going between gates.
```

## 11. Progress log

| Date | Step | Commit | Result |
|---|---|---|---|
| 2026-12-09 | Plan version 2 written for `sweet-ride` | see git log | Version 1 run on hold at `bf44dfc`; its work is listed in section 8 |
| 2026-12-09 | P0.1 baseline | d098e5e, 9e2a2d9, 6412ab0 | Branch `claude/plan-v2-orchestrator` from `919f63d`. Tests: `test_pipeline.py --offline` 889 run, 4 skipped, 49 s; `python -m unittest tests.test_street_photos tests.test_street_detail tests.test_facade_layout` 75 + 33 + 13, 5 s (these three take no `--offline`). Lines: Python outside tests 66,545 (66,159 plus the review tool's 386), tests 22,024, C# 5,621, README 4,178. Golden configs from `63790ca`; `tools/review_render.py` from `318855d` without `--library`. Online builds (objects / triangles / materials in use / buildings / trees / seconds): centrum 930 / 271,602 / 69 / 635 / 261 / 360, woonwijk 1,796 / 197,847 / 48 / 673 / 1,103 / 231, bedrijven 556 / 86,114 / 32 / 27 / 504 / 140, nieuwbouw 686 / 136,687 / 48 / 232 / 425 / 141. Slowest stages: buildings (centrum 125 s, woonwijk 58 s), traffic signs 25 to 44 s, aerial relighting 11 to 19 s. Centrum exits 1: `decks_above_the_ground_they_cross` fails at 96.2 % on the base. Nieuwbouw did not build on the base: `src/passages.py` `opening()` met a self-crossing mitred buffer (GEOS TopologyException); fixed with `buffer(0)` only where GEOS refuses, so the other areas build the same. Counts from the .blend, collision left out. Baseline boards in `work/_review/baseline/`, camera spots in its `views.json` files. |
| 2026-12-09 | P0.2 offline builds | 72be15f, 457353c | `--offline`: every response through `http_util.get_with_retry` is kept in `work/<area>/_downloads/` (named for the URL), read back offline; a missing one stops the run with its name. Covers AHN, aerial and roof WMS, BGT, 3DBAG API and tiles, BAG, NWB, TOP10NL and water boards (OGC API), monuments and RIVM, NDW, OSM tiles, Poly Haven, Mapillary (unit test only: no token here). Shared caches `work/_textures`, `_ndw`, `_bag3d`, `_signs` stay and are read where they are; Commons is not asked offline (it answers this machine with 429, so every sign face is drawn, as online). Fixed on the way: 3DBAG static tiles arrive decompressed and failed to read; `ahn_dsm.tif` left by the trees stage's wider window changed water levels on a rebuild, so each run deletes it first. +364, -19 (Python outside tests +126). Tests: 895 + 122, 4 skipped, 44 s. Offline builds under `unshare -n` identical to the online baseline in objects, triangles and materials: centrum 104 s, woonwijk 73, bedrijven 48, nieuwbouw 60. `_downloads`: 97, 49, 25, 35 MB. Not routed: `ui/server.py` geocoder and map preview tiles (UI only). `http_util.retry_call` is unused (goes in P0.4). |
| 2026-12-09 | P0.3 shadow removal out | 915adcc, cb4545d | +131, -2,764. Python outside tests 66,679 to 65,587, tests 22,240 to 20,836, README 4,181 to 4,045. Gone: `src/relight.py`, the relighting stage, the surface grain, the canopy shade, `aerial_relighting` in metadata; `aerial.deshadow`, `trees.ground_shade`, `surfaces.detail_strength` into `RETIRED`. `burn_triangles` moved into `src/roads.py` (goes in P0.4). `src/roofs.py` no longer matches its pages to the ground: same flight, same service. `aerial.png` is now pixel for pixel the kept WMS response. Paving tints, read from the aerial, came out dark where the flight's shadows lie (centrum brick 132 to 78); they now take the 50 to 90 percentile of brightness, the sunlit half (brick 113). Tests: 836 + 123, 4 skipped, 27 s; 59 went with their code. Offline builds: objects, triangles and materials identical; centrum 109 to 84 s, woonwijk 79 to 57, bedrijven 51 to 34, nieuwbouw 66 to 52. Boards in `work/_review/p03/` (centrum ground a shade darker than the baseline, bedrijven unchanged). For the owner: street photo gain is matched to the aerial in a ring round the camera, which now holds the flight's shadows; in centrum the reference is 0.68 of the relit one at the median, so measured walls would come out about 24 % darker. Needs a Mapillary token to confirm; photo code not changed. |
| 2026-12-09 | P0.4a cars and boats out | c139682 | +179, -1,343. Python outside tests 65,587 to 64,636, tests 20,836 to 20,676, README 4,045 to 3,998. Gone: `src/vehicles.py`, its stage, `vehicles.json`, `build_vehicles` and the Vehicles layer, `check_vehicles`, the vehicle texture and `CAR_PAINT` (this base had no RDW colours), the car and hull surfaces and `M_vehicle` atlas in `src/kit_materials.py`, the source, UI controls and README chapter. The whole `vehicles` section is one `RETIRED` line; `_retired_keys` now takes a section. `principal_axes` and `points_in_ring` moved to `src/geo.py` (bicycle parks and parking stall lines use them). Photo code unchanged: it already reads BGT parking bays (`facade_capture._behind_parked_cars`). `grep -rni vehicle` finds only `RETIRED`, its test and a comment in the Unity package (package C). Tests: 824 + 123, 4 skipped, 26 s; 12 went with their code. Offline builds: objects, triangles, materials, `materials.json` and every texture identical; one passing check (`vehicles_present`) fewer. |
| 2026-12-09 | P0.4b survey style, two meshers, preview out | 335289c, 867a3f4 | +752, -7,738. Python outside tests 64,636 to 59,966, tests 20,676 to 18,832, README 3,998 to 3,669. Deleted: `src/roads.py`, `src/ribcage_mesh.py`, `blender/preview.py`, `--preview`; survey parts of `terrain_mesh`, `layered`, `elevation`, `surfaces`, `tunnels`, `validate`, `process`, `pipeline`, UI. Coverage (patch subprocess, so the Blender stage counts) over the four golden builds and the tests: 656 functions unreached by the builds; 98 went (plus `preview.py`), 557 stayed because something else reaches them: street photos (about 245, no token here), the UI server (90), platforms, harbour kit, solar, rails, collision, locks, tunnel floors, outage fallbacks. Into `RETIRED`: `style`, `layered.mesher`, `terrain.feature_edges`, `surfaces.road_geometry`, `road_lift_m`, `kerb_m`, `road_water_clearance_m`, `water_depth_m`. Photo-and-model check pictures, which hung on `--preview`, now have `--photo-checks` (the UI passes it). Then deleted what nothing calls: `facade.generate_masonry_texture`, `http_util.preflight`, `retry_call`, five unused imports in `traffic.py`, and `osm` and `terraces` set twice in the furniture defaults. Tests: 748 + 123, 4 skipped, 25 s; 76 went with their code. Offline builds: objects, triangles, material names, `materials.json` and `blender_summary.json` identical; two passing checks fewer (`terrain_follows_the_layer_outlines`, `water_bed_below_surface`); centrum 100 to 90 s, woonwijk 74 to 67, bedrijven 44 to 40, nieuwbouw 66 to 59. In the modellers' file (not changed): "Fit terrain under roads" needs the `Roads` collection only the survey style made, and a comment names the deleted `src/roads.py`. The Unity package still names the survey style's `Terrain`, `Roads` and `RoadUV` (package C). |
| 2026-12-09 | P0.5 large files split | 592deea, e56691b, 84fdf90 | Pure moves, checked by syntax-tree comparison. `blender/process.py` (4,459) into `blender/scene/` (12 files, largest `structures.py` 740, `ground.py` 736; `main.py` 423 holds the stage order and still builds the material lists and the summary); the `--blender <exe>` path has a test with a stand-in executable (no Blender binary here) and bedrijven built through it identically. `src/validate.py` (1,890) into `src/checks/` (20 files, largest 218, one per subject so each package owns its checks). `tests/test_pipeline.py` (16,207) into 59 files with `tests/helpers.py` (357); over 800: `test_scene_collision.py` 1,079 (one class of 1,066). One command now: `TERREINLAB_OFFLINE=1 .venv/bin/python -m unittest discover -s tests -t .`, 872 run, 4 skipped, 25 s; the test ids are the same set as before. Golden builds after each split: `blender_summary.json` and `validation.json` identical (timing fields aside). Python outside tests +304 (module headers), tests +476. The modellers' `maptile_tools.py` names `process.py` in three comments (not changed); package C's C# names it in nine comments. Two sRGB-to-linear helpers now sit side by side in `blender/scene/materials.py` (for P1.1). |
| 2026-12-09 | P0.6 CI | 29c2c42 | `.github/workflows/tests.yml` from `3596a28`: offline tests with `-W error::DeprecationWarning` on Python 3.13 with NumPy 2 and on Python 3.12 with NumPy 1.26. Run here first in both: 872 run, 4 skipped (NumPy 2) and 7 skipped (NumPy 1, no bpy). Also deleted the unused test helper `cross2d` and two unused test imports. |
| 2026-12-09 | Gate 0 | 8fec891 | `sweet-ride` unchanged since `919f63d` (fetched before the gate). Python outside tests 66,545 to 60,270 (-9.4 %), tests 22,024 to 19,356, README 4,178 to 3,675, C# 5,621 unchanged. Tests 1,010 in four commands, 55 s, to 872 in one command, 25 s; CI green on both NumPy majors. Golden models unchanged in objects, triangles and materials in use throughout Phase 0 (centrum 930 / 271,602 / 69, woonwijk 1,796 / 197,847 / 48, bedrijven 556 / 86,114 / 32, nieuwbouw 686 / 136,687 / 48); one stage (relighting) and five passing checks fewer. Build times: online baseline 360 / 231 / 140 / 141 s; first offline (P0.2) 104 / 73 / 48 / 60 s; at Gate 0 offline 96 / 64 / 38 / 54 s. Slowest stages offline now: scene description 10 to 11 s, terrain and ground layers 6 to 10 s, buildings 11 s in centrum. Baseline boards `work/_review/baseline/`, P0.3 boards `work/_review/p03/`. Still above 800 lines: `ui/index.html` 4,428, `ui/server.py` 2,372, `src/structures.py` 2,372, `pipeline.py` 2,080, and 20 more `src/` modules; the Phase 2 packages shrink the ones they own. |
| 2026-12-09 | P1.1 one material table, one fetcher | 199edcb, fd01138 | `src/materials.py`: 95 rows (59 textured), replacing `PAVINGS`, `TEXTURE_SETS`, `SURFACES`, `WALL_TEXTURES` and the colours spelled in the Blender code; 30 new rows (the 19 of 4.1, the 7 wall photographs in use, 4 atlas rows); every slug and size checked against the catalogue (all as the plan had them; `box_profile_metal_sheet` is red, so `Gevel_Staalplaat` is neutral grey). Colours linear; two paving fields beyond 4.1 (`hue`, `aerial_share`), now in 4.1. `src/polyhaven.py` is the one Poly Haven module (download, colour, OpenGL normal, `_ms` mask, drawn fallback); sizes come from the table, so a run no longer reads the catalogue. `src/textures.py` 336 to 153 (painted era tiles until package B). Atlases: `M_structure`, `M_bridge_brick`, `M_werf_brick`, `M_werfmuur` have rows for package A; `M_fence`, `M_signs`, `M_traffic`, `M_traffic_symbols`, `M_rail`, `M_tree` stay atlases with a reason; `M_facade*` and `M_drawn_wall_*` go with package B. `materials.json` now lists what the evaluated model wears, so the kerb `Beton` has an entry; every material in the four golden models has one or is a photo material. A curb or walkway material not in the table stops the config. Tests 881 run, 5 skipped, 27 s. Golden builds: objects, triangles, materials, `materials.json` entries identical; kit textures renamed after their set (same md5); 6 or 7 painted tiles per area differ by a texel (table size 2.71 m against the catalogue's 2.7100000381). Python outside tests 60,270 to 60,378. Found: `werf._brick` never used its photograph (a swallowed `NameError`); paving normals are written as `.jpg`, which the importer reads as colour (fixed in P1.2). |
| 2026-12-09 | P1.2 review render from `materials.json` | 8de5115 | `tools/review_render.py` dresses every material from `materials.json` and the textures beside the FBX as the importer does: base map times sRGB colour, OpenGL normal map as data, `_ms` mask (metal R, smoothness A) or the entry's values, cutout, back faces culled unless `double_sided`, the first UV map at its own scale. It cannot mirror Unity's lighting, mipmaps or the clamped wrap of `aerial.png` and the roof pages. `blender/scene/review_spots.py` finds six review spots in the Blender stage (the old tool's search, roads now by `maptile_role`); `pipeline.py` reads them into `metadata.json`. The tool reads the model's own spots, or `--spots <metadata.json>`, or replays `--views <views.json>`; `--board` makes the sheet; `--at` and `--street` are gone. All 24 spot values equal the baseline cameras (within 0.8 mm, headings exact). Paving normals now `paving_<name>_normal.png` (every `normal_map` in the four `materials.json` ends in `_normal.png`). Tests 892 run, 5 skipped, 24 s. Golden builds: objects, triangles, materials identical; the spot search adds 3 to 17 s to the Blender stage (woonwijk most, 1,106 tree objects). Python outside tests 60,377 to 60,585. Boards `work/_review/p12/`, same cameras as the baseline: 2 to 8 levels in 255 brighter, from specular strength (the .blend had 0.15, URP's dielectric matches Blender's 0.5): painted windows reflect the sky, photo roofs and the aerial get a sheen at grazing angles. Centrum review spots: `work/_review/p12/centrum_spots_board.jpg`. Not settled without Unity: the FBX goes out forward -Z, up Y; if Unity mirrors X on import the model arrives a half turn from the frame `unity_axis`, `TerreinLabModel`, tree placement and the spots assume. Package C's first screenshot from spot 1 is the check (4.3). |
| 2026-12-09 | P1.3 hooks | 80d71a2, d98760c | Each stage body of package A or B in `pipeline.py` is now one call into `src/stages/ground.py`, `src/stages/structures.py` (A) or `src/stages/buildings.py` (B); every call takes the shared `Run` (`src/stages/__init__.py`, the orchestrator's), reads its inputs off it and sets what it makes on it. Each package's `scene`, `metadata` and `credits` return its blocks of `scene.json`, `metadata.json` and the attribution, written without the pipeline looking inside. Blender: `add_ground`, `add_waterside`, `add_barriers`, `add_guardrails`, `add_railways_and_bridges` (A), `add_buildings` (B), each `(scene, work_dir, out_dir)` and making its own materials. Checks: each `src/checks/` module lists its `CHECKS` with a rank; `run_checks` finds them, so `validation.json` keeps its order and a new check needs no pipeline edit. The atlases A uses (trees, furniture, fences, concrete, rails) moved out of `src/facade.py` into `src/atlases.py`, so A and B share no file. `pipeline.py` 2,085 to 1,131 lines, `blender/scene/main.py` 424 to 297. Python outside tests 60,585 to 61,217 (+632: plumbing, the four stage modules' headers and the `CHECKS` lists of 19 modules). Tests 893 run, 5 skipped, 23 s. Golden builds: model counts, `blender_summary.json` (timing aside), `validation.json`, `scene.json`, `materials.json`, `metadata.json` (timing aside), the attribution and every texture (md5) identical; a full dump of each `.blend` identical. Still to know for the packages: `blender/scene/ground.py` is at 797 lines and `structures.py` at 787 (A splits before adding); no golden area has rail track or a Mapillary token, so the railway, platform and photo hooks ran only in unit tests. |
| 2026-12-09 | Gate 1 | this commit | `sweet-ride` unchanged since `919f63d` (fetched before the gate). Section 4 against the code: 4.1 matches (`src/materials.py`, `src/polyhaven.py`, `test_every_material_the_code_names_is_in_the_table`), 4.2 is `sweet-ride`'s UVs unchanged, 4.3 matches (`trees.json` kept, `vehicles.json` gone, `review_spots` in `metadata.json`); 4.4 does not yet: `package.json` says Unity 2021.3, which package C changes on the owner's machine. Golden models through Phase 1 unchanged in objects, triangles and materials (centrum 930 / 271,602 / 69, woonwijk 1,796 / 197,847 / 48, bedrijven 556 / 86,114 / 32, nieuwbouw 686 / 136,687 / 48). Offline build seconds 97 / 72 / 36 / 55. Lines: Python outside tests 66,545 at the start, 60,270 at Gate 0, 61,217 now; tests 22,024, 19,356, 19,931; README 4,178, 3,675, 3,689; C# 5,621 throughout. Boards dressed from `materials.json` beside the baseline: `work/_review/gate1/<area>_baseline_vs_dressed.jpg`; same cameras, 2 to 8 levels in 255 brighter from URP's specular. Centrum review spots `work/_review/p12/centrum_spots_board.jpg`. Before-models for the final boards (built at `457353c`, the baseline look): `/home/user/before_models/` (not in git). |
| 2026-12-09 | B1 walls and roofs | 93c48f3 to 12b8313, merged f6309fd; cbe24ed | Worker in worktree `pkg-b`, nine commits; +2,216, -3,454. New `src/facades/` (walls, layouts, materials, openings, roofs, sets; largest 442 lines); deleted `src/textures.py`, `src/wall_atlas.py`; `src/facade.py` 1,193 to 449, `src/buildings.py` 1,779 to 1,583, `src/facade_layout.py` 1,402 to 1,181. Every wall wears a `Gevel_*` row by kind first (sheds and halls steel, technical smooth concrete, outbuildings a new `Gevel_Hout`), else by era and the layout's material, the brick picked by the wall colour's family, tinted in steps of 8 (at most 8 tints a row), UVs in metres. Openings: each rectangle cut out of the wall's own 3DBAG triangles (constrained Delaunay per triangle; a full quad grid had put centrum's walls at 1,049,178 triangles, the cut at 138,730), no vertex added to a wall's outline except where a door meets the base; until B2 each cell wears a painting from one small atlas `M_facade_openings`. Pitched roofs (over 10°, at least 8 m²) wear `Dak_*` by the 8 cm photo: a warm pixel share of 0.25 or more is pantiles (the median failed: sunlit and shaded red clay average to grey), pale before 1940 slates, else dark tiles; industrial corrugated steel; thatch never fired. Flat roofs keep the photo. `buildings.is_slender` (footprint at most 100 m², at least 15 m and 8 × √footprint tall, from 1940) makes a turbine closed; the Hazeldonk turbine `0879100000024198` lies outside `golden/bedrijven` (RD 109,470 / 389,193), so it shows in Phase 3; a test holds it. 19 `facade.*` keys into `RETIRED` (worker's own commit in `src/config.py`); `cbe24ed` (orchestrator) takes them out of the UI and renames the hook `drawn_walls` to `passage_lining`. Brick sizes `brick_wall_001` and `_003` corrected from the catalogue's 3 and 4 m to 1.0 and 1.05 m, counted from their courses. Tests 893 to 836, 26 s; about 70 went with the era tiles and drawn walls, 17 added. Lines: Python outside tests 61,217 to 60,764 (60,791 at the worker, 27 more out of the UI), tests 19,931 to 19,076. Offline builds, rebuilt by the orchestrator to the same counts (objects / triangles / materials, building triangles): centrum 930 / 333,355 / 73, 103,702 to 165,455; woonwijk 1,796 / 229,795 / 53, 51,641 to 83,589; bedrijven 556 / 89,926 / 37, 1,562 to 5,374; nieuwbouw 686 / 191,987 / 47, 24,025 to 79,325; seconds 86 / 69 / 37 / 51. Centrum still fails only `decks_above_the_ground_they_cross`. Pictures `work/_review/b1/`: brick at true scale and sharp, pitched roofs on tiles, woonwijk's white bands gone, sheds in steel. Worse than Gate 1: shop fronts are near-black panels (centrum `spot_4`, `spot_6`); a woonwijk wing lost two storeys of windows (`street_2`); the 1450 tower wears a grid of arched windows; slates shine at grazing angles. These go to B2 with the opening geometry. The README still describes the era tiles and the retired keys; B2 rewrites those chapters. |
| 2026-12-09 | Package A ground and structures | 4324a25 to 1c2b7a0, merged 863336c | Worker in worktree `pkg-a`, ten commits from `d3a95f4`; +1,321, -828 over 19 files. Every BGT value in the golden areas now maps to a table row; none to the aerial. Unpaved yards (`onbegroeid erf`, 15,001 / 48,097 / 18,148 / 15,690 m² in centrum / woonwijk / bedrijven / nieuwbouw) wear a new `Erf` row (`large_floor_tiles_02`, 3.0 m, grey garden tiles; the winter aerial reads 8 to 10 % of yard pixels green, so it cannot tell lawn from paving), unpaved ground `Aarde` or `Zand`, woodland `Bosgrond`, planting `Beplanting`, banks grass; `Aarde`, `Bosgrond`, `Zand`, `Beplanting` take the photographed-paving path with a hue. Structures and werven on table rows; the drawn concrete and brick atlases deleted from `src/atlases.py`; werf cellar doors and windows are geometry (new row `Kelderraam`). The curb generator wrote its own UVs on kerbed walkways and smeared their tiles; walkways now keep their paving UVs (a test in real bpy). The decks check now compares with the survey where AHN saw the ground and with the built ground under its gaps (AHN has no return under a canal bridge; the grid filled a 5.2 m ridge under a 4.71 m deck): centrum FAIL 96.2 % to PASS 98.8 %, so centrum exits 0 for the first time. Split by subject: Blender `ground.py` 797 to 571 with `waterside.py` and `ground_summary.py`, `structures.py` 787 to 653; BGT word tables out of `src/layered.py` (1,204 to 1,140) into `src/ground_words.py`; `src/surfaces.py` 977 to 961. Tests 893 to 901 on its branch; 844 after merging onto B1, 26 s. Lines on the merged head: Python outside tests 60,977, tests 19,356. Ground triangles (terrain and cutout), base to after: centrum 65,093 to 68,296, woonwijk 70,745 to 73,661, bedrijven 38,669 to 37,698, nieuwbouw 65,433 to 70,059; aerial triangles 17,239 to 16,064, 10,530 to 5,923, 8,325 to 4,905, 10,658 to 5,756. Ground left on the aerial outside buildings and water: 511 / 4 / 2,303 / 212 m² (bedrijven: one 2,289 m² patch no BGT layer covers). Merged head with B1, rebuilt by the orchestrator offline (objects / triangles / materials, seconds): centrum 930 / 337,088 / 77, 92; woonwijk 1,796 / 232,689 / 58, 73; bedrijven 556 / 88,863 / 40, 39; nieuwbouw 686 / 196,536 / 51, 55; every check passes in all four. Each count is B1's plus package A's change, triangle for triangle. Pictures `work/_review/pkg-a/` (`<area>_p12_vs_pkg-a.jpg` beside Gate 1): no road, walkway, yard or named ground on the aerial at eye level; finish line met. Still wrong: passage lining photographed concrete at 2.8 times its scale (package B's `concrete_uvs` tiles at 6 m, the `M_structure` set covers 2.16 m; to B3); industrial yards in bedrijven wear garden tiles; nieuwbouw construction ground pale and uniform; werf cellar fronts flat panels 3 cm proud, no reveal; at bridge B1052's east end the deck sits 0.55 to 0.8 m under the street the survey reads (`fill_approaches`), and a grey wedge of ground stands in the canal there (on the base too). |
| 2026-12-09 | B2 openings | 7843465 to 48569c1, merged 729d23f | Worker in worktree `pkg-b`, six commits from `b7fa40b`; +1,309, -427 over 15 files. New `src/facades/reveals.py` (214) and `src/checks/facades.py` (85); `walls.py` 678 lines. Each opening is cut from the wall's own 3DBAG triangles as in B1, after a fit test: the rectangle must lie whole on one plane of its wall and 2 cm inside the outline (a head under a gable slope may come down by a third, a sill up by a third, a door may stand on raised ground up to 1 m); what does not fit stays wall, so no opening touches a roof edge. The opening's cells move back by the reveal depth (Appendix B: windows 0.10 / 0.08 / 0.12 m by era, door 0.15, shop glass 0.15, shop door 0.20, roller door 0.05) and become an opaque panel, joined to the wall by four reveal quads that share every point; reveals face into the opening. Panels keep the painted `M_facade_openings` (11 % of centrum's building triangles) until B3; the sign board wears a new row `Pui_Bord`. Shop fronts are glass in bays between brick piers over a 0.45 m stall riser, a door through the glass, a sign board across; `doors.py` now adds a door only where the layout has none. Door rule: a house (house or apartment, or BAG woonfunctie) gets a door on each street wall at least 3.5 m wide that faces the street; a street wall is an exposed ground wall of at least 1.5 by 2.2 m from which a look at eye height (square on or 35° aside) reaches an OSM highway within 30 m before any wall. New checks: `openings_on_open_walls` (error, per opening: none on a face that is not exposed or that meets a wall within 1 m) and `doors_on_houses_with_a_street_side` (warning below 95 %). Doors on houses with a street side: centrum 176/176, woonwijk 392/392, bedrijven 1/1, nieuwbouw 123/124; openings on blind walls 0 everywhere. Openings built 12,843 / 4,998 / 406 / 6,772; exposed walls of at least 1.5 by 2.5 m of kinds meant to have openings without one 1,242 to 598, 260 to 14, 3 to 4, 92 to 26. B1 defects: shop fronts read as shop fronts (the bars on `spot_6` were two paintings flickering, now kept 0.1 m apart); woonwijk `street_2` wing lost its windows to a 2.1 m minimum face width, now one window up a 1.5 to 2.1 m face; centrum `spot_2` walls narrow or blind by rule, the yellow monument laid out by storeys; the 1450 tower gets a door, slits and belfry openings; nieuwbouw shop strips stood 2.9 m low over car parks, now start at the street; bedrijven pink was halves rounded to even (now up) plus a dark brick stretched pale. Tests 845 run, 5 skipped at the worker; merged 853 run, 5 skipped, 22 s, also with `-W error::DeprecationWarning`. Python outside tests 60,977 to 61,749, tests 19,356 to 19,605, README 3,689 to 3,548. Merged offline builds (objects / triangles / materials, seconds), every check passing in all four: centrum 930 / 519,978 / 81, 106 s; woonwijk 1,796 / 291,877 / 61, 78 s; bedrijven 556 / 92,463 / 40, 37 s; nieuwbouw 686 / 267,316 / 53, 59 s; each equals B2's count plus package A's change. Building triangles at the worker: centrum 165,455 to 348,345 (heaviest 8,883), woonwijk 83,589 to 142,777, bedrijven 5,374 to 8,974, nieuwbouw 79,325 to 150,105 (heaviest 20,005). Pictures in `work/_review/b2/`, with `*_b1_vs_b2.jpg` beside B1. A critic (Sonnet, pictures and 6.3 only) listed 21 items; its ground items come from B2's base, which lacks package A. Handed to B3: slates shine silver-white at grazing sun; painted plaster reads as a blurred photo (woonwijk `spot_3`); shop glass a flat brown pane, nieuwbouw windows foggy or blank; doors flat slabs, and `doors.py` doors proud boxes, a house door on a garden shed; pantiles large next to the brick; passage lining 2.8 times too large; bare gable ends; 224 centrum church faces without openings. Rule 5 broken once: `src/facade_layout.py` grew 1,181 to 1,193 (1,400 at `sweet-ride`); B3 brings it under 1,181. Collision: `Pand_*` is its own collider and now holds the reveals, so B3 builds a plain-shell `Collision_Buildings`. |
| 2026-12-10 | B3 parts; package B done | a9d7d00 to f6dc8a8, merged dfb0690; this commit | Worker in worktree `pkg-b`, nine commits from `e1aba46`; +1,499, -1,043 over 25 files. New `src/facades/parts.py` (489) and `edges.py` (253); deleted `src/facades/openings.py` and `M_facade_openings`, the door boxes with the `Doors`, `SteelDoors` and `DoorFrames` objects, the unused era ground styles of `src/facade.py` (449 to 345), the rows `Gevel_Baksteen_Groot`, `Gevel_Stuc_Geverfd`, `Gevel_Betonblokken`. Rule 5: `src/facade_layout.py` 1,193 to 1,179, `src/buildings.py` 1,583 to 1,559, `src/doors.py` 296 to 99 (it now only decides which door a building has; every door is an opening). Parts are boxes in their opening's frame, faces against wall, glass or reveal left out, merged into `Pand_*`: frames by era (0.05 to 0.08 m), bars (a cross before 1920, a top-light row 1920 to 1945, a mullion after that where a pane is wider than 1.6 m), stone sills, panelled, glazed, steel or boarded door leaves by kind, fanlights, steps where the door stands 6 cm to 1 m over the street, shop piers, stall risers and sign boards with a cornice, roller-door guides and coil box, zinc gutters under eaves over exposed walls (58 % of centrum's eave length), trims on flat roof edges, plinths 0.3 to 0.5 m by era over the ground in front. Glass is the opaque row `Glas`; new rows `Kozijn`, `Deur`, `Staaldeur`, `Dorpel`, `Roldeur`, `Goot_Zink`, `Daktrim`, `Plint`. `Gevel_Stuc` now `white_stucco` at 2.0 m (fetched once online), `Dak_Leien` roughness 0.5 to 0.78. Gable ends laid out to their shoulders with attic windows (windows the walls could not hold 887 to 645 centrum, 310 to 92 woonwijk, 82 to 34 nieuwbouw); a church face of 2.6 m or more gets a lancet (blank church faces 224 to 173). Passage lining at the tile of `M_structure`. Orchestrator file: `src/config.py`, two `RETIRED` reasons reworded (22651ee, accepted). Section 4.1 of this plan brought in line with the table. Tests 859 run, 5 skipped, 30 s, also with `-W error::DeprecationWarning`. Python outside tests 61,749 to 61,964, tests 19,605 to 19,854, README 3,548 to 3,540. Merged offline builds (objects / triangles / materials, seconds; the machine is about 30 % slower since a container restart, stages B3 did not touch included), every check passing: centrum 927 / 1,038,882 / 93, 157 s; woonwijk 1,793 / 517,541 / 71, 103 s; bedrijven 554 / 103,273 / 47, 51 s; nieuwbouw 683 / 475,400 / 63, 84 s; equal to the worker's. Building triangles 348,345 to 867,249 / 142,777 to 368,441 / 8,974 to 19,784 / 150,105 to 358,189; parts in centrum 511,998 (frames 185,728, bars 109,458, sills 88,250, plinths 30,856, fascias 28,000, piers 18,236, risers 16,960, leaves 15,704, trims 15,384, gutters 3,190, steps 232). Heaviest building centrum 21,965, nieuwbouw 47,765. Centrum FBX 35 to 61 MB. **Package B finish line:** tests on made-up walls (storeys, bays, blind walls, closed walls, outward normals, each part on its opening) yes; doors on houses with a street side 176/176, 392/392, 1/1, 123/124 (99.2 %); openings on blind walls 0 of 13,225 / 5,369 / 408 / 6,864; every building face a table or photo material (no model names `M_facade_openings`); centrum buildings 867,249 triangles, under 1.5 million; collision the plain shell (`Collision_Buildings` 68,714 triangles in centrum with `export.collision` on, `Pand_*` out of `reused_colliders`; barriers 4,524 and trees 7,308 unchanged). Pictures `work/_review/b3/`. A critic (Sonnet, pictures and 6.3 only) called lines 2 and 6 met, 4 mostly, 1, 3, 5 and 7 not met; checked against the full pictures, its door, party-wall and broken-geometry items do not hold (the centrum "recess without a door" is a passage, the woonwijk cream house is whole and its windows sit on exposed walls; the checks give the numbers above), and its photo-ground items are package A's (nieuwbouw construction ground is sand, bedrijven has a fold in the ground at a shed's foot). Still wrong, for Phase 3: slates still pale at grazing sun; the passage lining reads mustard; shop and large windows near-black in shade; the plinth notches under a low window on raised ground; a small woonwijk outbuilding (behind `spot_2`) carries small windows; 334 of 456 centrum gable ends bare over their shoulders; one nieuwbouw house (0344100000149939) without a door. `facade_layout` no longer reads glass colour from photos; untested without a Mapillary token. |
| 2026-12-10 | Phase 2 end: before and after boards | this commit | `sweet-ride` unchanged since `919f63d` (fetched). Packages A and B merged on `claude/plan-v2-orchestrator` with their finish lines met (entries above); package C waits for the owner's machine. Boards in `map_pipeline/work/_review/final/`, "Before (sweet-ride)" beside "After (plan v2, Phase 2)": `<area>_street.jpg` (street_1 to 3, facade_1 to 3) and `<area>_above.jpg` (drone, overview) for the four golden areas, from the baseline pictures and B3's at the same cameras; `centrum_spots.jpg` and `woonwijk_spots.jpg`, the before models (`457353c`) rendered with their own review tool at B3's spot cameras (about 90 s a view), cameras checked. Whole run against Gate 0's models (objects / triangles / materials): centrum 930 / 271,602 / 69 to 927 / 1,038,882 / 93; woonwijk 1,796 / 197,847 / 48 to 1,793 / 517,541 / 71; bedrijven 556 / 86,114 / 32 to 554 / 103,273 / 47; nieuwbouw 686 / 136,687 / 48 to 683 / 475,400 / 63. Python outside tests 66,545 (P0.1) to 61,964, under the 66,159 target; tests 22,024 to 19,854; README 4,178 to 3,540 (target under 1,500 in Phase 3). Phase 2 critics ran on Sonnet, as were these boards (owner's decision of 2026-12-09). |

---

## Appendix A. Golden areas

400 m squares, RD (EPSG:28992). Configs in commit `63790ca`, as
`map_pipeline/golden/<name>.json`. Contents counted on 2026-12-08 at
`45467c9`.

| Config | xmin ymin xmax ymax | What it holds |
|---|---|---|
| `centrum` | 136500 455700 136900 456100 | Utrecht centre: 619 buildings, 294 shops, 155 houses, 86 monumental; canal; clinker streets; the Dom tower and church |
| `woonwijk` | 193300 445300 193700 445700 | Arnhem Bronbeek: 397 buildings, 390 houses, mostly 1900 to 1944 |
| `bedrijven` | 109950 389000 110350 389400 | Hazeldonk: 25 buildings, offices and sheds, motorway, water |
| `nieuwbouw` | 133300 456100 133700 456500 | Leidsche Rijn, Utrecht: buildings after 2000, apartment blocks |
| `station` | 135830 455680 136230 456080 | Utrecht Centraal, west side: 7.8 km of train and fast-tram track, 13 decks, 9 track beds on a deck, 87 paths and lanes under a deck, 15 stairs under a building. Counted on 2026-12-15 by the plan. Its underpass is the test clip in `map_pipeline/tests/data/station_underpass.json.gz` |

## Appendix B. Facade values where nothing was measured

Used only where the layout from `facade_layout` has no value. Measured
values from the photos win.

| Era | Storey (m) | Bay (m) | Window w by h (m) | Sill (m) | Reveal (m) | Frames |
|---|---|---|---|---|---|---|
| before 1920 | 3.4 ground, 3.0 above | 1.6 | 1.05 by 2.0 | 0.7 | 0.10 | white, mullion and transom |
| 1920 to 1945 | 3.0 | 2.2 | 1.3 by 1.7 | 0.8 | 0.10 | white, top light row |
| 1945 to 1975 | 2.8 | 3.0 | 2.0 by 1.5 | 0.85 | 0.08 | white |
| 1975 to 2000 | 2.7 | 2.7 | 1.8 by 1.5 | 0.85 | 0.08 | wood or white |
| after 2000 | 3.0 | 3.0 | 1.8 by 2.3 | 0.1 | 0.12 | anthracite, one pane |
| industrial | 5.0 | none | roller door 4.0 by 4.2 | | 0.05 | anthracite |

Shop ground storey: 3.8 m, glazing between piers of 0.45 m, plinth 0.4 m,
fascia 0.5 m. Office: window band 1.6 m high on a 1.8 m module.
