# Assets for the Unity result, version 2

Companion to `docs/PLAN.md` version 2, for branch `claude/sweet-ride-cunlqm`.
What the Unity scene needs from outside the pipeline, and what the pipeline
supplies itself.

Decided by the owner: no cars, no boats, no skies. The owner supplies the
trees. Unity 6000.7 with URP.

## 1. Supplied without you

| What | Where it comes from |
|---|---|
| Paving, wall, roof, ground and kit materials | Poly Haven CC0 sets, fetched by the pipeline, written beside the FBX with `materials.json`; the importer makes URP Lit materials of them |
| Windows, doors, shop fronts, roller doors, sills, gutters, plinths | Pipeline geometry (plan, package B) |
| Street furniture, signs, lights, markings, bicycles, guardrails, solar panels, wind turbines | Pipeline geometry with kit materials, as on `sweet-ride` |
| Kerbs | The modellers' curb generator |
| Grass and groundcover | Megascans plants through *Scatter plants*, where the project has them |

## 2. Trees

The asset that matters most at eye level. An area holds 2,700 to 10,700.

| Per square kilometre | Utrecht centre | Hazeldonk | Bronbeek |
|---|---|---|---|
| Trees | 2,708 | 3,038 | 10,697 |
| Median height | 8.5 m | 8.9 m | 11.3 m |
| Tallest | 33 m | 30 m | 30 m |

**How they get in.** *Tools → TerreinLab → Place trees* reads `trees.json`
and picks a species per tree from the palette
(`Assets/TerreinLab/TreePalette.asset`). Each palette rule names a setting,
a height range and a crown shape, and the species to choose from. A species
is found by its asset name. Today that must be a SpeedTree `.st` asset;
package C of the plan lets it be a prefab too.

The setting per tree, from the ground around it:

| Setting | When |
|---|---|
| `water` | water within 6 m |
| `forest` | five or more other trees within 8 m, on green or unpaved ground |
| `park` | on green ground |
| `yard` | ground the BGT does not map, mostly back gardens |
| `street` | everything else |

**What to supply** so every rule has something to pick:

- Street: two or three deciduous species of the linde, plataan and esdoorn kind, small (under 8 m), medium (8 to 14 m) and large (14 to 22 m).
- Park and yard: the street set plus eik, beuk and berk, and one tree above 22 m.
- Water: wilg, populier or els.
- Forest: eik and beuk, plus one or two conifers (grove den).

Each tree is scaled to its measured height and stretched toward its measured
crown by up to a quarter, so one model per species and size is enough.

**Each tree:**

- Pivot at the foot of the trunk, metres, Y up.
- URP materials (SpeedTree assets: reimport them with URP active).
- LODs down to a billboard or impostor: 10,000 trees in view are decided by the far LODs.
- Leaves as alpha-clipped cards, summer foliage, GPU instancing on.
- Triangles at full detail: about 6,000 for small, 12,000 for medium, 20,000 for large.
- Wind needs a `WindZone`; *Place trees* adds one.

When the trees are in, the palette names them, and a run of *Place trees*
on a golden area shows the result.

## 3. Later

None of this is needed for the first Unity result.

| What | Note |
|---|---|
| Street furniture as prefabs | The pipeline draws it with kit materials. Prefabs in Dutch shapes (lamppost, bollard, bench, bin) would replace the most seen pieces. |
| Landmarks | Buildings carry a `landmark` property (TOP10NL type) and `bag_id`; a hand-made model can replace them, for example the Dom tower `0344100000039864` and the Dom church `0344100000005581`. |
| Water and glass | One shader each, if the stock URP look falls short. |
