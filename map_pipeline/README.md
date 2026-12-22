<picture>
  <source media="(prefers-color-scheme: dark)" srcset="ui/logo-dark.svg">
  <img src="ui/logo-light.svg" alt="TerreinLab, van locatie naar 3D-demo" width="330">
</picture>

# TerreinLab

*Van locatie naar 3D-demo.* An internal tool for scouting a location and
working it out as a demo: pick a square of the Netherlands and it builds the
ground, the buildings and the street detail there from the open data, as a 3D
model (3DBAG + AHN + PDOK aerial → Blender and Unity).

Takes a bounding box in the Netherlands and bakes a textured 3D model you edit
in Blender and import into Unity. Everything runs locally and the result needs
no network at runtime.

```
output/<area_name>/
├── model.blend      the model for editing: one collection per layer, one object
│                    per building and tree, the ground in a few objects
├── model.fbx        the same model for Unity: terrain, roads, rails, bridges,
│                    tunnels, water, buildings, trees, furniture, traffic
│                    signs
├── maptile_tools.py Blender add-on: put things back on the ground, find
│                    problems in the mesh, re-export
├── aerial.png       aerial ortho of the same area
├── roofs_00.png …   the roofs from the same ortho at a finer resolution, packed
│                    per building into one or a few pages (see Roofs below)
├── metadata.json    bbox, origin offset, CRS, source versions
├── trees.json       tree positions and heights, for spawning Unity prefabs
├── signs.json       every traffic sign: code, value, plates, facing
├── traffic.json     the traffic lights and the crossings, for prefabs and
│                    for traffic logic
├── waterworks.json  every bridge over water with its clearance, and the locks
│                    and weirs
├── landcover.png    surface class per pixel, registered to the same bbox
├── landcover.json   what the class values mean
├── facade*.png      generated facade textures, referenced by the FBX
├── tree.png         bark and foliage atlas
├── furniture.png    materials and colours atlas for street furniture
├── signs.png        every sign face and plate the area needs, cut out
├── traffic.png      road paint, symbols and signal lamps
├── kit_*.png        steel, paint, timber, stone and more for the street
│                    furniture: colour, *_normal and *_ms (metal and
│                    smoothness) per surface
├── materials.json   what every material is meant to be -- maps, tint, metal,
│                    smoothness, cut-outs -- which the FBX cannot carry
├── rail.png         ballast with sleepers, and rail steel
├── structure.png    concrete for decks, piers, tunnel walls and passages
└── ATTRIBUTION.txt  source credits
```

The pipeline stops there: no Unity scene and no WebGL build. A Unity package
in `unity/` sets up the import; see [Importing into Unity](#importing-into-unity).
To look round a model without opening Blender or Unity, the UI opens it in 3D
in the browser; see [The 3D view](#the-3d-view).

**The ground** is built the way our 3D modellers build an area by hand: a
terrain of quads whose edge loops follow the roads, verges and ditches, with
every road, walkway and lawn an object of its own in it, named and grouped as
in their files, and kerbs made by their curb generator so they stay editable.
See [The ground](#the-ground).

## Running it

There is a small web UI, and there is the command line. They do the same thing:
the UI writes a config file and shells out to `pipeline.py`, so it cannot drift
away from the CLI.

### Without a terminal

Colleagues who would rather not open a terminal can double-click a launcher in
this folder:

| | |
| --- | --- |
| Windows | **Start TerreinLab.bat** |
| macOS | **Start TerreinLab.command** |
| Linux | **start-terreinlab.sh** |

It creates a private Python environment beside itself, installs what is
missing, starts the UI and opens the browser. Nothing is typed and nothing is
installed system-wide; deleting the `.venv` folder undoes it completely.

It keeps a copy of the `requirements.txt` it last installed, and runs pip again
whenever the two differ, so an update that adds a package installs it on the
next start. A pipeline run checks the same list before it does anything else,
and stops with the exact command to fix it if a package is missing.

**The first run downloads about a gigabyte and takes several minutes.** 880 MB
of that is Blender 5, which ships as a Python library here so nobody has to
install Blender separately. Every run after that opens the page in seconds.

**It needs CPython 3.13, and only 3.13.** The model is built with Blender 5,
and Blender publishes its Python library for one Python at a time: from
Blender 5.1 that is 3.13. On anything else pip installs the other dependencies
happily and the run then fails minutes later at the Blender stage, with nothing
that points at the version, so the launchers check first.

**On Windows the launcher installs it for you.** When it finds no Python 3.13 it
asks, and on *Y* downloads the official 3.13.17 installer from python.org (30 MB),
checks it against the SHA-256 pinned in the `.bat`, and installs it for your
Windows user only: no administrator rights, nothing added to PATH, any other
Python left alone. It lands in `%LOCALAPPDATA%\Programs\Python\Python313`,
where the launcher looks for it next time. On *N*, or if anything fails, it
opens the download page instead. 3.13.17 is the newest 3.13 release python.org
built a Windows installer for. The macOS and Linux launchers still point you at
`brew install python@3.13` or your package manager, which need your password.

**An environment from before Blender 5 is rebuilt.** One made on Python 3.11
holds Blender 4.2, which pip cannot replace there, so each launcher checks the
environment's Python and makes it again when it is not 3.13 — one more long
first start. Intel Macs get no Blender 5 Python library at all: there, install
the Blender application, which the pipeline finds by itself.

On macOS the first double-click is blocked by Gatekeeper because the file came
from the internet: right-click it, choose **Open**, and confirm once.

**The lightest option of all is not to install it on their machines.** The UI is
a web page, so one person can run the launcher and share the address — start it
with `--host 0.0.0.0` and colleagues open `http://<your-machine>:8765`. Only do
that on a network you trust: there is no login, and anyone who can reach the
page can start runs and read the output folder.

### The UI

```bash
pip install -r requirements.txt
python ui/server.py --open
```

Open <http://127.0.0.1:8765>. The page is in Dutch and has three views.

- **Modellen** (the start page) shows every area built so far as a card with
  its aerial photo, detail, size, date and check result. **In 3D**, or a
  click on the picture, opens the model in the browser (see
  [The 3D view](#the-3d-view)); **Bekijken** opens
  the check results, the street photo checks and the download links;
  **Opnieuw bouwen** opens the map with that area's square, name, detail and
  collision setting filled in, and **Verwijderen** deletes the model and its
  intermediates after asking. **Alles downloaden als zip** in the dialog packs
  `output/<area>/` into one file. A build that is running shows on top as a
  card with a progress bar, the log and a stop button, also after a page
  reload, as the page asks the server which runs are going (`/api/jobs`).
- **Nieuw gebied** opens the map full screen: a search field top left, the
  layers drawer on the right, and a build bar along the bottom with name,
  width, detail, the time estimate and **Model bouwen**. Click the map to
  move the square, drag to pan, scroll to zoom. The defaults are the ones to
  use. Building takes you back to Modellen, where the run card follows it.

**Builds queue.** One model is built at a time, as two Blender runs side by side
only slow each other down. While one runs, the button reads **In de wachtrij
zetten** and the next area waits under **Wachtrij** on Modellen, where **Uit de
wachtrij** takes it off again. The queue lives on disk: every run keeps its
settings and log in `work/<area>/run.json` and `run.log`, so a server that is
stopped and started again picks the waiting runs back up. Stopping the server,
with Ctrl+C or a plain `kill`, stops the run that is building, Blender
included, and the next server shows it as *onderbroken*, with **Opnieuw
starten** to build it again from its own settings. The stop button on a run
card stops Blender too, so the next run in the queue has the machine to
itself.

The page uses the Virtuele Brigade colours. It names Rijksoverheid Sans in its
font stack but does not ship the font; without it the browser's sans-serif is
used.

Water is cut into the ground and covered by a flat water object, and harbours
get quay faces, jetties, cranes and containers.

The page is written for someone who has never opened a GIS or a 3D package.
**Detail is one choice, not a panel of sliders**: Draft, Standard or High (see
[Resolution and quality](#resolution-and-quality)). Under it the page prints
what that means in words — *"cars and pavements read in the photo"* — and the
numbers it stands for: photo resolution, ground grid spacing, wall texture
size. There used to be a dozen sliders here — ground triangle budget, feature
straightening, contour spacing, road face size and more — and every one of them
was a way to make the model worse that a newcomer had to learn to leave alone.
They are gone; a config file that still sets one loads and says what replaced
it. The **?** button opens *Wat je krijgt, en hoe je het opent*, which names the
output files, gives the steps for Blender and Unity and has the Unity importer
package to download (see [Importing into Unity](#importing-into-unity)).

The layers drawer lists every optional dataset with a switch and a live status
light, so you pick what goes in and see what is answering right now. Terrain,
aerial imagery and buildings are always in — without them there is no model —
so the drawer only says so; if one of those is down the build button is
disabled with the reason given. An optional source that is down
is only a warning: untick it and the run proceeds without it.

`src/sources.py` is the single registry behind this. The pipeline reads it to
check the services a run needs before it starts, and the UI reads it to draw the
panel, so the two cannot drift apart. Sources sharing a host — the four BGT
layers do — are probed once rather than four times, so one outage reads as one
failure.

The Build button carries a time estimate that updates as you change settings,
and hovering it breaks the figure down by stage. A progress bar then follows the
run stage by stage — the pipeline already announces every stage as
`Step N/M`, so progress needs no extra protocol between the two.

Treat the estimate as a rough figure. It comes from a cost model calibrated on
measured runs over Utrecht, within about 15% there, but the largest term is the
3DBAG fetch and that varies with how busy their servers are. Every run records
what it actually cost to `work/<area>/timings.json`, and the estimate rescales
itself from those, so it converges on the machine it is running on rather than
the one it was calibrated on. Failed and partial runs are left out of that.

Rough costs for a 1 km² area, by the estimate's own model: Draft about 5
minutes, Standard about 6, High about 10.

The map works directly in RD New, so the square you position *is* the bbox that
gets built — no reprojection anywhere in the page. It is plain HTML with no
JavaScript dependencies, and the server is standard library only. The 3D view
is `ui/viewer.js`, WebGL2 written for this page, without a library either.

Tiles come straight from PDOK. If the browser cannot reach it — behind a
corporate proxy, or on a machine where only the pipeline process has network —
the page detects that at startup and routes tiles through the local server
instead.

### Street photos in the UI

Tick **Straatfoto's** under Lagen and the map shows where Mapillary has photos
in the square, light dots for 360 photos, with the count beside the layer.
Under it, **Ook als textuur op de gevels** lets Mapillary's photos become wall
textures as well as measurements; leave it off unless the model may be shared
under CC BY-SA (see [Street photos](#street-photos)).

**Eigen foto's** holds your own photos of the area, kept under
`photos/<name>/` on the machine running the UI and used by every build with
that name. Add them with **Foto's toevoegen** or drop them on the map. Each
shows where it stands: whether its position came from the photo or from you,
whether its heading is known, and what is missing. A photo the phone placed
and turned needs nothing more. For the rest:

- **Plaatsen**: click on the map where the photo was taken, then where the
  camera looked. The photo's marker shows its heading as a line.
- **Vastpinnen**: click the four corners of one wall in the photo, top left,
  top right, bottom right, bottom left, then click that wall on the map. Top
  is the wall's own roofline at its two ends. The pin fixes the camera exactly,
  so it suits photos without GPS or with a compass that was off. The whole wall
  has to be in the photo: a long block photographed from close by cannot be
  pinned, its ends are not in the picture.

**Bekijken** on a model built with photos shows a Straatfoto's section: how
many photos there were, how many passed the check, how many walls were read,
how many walls were drawn and from what (as the photos measured them, from
BAG and 3DBAG in the colours the photos read, or from BAG and 3DBAG alone),
then the coverage map and the photo checks. The **Foto's zelf op de gevels
plakken** switch under Mapillary pastes the photos themselves on the walls
they see well (`photos.textures` `all`); off, the walls are drawn.
The checks include `match_*.jpg`: a street photo next to the model rendered
from the same spot, for up to four walls, those wearing a photo first (the UI
passes `--photo-checks`). It is the quickest way to see whether the
model looks like the place. They are rendered with Cycles on the CPU, which
needs no graphics card, at a few seconds each.

### The 3D view

**In 3D** on a model's card, in its dialog or on a finished run opens the model
full screen: the scene as built, with the aerial, the facades and the trees,
under a low sun with shadows. It is for looking at a model without opening
Blender or Unity, and for showing it to someone who has neither.

| | |
| --- | --- |
| Drag | move over the map; the ground under the cursor stays under it |
| Right-drag, or Shift + drag | turn and tilt |
| Scroll | zoom towards the cursor |
| Double-click | fly to that point |
| Click | what it is and where: name, layer, properties, faces, RD and NAP |
| Z, or **Wireframe** | the wireframe on and off; **Quads** or **Triangles** beside it |
| Shift + Z | the wireframe as triangles, the way the FBX and the graphics card see it |
| M, or **Meten** | measure: click two points for the distance, the level distance and the height difference |
| Search field | find an object by name or by a property, a BAG id say, and fly to it |
| **Link** | copy the address of this view, camera included |
| Esc | stop measuring, close the search |
| Touch | one finger moves, two fingers zoom, turn and tilt |
| Keys | arrows move, Shift + arrows turn and tilt, + and − zoom, Home shows the whole area |

**Overzicht** and **Boven** frame the whole area, at an angle or straight from
above with north up, and the compass turns the view back to north. **Lagen**
lists every collection of the `.blend` with a switch: the trees off to see the
street, the buildings off to see the ground. The collision shapes are a layer
too, off at first; switched on they lie over the model in translucent magenta,
so a wall proxy that misses its wall or a barrier without one shows at a
glance. A click on a building gives its
BAG id, construction year and height from 3DBAG; on a tree its height and
whether it came from the BGT register or was found in the height model. Under
the cursor the page reads out RD and NAP all the time, so the view also measures
a model against the map.

**The wireframe is the mesh as Blender shows it.** **Wireframe** draws the
edges of every face over the model, with the textures off and the faces plain grey: quads as quads, n-gons whole, without the
diagonals the export triangulation adds, so the 4 m squares, the rungs across a
road and the rows along a verge can be checked in the browser as in Blender's
edit mode. The lines are dark on the grey faces; the clicked object's are
orange. Far off, where an edge of a few metres shrinks to
a pixel or two, the lines fade, or the whole model would turn black: zoom in
to read them. Switch layers off to look at one alone: the
ground with the buildings and trees off is the layout the modellers asked for.
A click also counts the object's faces and vertices as Blender does, with its
modifiers and before the triangulation: the kerbed walkways of Utrecht centre
are 44,166 quads, 2,504 triangles and 6 n-gons. **Triangles** beside the
switch, or Shift + Z, draws the same mesh as the FBX carries it, every quad cut
in two: the diagonals Unity will see.

**Meten** turns a click into a point: the first click sets one end, the second
the other, and the card gives the straight distance, the distance over the
ground plan and the height difference, in metres to the centimetre, with RD and
NAP of both ends. A third click starts again. The search field top left finds
objects by name or by a text property, so a BAG id taken from the BAG viewer
finds its building, and a click on a result flies there and selects it.

The address carries the model and the camera:
`http://<your-machine>:8765/#3d/utrecht_dom/c=12.4,3.1,-40.2,180.0,0.785,0.611`
opens that model from that spot (the point looked at in the model's own metres,
the distance to it, then turn and tilt in radians), as the page keeps the
address up to date while you look round. **Link** copies it, so a colleague sees the same corner. The
browser's back button leaves the 3D view.

**What it reads.** The Blender stage writes the view as its last step, to
`work/<area>/viewer.glb`: a binary glTF of the scene with every modifier as the
render has it, so the kerbs and the export triangulation are in, as in the FBX.
The objects of a layer are merged per material and per tile, a grid of six by
six over the area, so a thousand buildings are a few hundred draws and the page
skips the tiles outside the view. Street furniture and barriers are
also left out beyond 450 m, where they would be a pixel each. The trees, ten thousand objects sharing a dozen meshes, stay
instances (`EXT_mesh_gpu_instancing`), and normals are bytes
(`KHR_mesh_quantization`). Every vertex carries the number of its object and
the file lists the objects with their custom properties, face counts and
bounds, which is what a click reads back and the search flies to. The wireframe costs a byte per triangle: which of
its three sides are edges of the mesh. The triangulation is render-only and
keeps every vertex and its number, so the edges are read from the scene as the
viewport has it and looked up among the triangles' sides; the page makes the
lines from that the first time it is switched on. The textures are not in the
file: it names them, and the page loads them from `output/<area>/`, so the
aerial is not stored twice. Over a 500 m square of Utrecht centre the file is
17.9 MB for 399,219 triangles and 1,927 objects, written in under three
seconds, and the browser has it on screen in under one.

It lives in `work/` because it is a cache for the page and no part of the
model: `output/<area>/` stays what goes into Unity, and deleting the view
loses nothing.

**When there is none, or it is out of date, the server writes it.** A
`viewer.json` beside the view stamps it with the size and time of the
`model.blend` it shows, and with the layout of the file, which the page and the
server agree on. A model built before there was a 3D view, one whose `work/`
folder was cleared, one edited in Blender and saved since, and one whose view
is of an older layout (from before the wireframe, say) all miss that stamp,
and opening them runs `blender/web_export.py` on the `.blend`
through the same Blender the pipeline uses, one model at a time; the page says
*3D-weergave voorbereiden* meanwhile, about three seconds over that square. So
the next time it opens, the 3D view shows what was saved in Blender. A `.blend`
that Blender cannot open is reported with Blender's own message and tried again
only when asked.

The view needs WebGL2, which every current browser has. A texture larger than
8192 px, an aerial over two kilometres at High detail, is scaled down to fit
the graphics card.

#### Controleplekken and the board

**A place that went wrong once is looked at after every build.** The tests
check each rule alone; the faults that came back (a bridge end left out, a
platform cut off at an underpass, a tunnel mouth in the street) came from rules
meeting in one scene, and were found by flying round the 3D view. A
*controleplek* keeps such a place: the pin in the toolbar saves where the
camera looks, a name, what is wrong there and which layers are off, into
`golden/hotspots/<plaats>.json` (`src/hotspots.py`).

The spots are in RD and NAP, not in a model's own metres, so every build whose
square holds one shows it, whatever it is called and wherever its origin is:
`utrecht-fix-test`, `re-check` and `uuuuu` share the spots of
`golden/hotspots/utrecht.json`. The file is meant to be edited by hand as well:
`hide` lists layers by their collection name (`"Buildings"`) to switch off for
the picture.

**Controlebord** (or `#3d/<area>/bord` as the address) takes a picture from
each spot on the square, in the browser from the view itself, once the photos
and facades are in, and sets it beside the picture of the build before. The
pictures are a cache in `work/_hotspots/<spot>/`, named after the time of the
`model.blend` they show, so "the build before" is the newest picture of an
older model of the same place, under any name. A spot without a picture of
this build gets one when the board opens; *Alles vastleggen* takes them all
again, after a spot's camera or `hide` was changed, for instance. A picture of
the build before that was taken with another camera stays as it was.

### The command line

```bash
pip install -r requirements.txt
python pipeline.py --config config.json
```

With street photos, add `--photo-checks` to also render the model from where a
few of them were taken and put each beside its photo
(`photo_checks/match_*.jpg`). The UI always asks for them.

Under the hood the Python stages write intermediates to `work/<area>/`, then
Blender builds the scene:

```bash
blender --background --python blender/scene/main.py -- --work work/<area> --out output/<area>
```

Blender is located in this order: an explicit `--blender`, then `blender` on
`PATH`, then the places the installers actually put it, then the pip `bpy`
module (`pip install -r requirements.txt`, CPython 3.13) — and among those, a
Blender 5 first: an installed one, else the pip module. An older Blender is used
only when there is nothing newer, and the run says the walkways will have no
kerbs. The Blender found, and its version, are in the log.

**On macOS, Blender is never on `PATH`.** It installs as `Blender.app`, and the
executable lives inside the bundle at `Contents/MacOS/Blender`, so a `PATH`
lookup cannot find it however it was installed — "Blender is installed" and
"`which blender` finds it" are simply different statements there. The search
covers `/Applications` and `~/Applications`, including versioned bundle names,
and the same for `C:\Program Files\Blender Foundation` on Windows. If yours is
somewhere else, pass the bundle itself:

```bash
python pipeline.py --config config.json --blender /Applications/Blender.app
```

Useful flags: `--skip-blender` runs the data stages only, `--verbose` turns on
debug logging, `--skip-reimport-check` drops the FBX round-trip check.
`--offline` rebuilds an area without the network, from what an earlier run
downloaded (every response is kept in `work/<area>/_downloads/`); it stops and
names the file when one is missing.

The tests, one file per module in `tests/`, run from this folder:

```bash
python -m unittest discover -s tests -t .                       # includes live checks against PDOK/3DBAG
TERREINLAB_OFFLINE=1 python -m unittest discover -s tests -t .  # pure logic only
```

**Run the tests against both NumPy majors before trusting a change.** NumPy 2
removed a pile of long-deprecated API, and a pipeline developed on 1.x will
import cleanly and then fail deep inside a run on a machine with 2.x —
`ndarray.ptp()` did exactly that, hours into a large build. Passing on one
major says nothing about the other:

```bash
python -m venv .np2 --system-site-packages
.np2/bin/pip install --upgrade "numpy>=2"
.np2/bin/python -W error::DeprecationWarning -m unittest discover -s tests -t .
```

`-W error::DeprecationWarning` is the part that earns its keep: it catches what
NumPy has scheduled for removal rather than what it has already removed. Two-
dimensional `np.cross` is on that list today.

CI (`.github/workflows/tests.yml`) runs the offline tests on every push: NumPy 2
on Python 3.13, and NumPy 1 on Python 3.12, since NumPy 1 has no wheels for 3.13.

## Configuration

`config.json` carries the interesting bits; everything else has a default in
`src/config.py`.

```json
{
  "name": "demo_area",
  "bbox": { "crs": "EPSG:28992", "xmin": 136000, "ymin": 455000,
            "xmax": 137000, "ymax": 456000 },
  "detail": "standard",
  "export": { "collision": true }
}
```

`detail` is `draft`, `standard` or `high` and fills in the photo resolution,
the ground grid and the wall textures (table below). Anything set explicitly in
the file wins over it, so `"detail": "high", "terrain": {"grid_m": 2.0}` is High
with a 2 m ground.

Settings that no longer exist — the terrain triangulation and road mesher knobs
in particular, `style` with the street-by-street road meshes, the ground's
other meshers, and the cars and boats section — still load: the run logs one
line per retired key or section saying what replaced it, and otherwise ignores
them. `RETIRED` in `src/config.py` is the list.

A `"crs": "EPSG:4326"` bbox is accepted too, with longitude in `xmin`/`xmax` and
latitude in `ymin`/`ymax`. It is converted to RD New once, in `geo.py`, and
everything downstream stays in RD. The bbox is validated as roughly square and
roughly 1 km per side, and warns rather than fails when it is not.

## Resolution and quality

One choice, three levels. Detail is set as ground resolution rather than pixel
count, so a level means the same thing whatever the area size, and the pixel
counts are derived from the box.

| Detail | Aerial | Roofs | Ground grid | Wall and roof textures |
| --- | --- | --- | --- | --- |
| Draft | 50 cm/px | on the aerial | 4 m | 256 px |
| Standard | 25 cm/px | 10 cm/px, up to 48 Mpx | 2 m | 512 px |
| High | 12 cm/px | 8 cm/px, up to 128 Mpx | 1 m | 1024 px |

**Both dials hit a source-data ceiling**, and going past it costs time without
adding information. The aerial layer is an 8 cm ortho, so a 1 km area is fully
resolved at about 12500 px. The AHN DTM is 0.5 m. The pipeline warns instead of
refusing; the UI shows the derived numbers and flags when a setting has gone
past what the data holds.

**The aerial jump from 25 to 12 cm/px is large; from 12 cm to native 8 cm it is
small.** At 25 cm/px cars are blobs. At 12 cm/px you can see individual cars,
kerb lines and bare branches. Native 8 cm adds little over that for double the
file (92 MB against 174 MB for 1 km²). The roofs are the exception to the
column: at Standard and High they have a photo of their own, finer than the
ground's (see [Roofs](#roofs)).

**The ground grid is the survey the ground is fitted to.** How far a grid
strays from every surveyed AHN pixel under it, measured over the Bronbeek
square kilometre:

| Grid | Vertices | Median | 95% | 99% | Pixels off by > 25 cm |
| --- | --- | --- | --- | --- | --- |
| 4 m | 63k | 2.9 cm | 22 cm | 44 cm | 4.1% |
| **2 m** | **251k** | **1.7 cm** | **11 cm** | **23 cm** | **0.8%** |
| 1 m | 1.0M | 1.1 cm | 5.8 cm | 12 cm | 0.2% |

AHN's own vertical accuracy is about 5 cm systematic plus 5 cm stochastic, so
at 2 m the grid gives up little the survey could resolve. 1 m is for a smaller
area or close-up work. The ground itself is coarser (`layered.square_m`, 4 m,
within `layered.tolerance_m` of every grid node); the run reports how far it is
from the survey as `terrain.error_against_survey` in `metadata.json`.

**Unity has its own limits.** Textures over 16384 px cannot be imported at full
size, which a 2 km area at native resolution would exceed. Imported textures
are also capped at 2048 by default, so raise *Max Size* on `aerial.png` or none
of this is visible; the Unity package does that by itself. A terrain over 65k vertices needs a 32-bit index buffer,
which Unity sets automatically.

**The services cap a single response, so large areas are fetched in pieces.**
Both caps are handled automatically and neither limits how big an area you can
build; they only decide how many requests it takes.

| Service | Cap per request | What that is on the ground |
| --- | --- | --- |
| Aerial WMS | 2500 px | requested in ≤2000 px tiles |
| AHN WCS | 4000 px | 2000 m at the 0.5 m AHN |

The AHN limit is not in its capabilities document — it can only be learned by
being refused — so it is a constant here, verified as inclusive: 4000 px is
answered and 4001 is not. A 3 km area needs 6000 px and arrives as 2×2 tiles.
Tiles are split in pixel space rather than in metres, which is what makes them
join exactly: the service honours requested bounds to the millimetre and
returns `span / resolution` pixels, so a boundary at an arbitrary coordinate
would land mid-pixel and each side would round it differently. Measured across
the join on a 3 km area, the height difference between neighbouring cells is
*smaller* than between ordinary neighbouring cells nearby, so there is no seam.

Other knobs worth knowing:

| Key | Default | What it does |
| --- | --- | --- |
| `facade.photo_textures` | `true` | Photographed CC0 walls and roof tiles from Poly Haven, downloaded once and cached in `work/_textures/`. `false` draws them in the table's flat colours. |
| `facade.drawn_min_quality` | `0.5` | How well the street photos have to read a wall before its own layout is built rather than the registers' in its measured colours. |
| `trees.enabled` | `true` | Fetch BGT trees and give them AHN heights. |
| `trees.geometry` | `true` | Also bake low-poly tree meshes into the FBX. `trees.json` is written either way. |
| `trees.crown_search_m` | `3.0` | Radius the canopy height is taken as a maximum over. |
| `surfaces.water` | `true` | Replace the interpolated canal bulge with real water surfaces. |
| `surfaces.nwb_url` | PDOK NWB | Where the national road centrelines come from: the road section each sign, light and piece of furniture is turned to. |
| `surfaces.land_cover` | `true` | Classify the ground and export the class map. |
| `furniture.enabled` | `true` | Lampposts, bollards, sign posts, benches and the rest of the BGT's street furniture. |
| `signs.enabled` | `true` | Traffic signs from the NDW register. See [Traffic signs](#traffic-signs). |
| `signs.municipalities` | `[]` | CBS codes (`GM0344`) to read instead of asking PDOK which municipalities the area touches. |
| `signs.cache_days` | `30` | How long a municipality's register is reused. NDW rebuilds it monthly. |
| `signs.pole_merge_m` | `0.5` | Records closer than this are one pole. |
| `signs.size_m` | `0.6` | A round sign's diameter. A triangle is half as wide again. |
| `signs.clearance_m` | `2.2` | Clear height under the lowest plate on a pole. |
| `signs.overhead_clearance_m` | `4.6` | Where an overhead sign hangs. A height limit hangs just above its own number. |
| `signs.commons` | `true` | Fetch the RVV artwork from Wikimedia Commons. Off, every face is drawn. |
| `signs.unknown` | `true` | Draw the signs NDW has no code for, as a blank plate. |
| `furniture.chargers` | `true` | Public charging points from NDW. |
| `furniture.max_bicycles` | `1500` | The most bicycles drawn in racks. |
| `traffic.markings` | `true` | Lane lines, zebras and speed-hump blocks from OpenStreetMap, and the give-way teeth under the signs. See [Lights and road markings](#lights-and-road-markings). |
| `traffic.signals` | `true` | Traffic lights on the BGT's signal poles. |
| `traffic.covers` | `true` | Manhole lids, gully grates and hydrant lids from the BGT. |
| `traffic.parking_bays` | `true` | White lines between the stalls of every BGT parking bay. |
| `structures.water_boards` | `true` | Read the water boards' register for bridge clearances, locks and weirs. |
| `structures.locks_and_weirs` | `true` | Build lock gates and weirs from that register. |
| `facade.landmarks` | `true` | Read what each building is from OpenStreetMap, TOP10NL and the monument register, and the wind turbine register. See [What a building is](#what-a-building-is). |
| `traffic.marking_lift_m` | `0.03` | How far paint lies above the road. Raise it if markings flicker at long range in your renderer. |
| `export.collision` | `false` | Add invisible `Collision_*` shapes for physics. See [Collision shapes](#collision-shapes). |
| `export.collision_tree_crowns` | `true` | Whether a tree's collider includes its canopy. `false` leaves the trunk alone, at a quarter of the triangles. |
| `barriers.collision_thickness_m` | `0.30` | The thinnest a collider may be, which is not the thinnest a fence may look: a 6 cm panel is thin enough to tunnel through at 50 Hz. |
| `rails.enabled` | `true` | Railway, tram and metro track from BGT `spoor`. |
| `rails.step_m` | `4.0` | How far apart points along a track may get before the ground under it stops being followed. |
| `rails.platforms` | `true` | Station platforms from BGT `kunstwerkdeel` type `perron`, built up to the rail beside them. See [Station platforms](#station-platforms). |
| `rails.platform_above_rail_m` | `0.76` | How far a platform's top stands over the top of the rail: the Dutch standard. |
| `rails.tram_platform_above_rail_m` | `0.30` | The same for a tram stop: Utrecht's low-floor trams (an assumption). |
| `rails.osm` | `true` | Platform numbers and where trains stop from OpenStreetMap, written with the track through each stop to `station.json`. |
| `structures.bridges` | `true` | Bridge decks and piers from BGT `overbruggingsdeel`, heights read off the AHN surface model. |
| `structures.deck_thickness_m` | `0.8` | From a deck's top to its underside, edge beam included. The surface model sees only the top, so this is chosen. `0` is the old flat sheet. |
| `structures.deck_planes` | `true` | A deck over land as a plane per road, path and square on it, its stairs cut into treads. `false` builds it whole, one level. See "A deck over land is a plane for each thing on it" below. |
| `structures.ground_under_decks` | `true` | The ground under a deck over land at the height of the road or path under it, read beside the deck. |
| `structures.tunnels` | `true` | Tunnels from BGT `tunneldeel`: mouths read from the survey, the floor drawn between them. |
| `structures.tunnel_water_depth_m` | `12.0` | The deepest the bed of the water over a tunnel is drawn. Nothing measures it; see below. |
| `structures.tunnel_walls` | `true` | The tube: walls and a ceiling looking inward, and a headwall, cap and wing walls at each mouth. `false` leaves the floor alone. |
| `structures.car_park_ramps` | `true` | A road below ground with no tunnel part over it gets a mouth and a short tube, where the survey shows one. |
| `usage.enabled` | `true` | BAG building function, deciding the ground storey. |
| `usage.addresses` | `true` | Each building's address from the BAG units in it, shown when it is clicked. About three times the records of the function alone. |
| `facade.texture_px` | `512` | Pixels a side of each wall and roof texture set; set by `detail`. |
| `buildings.clip_mode` | `centroid` | `centroid` keeps buildings whose centre is inside the bbox. `intersect` keeps every building the API returns. |
| `buildings.sources` | `["api", "tiles"]` | Which of 3DBAG's two services to try, in order. `["tiles"]` skips the flaky API entirely. See [When 3DBAG is down](#when-3dbag-is-down). |
| `buildings.tiles_version` | `v20250903` | Which dated 3DBAG release the static tiles come from. Bumped by hand; releases are listed at 3dbag.nl/en/download. |
| `buildings.probe_timeout_s` | `8.0` | How long to knock on the API before giving up and using the tiles. |
| `buildings.passages.enabled` | `true` | A tunnel through the base of every building standing over a road or water at ground level. See [Under a building](#under-a-building). |
| `buildings.roof_cm` | `10` | Resolution of the roofs' own photo, set by `detail`. `0` puts the roofs on the aerial as before. Finer than the 8 cm source is clamped to 8; no finer than the aerial is the same as `0`. See [Roofs](#roofs). |
| `buildings.roof_max_mpx` | `48` | The most pixels all roof pages may hold together, set by `detail`. Where the roofs need more at `roof_cm`, they are fetched coarser, the log warns and `roof_resolution_as_asked` says by how much. |
| `buildings.roof_atlas_px` | `8192` | The largest side of a page. WebGL and many GPUs stop at 8192; Unity imports up to 16384, and anything above 8192 is warned about. |
| `buildings.roof_padding_px` | `4` | Photo kept round each roof inside its rectangle, so the first mipmaps do not blend it with the rectangle packed next to it. |
| `terrain.grid_m` | `2.0` | Spacing of the height grid the ground is fitted to; set by `detail`. See [Terrain](#terrain). |
| `aerial.max_request_px` | `2000` | Tile size for the WMS mosaic; the service caps requests at 2500. |

### Roofs

A roof is most of what a drone sees, and at Standard's 25 cm a pixel is a
quarter of a metre of tiles: a dormer is a few pixels and a skylight is none.
The ortho is 8 cm. Fetching the whole area at that is nearly what High does,
and it spends most of the pixels on ground that is not the problem. So the
roofs get a photo of their own, fetched only where they are (`src/roofs.py`):

* **Rectangles on one grid.** Each building's roof extent, plus
  `roof_padding_px` (4) of photo round it, becomes a rectangle of pixels on
  one grid anchored at the area's north-west corner. Where two overlap and one
  rectangle round both holds no more pixels than the two apart, they become
  one: a terrace is one strip rather than a row of slivers each carrying its
  neighbours' party walls.
* **Packed into pages.** Tallest first, bottom-left along a skyline, into pages
  of at most `roof_atlas_px` (8192) a side. A page is sized to what it holds,
  in multiples of 4 for block compression, and there is one page when one will
  do.
* **A budget.** When the pages would hold more than `roof_max_mpx`, the
  resolution is coarsened in whole millimetres until they fit; the log warns
  and `roof_resolution_as_asked` says by how much. If not even the ground's
  own resolution would fit, the roofs stay on the aerial.
* **Few requests.** The grid is cut into tiles of `aerial.max_request_px`
  (2000 px), and each tile a rectangle reaches is one GetMap for the part of it
  the rectangles need, four at a time. Every pixel lands on the same grid, so a
  rectangle split between two requests joins without a seam and nothing is
  resampled. A window the WMS refuses is mosaicked from WMTS tiles; if neither
  answers, the roofs stay on the aerial and the run warns.
* **Mapped.** Each roof triangle's UV points into its rectangle
  (`work/<area>/roofs.npz`, read by the Blender stage). The pages are the
  photo as the service sends it, the same flight as the aerial, so roofs and
  ground match without any correction.

Measured over a 500 m square of Utrecht centre round the Dom, at Standard, the
same area built with `roof_cm: 0` against the default:

| | `roof_cm: 0` | `roof_cm: 10` |
| --- | --- | --- |
| roofs | on the 2000 px aerial, 25 cm/px | one 5504 x 5204 page, 10 cm/px |
| fetched for the roofs | nothing | 27.2 Mpx in 16 requests, 3.6 s |
| output folder | 51 MB | 89 MB, of which `roofs_00.png` 38 MB |
| detail on the roofs | 4.1 | 12.2 |

The last row is the mean absolute Laplacian of luminance over the roof pixels,
both read at 10 cm: the finest detail in the picture, three times what the
upsampled aerial has. Most of the time is writing PNG, not the network: a
29 Mpx page takes 7.8 s to compress and arrives in under 4.

The centre of Utrecht is the hard case for this. Roofs cover 53% of the square
there, and with streets running every way their rectangles, merged, add up to
more than the square itself: 241,000 m² against 133,000 m² of roof. So the page
holds about as many pixels as the whole square would at 10 cm. Where roofs
cover less of the ground the page shrinks with them, while the ground's photo
does not.

**At a square kilometre the budget decides.** The square kilometre of the
default `config.json`, which overlaps most of the 500 m square above, holds
2,557 roofs: at 10 cm they would need more than the 48 Mpx Standard allows. They come out at 13.6 cm/px instead, on
one 7164 x 6700 page: 54 Mpx fetched in 23 requests in 8.4 s, and a 71 MB page
beside a 30 MB aerial. The log and `roof_resolution_as_asked` both say so. That is still
nearly twice as sharp as the ground in each direction; for 10 cm over a square
kilometre of city centre, raise `roof_max_mpx` and expect a second page.

Two things were weighed and left out. Rectangles turned to each building would
pack tighter where the streets run every way, but every roof pixel would then
be resampled off the service's grid, which costs some of the sharpness this is
for. And the pages are PNG like every other texture here: the service sends
JPEG, so a JPEG page would be a second lossy generation. As JPEG at quality 92 the
page above would be 7.6 MB rather than 38; on the graphics card the two are the
same size.

`roof_cm: 0`, and Draft, give the previous model: no stage, no page, and the
roofs on `M_aerial` with the aerial's planar UV.

## How it fits together

```
src/geo.py         bbox parsing, WGS84 to RD, origin offset
src/elevation.py   AHN WCS -> GeoTIFF -> regular height grid
src/layered.py     the ground: BGT areas into layers, objects and materials
src/layered_mesh.py the ground laid out in quads along every outline
src/terrain_mesh.py the mesh the ground is built as, and the rows, grid and fill it is laid out with
src/buildings.py   3DBAG API -> CityJSON -> semantic mesh data
src/imagery.py     PDOK WMS/WMTS -> aerial.png + georeference
src/roofs.py       the roofs at a finer resolution: rectangles, packing, roofs_00.png
src/facade.py      the era palettes of the walls
src/facade_layout.py the openings of a wall: measured from its photos, or laid out from the registers
src/facades/       the walls and roofs as geometry on table materials, the openings set back in them
src/atlases.py     drawn atlases: trees, furniture, fences, concrete, rails
src/facade_uv.py   which wall triangles are one face of a wall
src/materials.py   the material table: every material by name, its look and its texture
src/polyhaven.py   Poly Haven textures, fetched once and cached; the maps URP's Lit shader takes
src/sources.py     the registry of datasets a model can be built from
src/bgt.py         the BGT client the plan reads through: paging, version filter, rasterising
src/plan.py        the BGT read once: every part's kind, level and outline, and its role from a table
src/street_sheet.py one smooth sheet of heights over every street, path and bridge over water
src/profiles.py    the walls the ground drops at
src/track_profile.py the heights along each run of track, the beds the rails lie on
src/trees.py       BGT tree points, heights from AHN DSM minus DTM
src/surfaces.py    BGT water bodies, land cover and the ground's areas
src/nwb.py         NWB-Wegen road centrelines, names and junctions
src/furniture.py   BGT lampposts, bollards, signs and benches
src/signs.py       NDW traffic signs: poles, facing from NWB, stacking, mesh
src/sign_poles.py  where a sign's pole may stand, and where it moves to when it may not
src/sign_faces.py  the sign artwork: Commons thumbnails, drawn stand-ins, atlas
src/osm_ways.py    OpenStreetMap's roads, tagged nodes and buildings, from src/osm.py's tiles
src/traffic.py     traffic lights, road paint, manholes and gullies
src/ogcapi.py      paging an OGC API collection over an RD bbox
src/waterworks.py  the water boards' bridges, locks and weirs, and their geometry
src/landmarks.py   TOP10NL types, rijksmonumenten, windmill sails, wind turbines
src/kinds.py       what kind of building each is, from OSM, TOP10NL, the monuments and the BAG
src/doors.py       a door to every closed building without one, on the wall that faces its road
src/solar.py       solar parks as tables on posts, and the arrays on the roofs, from OSM
src/rails.py       railway, tram and metro track from BGT spoor
src/platforms.py   station platforms, built up to the rail beside them; the station track profile
src/structures.py  bridge decks and piers, and tunnels below ground
src/passages.py    tunnels through buildings standing over a road or water
src/tunnels.py     tunnel mouths read from the survey, the floor between them, the ground cut behind each mouth
src/usage.py       BAG building function, joined to 3DBAG on the building id
src/addresses.py   BAG addresses per building, from the units in it
src/stages/        the stages of the streets' heights (streets.py), the ground
                   (ground.py), its structures (structures.py) and the
                   buildings (buildings.py): pipeline.py
                   calls each in turn with the run they share, and writes the
                   blocks of scene.json and metadata.json they return; the run
                   keeps what each layer makes in its own record (__init__.py)
src/export.py      metadata.json and the Blender scene description
src/checks/        the headless checks, one module per subject, each listing its
                   own in CHECKS with its place in validation.json
blender/scene/     builds the scene, assigns materials, saves .blend, exports FBX;
                   main.py runs it, with a module per layer beside it; the ground,
                   the buildings and the structures each come in by a call with
                   (scene, work_dir, out_dir) that makes its own materials
blender/maptile_tools.py  the Blender add-on shipped beside the model
blender/photo_match.py  renders the model from where street photos were taken
blender/web_export.py  the scene as one binary glTF, for the 3D view
ui/server.py       local web UI, standard library only
ui/index.html      the page: models gallery, full-screen RD map with build bar, live log, results
ui/viewer.js       the 3D view: WebGL2, reads what web_export.py writes
unity/com.terreinlab.importer/  Unity package: imports every model with the
                   right settings, its properties and RD/NAP on components
```

### The layers

The model is built in layers, and each builds on the ones before it. None
reads a register again, and none guesses what a layer under it knows. That
is what went wrong before: each step read the BGT for itself and took its
heights from its own source, so a ramp pulled the streets beside it down, a
cycle path under the railway ran into the bridge's abutment, and the ground
along the water was dragged into bumps.

1. **Survey**: the AHN, the aerial photo, OpenStreetMap and the street
   photos, as they were read.
2. **Plan** (`src/plan.py`): every BGT collection is read once, here and
   nowhere else. Each part has its kind, its level and its outline, and what
   it is for follows from how it lies against the others, by a table of
   rules (`RULES`) rather than code in each step: a building over a flight
   of steps is the stairs' frame, not a house; a track bed on a deck is
   ballast, not a street over the track; a road or path under a deck runs
   through an underpass; a fence the BGT puts on the ground across a road
   belongs to the deck over it.
3. **Heights of what is travelled** (`src/track_profile.py`,
   `src/tunnels.py`, `src/street_sheet.py`): first the tracks' beds, then the
   floors of the tunnels, then one sheet over every street, path and bridge,
   held to the two before it. See [The streets' sheet](#the-streets-sheet).
4. **Ground**: the height grid is laid to that sheet, and the surfaces are
   built on it.
5. **Works**: walls, bridges, tunnels, rails and platforms. A deck over water
   takes its top from the sheet, so it and the street at its end are one
   surface; a path under a deck is a way through, with a ceiling its
   clearance up.
6. **Objects**: buildings, trees, signs, lights and furniture, on what the
   layers under them built. A sign's pole keeps off the carriageway.

A run keeps what the layers make in five records (`src/stages/__init__.py`):
`survey`, `layout` (the plan and the profiles), `ground`, `works` and
`objects`. A stage reads the records of the layers before its own. Each
field starts as what a run without its stage has, and a name that is in no
record is an error, not a new field.

`golden/station.json` is a 400 m square of Utrecht Centraal's west side to
build and look at by hand, with the other golden areas. A clip of the BGT
round its underpass is a test (`tests/test_golden_station.py`): the plan
must find the paths under the railway deck, and the bridge over them must
leave a way through.

### The streets' sheet

The streets hold a city together, so their heights are settled before
anything is built. They used to be settled three times: the ground was
drawn over the survey's holes, each street was then fitted to the survey on
its own, and each bridge was bent down to whatever street it found. Every
step repaired the one before it, and where the survey saw nothing the result
depended on which repair reached it first.

Now there is one sheet (`src/street_sheet.py`): a smoothing spline in two
directions, like a thin springy plate laid over the survey's readings. It is
cut in squares of 2 m, each with a height and two slopes, and each tied to
the squares beside it. One solution gives all the heights at once.

* **Where the survey read the street**, the sheet follows the readings. A
  reading far off the rest (a van, a hedge) counts for little.
* **Where it read nothing**, under a building, a tree or a bridge's ramp,
  the sheet runs on from both sides at their slope.
* **Where it read a building site**, the sheet bridges it. The BGT is newer
  than the survey in places: at the Maasdeltatunnel the survey has trenches
  6 m deep where the BGT has finished roads. Inside one road there is no
  cliff, so a patch of readings with a cliff round it is left out, and the
  ground within 8 m of it follows the road.
* **A bridge over water** is part of the sheet, on a level of its own, tied
  to the street at its ends. The surface model reads the deck; a reading that
  no street could climb to, such as a roof over the deck, is left out.
* **A viaduct over land** is too, if a street runs onto it at one end and off
  it at the other with no steps on it and no roof over it. The slabs behind
  its abutments, bridge parts the BGT has at ground level, are ground
  (`structures.decks_on_the_ground`).
* **Levels stay apart.** Where two parts lie at different heights along their
  shared border, such as a street and the wharf under it, the sheet is cut
  there. The ground drops at the border where the fall is more than 0.75 m
  and the BGT has no wall: more than a step to sit on, less than most walls.
* **Heights that are fixed** hold the sheet: the track beds at a level
  crossing, the rails where a tram comes off its bridge into the street, and
  the floor of a tunnel at each mouth. A street over a tunnel stays above the
  tunnel's roof.
* **A few stray readings** pull at nothing. Where the survey read less than a
  quarter of a stretch of street, one or two points on its edge are of what
  lies beside it: under the hall of Utrecht Centraal they were of a ditch, and
  took the tram's lane down 2.5 m.
* **A flight of steps** is not in the sheet. It starts at the street at its
  head and at its foot, and its sides keep their own heights.

The ground beside the streets follows from them, and from what the survey
could and could not see:

* **Under a building** the survey's readings are not used, unless a road or
  path runs there. Where the building is newer than the survey they are of
  the site: beside Utrecht Centraal a pit and heaps of earth, 5 m from top to
  bottom. What nobody saw is stretched smooth between its sides, and a
  building at the foot of a bank is not filled from the bank.
* **A wall that holds back the tracks** is a retaining wall even where the
  survey could not see the tracks under their roofs: the beds as laid say how
  high the ground behind it is (`profiles.holding_walls`), and the streets'
  sheet how high the street in front of it. Only those two; ground that was
  filled in proves nothing about a wall.
* **At the end of such a wall** the ground above and the street below share a
  corner. It is the road's; a path beside it takes the fall.
* **The yard goes on to its edge.** Paving beside the tracks that the BGT
  gives no track, or a building there, is the yard's where the survey saw no
  ground and its surface lies at the beds' height
  (`track_profile.yard_margins`). As a street it sloped 3.5 m down to the path
  beside Utrecht Centraal, and the noise barrier on it with it. A noise
  barrier on that edge holds the yard back, and stands on top of it.
* **A bridge's abutment is upright.** Where the ground under a deck climbs
  more than 2 m from a road or path there to the street at the deck's end,
  steeper than 35 degrees, it goes straight down at the street's edge
  (`deck_storey._drop_at_abutments`).
* **A wall is a bridge's wing wall**, with the bridge's parapet on it, where at
  least a tenth of it stands beside the bridge's end. One that only runs up to
  a bridge is as tall as the survey sees it.
* **A pavement that drops like a wall**, more than 0.5 m and steeper than
  45 degrees, has no kerb there. Nor has one at a corner with no room for
  the kerb, which came out past the walkway's outline.
* **A path the BGT has under the water** is no way under the bridge over that
  water, and opens nothing in the bridge's foot.
* **Water the BGT has twice** is drawn once.

The net is solved exactly, by cutting it in two until the pieces are small,
so the same downloads give the same model to the last bit. It runs on one
BLAS thread (`OPENBLAS_NUM_THREADS`, set in `pipeline.py`), which is faster
for pieces of this size. The other decks over land, such as a station's
squares, are not in the sheet: they are planes of their own (`src/raised.py`).

The heavy CityJSON and raster work all happens on the Python side.
`blender/scene/` only reads `scene.json`, the npz intermediates and the
textures, so nothing depends on a GUI add-on being present in headless mode.

**The Blender scripts may only import what Blender itself bundles** — `bpy`,
`numpy`, `mathutils` and the standard library. When Blender is a real
application rather than the pip module it runs its own Python, where none of
this pipeline's dependencies exist. Anything else, triangulation included,
belongs in `src/` with its result passed through the intermediate files. A test
enforces this statically, because running the pipeline here cannot catch it: the
pip-`bpy` path shares the caller's interpreter, so every import resolves.

## Coordinates

Everything is RD New (EPSG:28992) horizontally with NAP heights. 3DBAG publishes
EPSG:7415, which is the same thing horizontally, so no layer is ever
reprojected.

The origin sits at the centre of the bbox, so geometry comes out in metres
around (0, 0, 0) and float precision stays comfortable in Unity.

Blender is built with X = RD easting, Y = RD northing, Z = NAP height. The FBX
export uses forward `-Z`, up `Y`, which lands in Unity as:

```
RD easting   -> Unity X
NAP height   -> Unity Y
RD northing  -> Unity Z
```

Blender is right-handed Z-up and Unity is left-handed Y-up. The handedness
change cancels against the axis change, so the model is not mirrored: in a Unity
top-down view east is still right and north is still up. Verify it in Unity
anyway — `metadata.json` records `origin_rd` and `ground_z_offset_nap` so you can
walk any local position back to RD and NAP:

```
rd_x = local_x + origin_rd[0]
rd_y = local_z + origin_rd[1]
nap  = local_y + ground_z_offset_nap
```

3DBAG heights and the AHN DTM are both NAP, so buildings land on the terrain
without any fitting. Both get the same `ground_z_offset_nap` subtracted. Much of
the Netherlands sits below NAP, so negative heights are normal and are never
clamped away.

## Opening it in Blender

Open `model.blend`. It is the same scene the FBX was exported from, saved with
relative texture paths, so the output folder can be moved or zipped whole.

**Every layer is a collection, and the big ones a parent too.** Collections are
how Blender organises a file; FBX has none, and Unity builds its hierarchy from
parent objects, so a layer of many objects is both — a collection in the
outliner and an empty that everything in it hangs from:

| Collection / parent | What is in it |
| --- | --- |
| `<Prefix>_Terrain` | the terrain `<Prefix>_Terrein` and the road, motorway and walkway objects, together one sheet of ground (see [The ground](#the-ground)) |
| `Terrain Cutout` | the grass object |
| `<Prefix>_Water` | the water surface, one level per water |
| `<Prefix>_Haven`, `<Prefix>_Werven` | quays, jetties and the harbour's kit; the walls between canal streets and their wharves |
| `Buildings` | one object per building, `Pand_<BAG id>`, its walls, roofs, openings and parts, with `bag_id`, `address`, `building_name`, `occupants`, `build_year`, `height_m` and `kind` as custom properties (see [Addresses](#building-function) and [Names](#what-a-building-is)) |
| `Trees` | `Trees_registered` and `Trees_detected`, one object per tree |
| `Street furniture`, `Barriers`, `Rail`, `Structures` | as named; `Barriers` also holds the motorway's guardrails, `<Prefix>_Geleiderail` |
| `Perrons` | one object per station platform, `Perron_01` onwards from west to east, `maptile_role` `platform` (see [Station platforms](#station-platforms)) |
| `Traffic` | `TrafficLights`, `RoadMarkings`, `RoadSymbols` and `StreetCovers` |
| `Landmarks` | `WindmillSails`, `WindTurbines`, `SolarPanels` and `SolarPosts` |
| `Collision` | the physics proxies, hidden; see [Collision shapes](#collision-shapes) |

**Trees are instances.** Ten thousand trees share twelve meshes: three kinds,
four shapes each. A tree is an object with its own position, height, crown size
and spin, pointing at one of those meshes. Edit one shared mesh and every tree
of that shape changes; move or scale a tree and only it does.

**Quads stay quads in Blender.** The ground and its layers carry a *Triangulate*
modifier set to apply on render and export only, splitting every quad the same
way the pipeline measured heights on. In the viewport you edit the quads.
Blender's FBX exporter applies only what the viewport shows, whatever its
render option says — measured on 4.2 and 5.2, a render-only modifier never
reached the file, so until this was found Unity cut every quad its own way —
and so the export, and the TerreinLab tools' re-export, switch every modifier to
its render setting while they write and back after.
`terrain_exported_as_triangles` checks the result.

**The layers' outlines are one click away.** Where the terrain meets a road, the
motorway, a walkway or a lawn is a vertex group on the `<Prefix>_Terrein`
object (`outline_road`, `outline_motorway`, `outline_walkway`,
`outline_grass`), so *Object Data Properties → Vertex Groups → Select* picks
every road edge at once. The outlines are also marked as seams, so they show in
edit mode, and carried as an `outline` attribute on each edge for anything
scripted: a bit per layer on either side, `1 << layer`.

### The TerreinLab tools

`maptile_tools.py` is written beside every `model.blend`. **Install it once as
an add-on** — *Edit → Preferences → Add-ons*, the ⌄ menu at the top right,
*Install from Disk…*, pick the file, tick it — and the **TerreinLab** tab is in the
sidebar (N) of every model from then on. It is also inside each `.blend` as a
text block: to use the tools without installing, open it in the Text Editor and
press *Run Script*. The file does not run it by itself on opening, because
Blender halts every file that asks to with a security warning. Four buttons, and the problem finder under them:

* **Fit terrain under roads.** For a model with roads lying on the terrain as
  objects of their own (a `Roads` collection, as models built before the
  ground was one sheet had): pushes the terrain down wherever a road would
  not clear it by 5 cm, lowering the vertices hidden under the road most. It
  only ever lowers, so a sculpt survives it. In a model built now there is
  nothing to fit: the roads, walkways and lawns are pieces of the ground
  itself.
* **Reset terrain to survey.** Puts every ground piece, roads included, back
  on its measured height (`measured_z`), since they are all the ground.
* **Drop selected onto ground.** Moves each selected object vertically onto the
  road, walkway, lawn or terrain under it — for a lamppost after a road moved,
  or anything you added.
* **Export FBX for Unity.** The pipeline's own export settings, so a re-export
  after editing lands in Unity exactly like the original did.

Under them, **Problem areas**. *Find problems* colours, over the model in the
viewport, the faces a modeller would want to look at — nothing is written into
the mesh, so nothing of it reaches an export:

| | colour | what |
|---|---|---|
| Slivers | red | a triangle more than *Sliver ratio* (10) times longer than it is high, once it is over a metre long; a quad with a corner under 10° |
| Too dense | orange | more than *Vertices per square* (30) vertices in one *Density square* (5 m) of the plan, counted by place: a wall's top and bottom corner are one |
| N-gons | violet | faces with more than four sides |
| Flipped | magenta | ground facing down; on anything else, a face wound against its neighbour |
| Seams | cyan | an open edge of one ground piece with no partner in the next — a crack, a T-junction, or a step in height between two pieces (dots at the vertices) |
| Moved | yellow | vertices further than *Moved by* (0.5 m) from their surveyed height (`measured_z`) |

It scans the selected objects, or with nothing selected the ground and the
barriers; the whole of Utrecht Centraal takes under two seconds. The tick boxes
show and hide each kind, with its count beside it. ◀ ▶ frame the view on each
problem spot in turn, worst first, and *Select problem faces* selects the ticked
kinds on the active object in edit mode, to fix or delete. *Clear* takes the
overlay away; it is a view of the mesh as it was when scanned, so scan again
after editing.

## Importing into Unity

**Install the TerreinLab Importer package once per Unity project**, and every
model imports with the right settings by itself. It needs Unity 2021.3 or
later. In *Window → Package Manager*, click **+** at the top left, choose *Add
package from disk…* and pick `unity/com.terreinlab.importer/package.json` from
this folder. Unity uses the package where it lies rather than copying it, so
put the folder somewhere it will stay before you add it. On a machine without
this folder, the **?** dialog of the UI offers the package as a zip: unpack it
and pick its `package.json` the same way.

Then copy the output folder into `Assets/`, all but `model.blend`. The FBX
finds its textures by name beside it. Unity imports a `.blend` itself when
Blender is installed on the machine, and the model would come in twice.

The package treats an `.fbx` as a TerreinLab model when the same folder holds
`metadata.json` and `ATTRIBUTION.txt` and the metadata gives the RD origin
(`crs`, `origin_rd` and `ground_z_offset_nap`). It leaves every other asset in
the project alone. For a TerreinLab model it:

- **sets the model up as the list below says**: Scale Factor 1 with Convert
  Units on, Bake Axis Conversion on, Generate Lightmap UVs off, Index Format
  Auto, the materials kept inside the model and pointing at the textures beside
  it, and no rig or animation, since the model has none;
- **sets up the textures beside it**: `aerial.png` at Max Size 8192, or 16384
  when the aerial is larger than 8192 px (Android, iOS, tvOS and WebGL stay at
  8192); every `roofs_*.png` the same way, and kept at its own size rather than
  scaled to a power of two; every `*_normal.png` as a normal map; `landcover.png` as data, which
  means no filtering, mipmaps or compression, and readable from scripts; and
  the rest with mipmaps and repeat wrapping. `fence.png` keeps its alpha
  coverage in every mipmap, so fences do not thin out with distance;
- **gives every material what `materials.json` says it is**: the metal and
  smoothness map, the colour over a shared texture (nine paint colours wear one
  photographed paint), metalness and smoothness where there is no map, alpha
  clipping and both sides drawn for the fences, sign faces and road symbols,
  and Opaque everywhere else, where an FBX with an alpha channel would have
  come in Transparent and sorted badly. It is written for URP's Lit shader;
  each property is only set where the shader has it, so the built-in Standard
  shader gets the maps and smoothness too. Every `*_ms.png` is imported as
  linear data with its alpha kept;
- **turns on GPU instancing** in every material of the model. `M_tree` is the
  one that matters: ten thousand trees share twelve meshes and that material,
  and with instancing each shape is drawn in one batch. Marking the
  `Buildings` and `<Prefix>_Terrain` hierarchies *Static* is still yours to do;
- **keeps the custom properties** of each object on a `TerreinLabProperties`
  component: `bag_id`, `address`, `building_name`, `occupants`, `build_year`,
  `height_m` and `kind` on a building, `height_m` and `detected` on a tree, `maptile_role` on the pieces of ground. The Inspector lists them, and
  scripts read them as `BagId`, `Address`, `BuildingName`, `Occupants`,
  `BuildYear`, `HeightM`, `Kind`, `Detected` and `MaptileRole`;
- **puts a `TerreinLabModel` component on the model's root**, holding the area
  name, `origin_rd` and `ground_z_offset_nap` from `metadata.json`, with
  methods that turn a Unity position into RD and NAP and back (see
  [Coordinates](#coordinates)). They go through the root's transform, so they
  still hold after you move, turn or scale the model:

  ```csharp
  using TerreinLab;

  var model = GetComponentInParent<TerreinLabModel>();
  RdNapPosition here = model.WorldToRdNap(transform.position);  // here.RdX, here.RdY, here.Nap
  Vector3 there = model.RdNapToWorld(136900.0, 455850.0, 5.2);
  ```

  A script in an assembly definition of its own needs a reference to
  `TerreinLab.Importer` to see these.

The package applies these settings on every import, so a model cannot arrive
half set up, and changing one of them in the Inspector has no effect while it
is installed. To import a model differently, to bake lightmaps for example, use
a copy of `model.fbx` in a folder without `metadata.json`: to the package that
is an ordinary FBX.

**Models already in the project** before the package was installed, or before
it was updated, keep their old import until you choose *Tools → TerreinLab →
Reimport models*. It reimports every TerreinLab model in the project and the
textures beside it, writes the settings into their import settings so the
Inspector shows them, and turns on GPU instancing in any material you have
extracted from a model, and applies `materials.json` to it, which an import
cannot reach. If you copy a model in
while Unity is open and its `metadata.json` or `ATTRIBUTION.txt` arrives after
the FBX, the package reimports the FBX and the textures by itself.

**Trees and plants for a close shot.** *Tools → TerreinLab → Place trees* puts
SpeedTree prefabs on the trees in `trees.json`, and *Tools → TerreinLab →
Scatter plants* puts Megascans grass on the green ground in `landcover.png`.
Both read those files beside `model.fbx`; see [Trees](#real-trees-in-unity).

**Without the package**, select `model.fbx` and set these in the Inspector.
They are also what to look at when a model imported with the package looks
wrong.

1. **Model → Scale Factor: 1, Convert Units: on.** The model is in metres.
2. **Model → Bake Axis Conversion: on.** Without it the root object arrives
   with a −90° X rotation, which is harmless until a script reads positions or
   something is parented to the model. With it every transform is clean:
   X east, Y up, Z north.
3. **Model → Generate Lightmap UVs: only if you will bake lighting.** It
   writes a second UV channel the model does not otherwise use.
4. **Model → Index Format: Auto.** The ground has more than 65k vertices and
   needs 32-bit indices; Auto handles it.
5. **`aerial.png` → Max Size: 8192** (or 16384). Unity caps imported textures at
   2048 by default, and the whole aerial is shrunk to that otherwise. The same
   for each `roofs_*.png`, and set its **Non-Power of 2** to *None*: a page is
   sized to what it holds (5504 x 5204 over Utrecht centre), and the default
   *To nearest* would scale that down to 4096 x 4096.
6. **Tree materials → Enable GPU Instancing.** Ten thousand trees share twelve
   meshes; instancing draws each shape in one batch. Marking the `Buildings` and
   `<Prefix>_Terrain` hierarchies *Static* lets Unity batch those too.

Custom properties (`bag_id`, `build_year` and `kind` on buildings)
arrive as FBX user properties either way. Without the package, an
`AssetPostprocessor` of your own reads them in
`OnPostprocessGameObjectWithUserProperties`, which is what the package does.

## When 3DBAG is down

`api.3dbag.nl` is the least reliable service the pipeline depends on, and
buildings are not optional, so an outage there used to stop a run dead. It no
longer does: 3DBAG publishes the same LoD2.2 data twice, on two separate hosts.

| | Service | What it is |
| --- | --- | --- |
| `api` | `api.3dbag.nl` | OGC API Features, paged, returns exactly the bbox |
| `tiles` | `data.3dbag.nl` | static gzipped CityJSON tiles plus a WFS tile index |

`buildings.sources` is the order to try them in, default `["api", "tiles"]`.
Whatever the first one raises is logged and the next one gets a turn.

**The API is knocked on before it is trusted.** With `timeout_s` at 180 and four
retries, a dead API costs twelve minutes before the fallback would get a turn —
long enough that people kill the run instead of letting it recover itself. An
8-second probe decides first. The preflight does the same check even earlier and
takes the API out of the chain for the whole run when it does not answer, so the
stage does not rediscover it.

**A source with a backup is not down until both are.** The preflight and the
UI's source panel both treat 3DBAG as available when either host answers; the
panel shows an amber dot and "on the backup service" so it is visible without
being alarming. Only both being unreachable blocks a run.

**Tiles are cached above the area directory**, in `work/_bag3d/<version>/`,
so every area anyone builds shares them. That is the part that helps a team
most: the first Rotterdam build downloads about 10 MB of tiles, and every
neighbouring area after that needs no network for buildings at all.

**A tile covers far more than your bbox.** 3DBAG tiles are a quadtree split by
building density — a 600 m bbox pulls in 6 tiles holding 5,683 buildings to keep
1,229. Every `Building` carries a `geographicalExtent`, and skipping the ones
that cannot reach the bbox before touching any geometry takes the parse from
70 s to 20 s.

Measured over the Utrecht Dom bbox during a real API outage: 6 tiles, 10.3 MB,
**1,229 buildings — the same count the API returns**, in 35 s cold and 20 s with
the cache warm.

**The tiles are a dated release.** 3DBAG keeps every release and publishes no
`latest` alias, and the WFS does not advertise which one it indexes, so
`buildings.tiles_version` is pinned and bumped by hand. If the index and the
release drift apart every tile 404s, and the run says so and names the setting.
`metadata.json` records which service actually answered, and its version, so a
model built during an outage can be told apart from one built the week before.

To skip the API entirely — worth it if your team hits outages often, since the
cache makes repeat runs faster than the API anyway:

```json
"buildings": { "sources": ["tiles"] }
```

## The ground

The modellers sent a hand-made model of Tankstation Hazeldonk to say how they
want an area built. It is built in layers, each a separate object a person can
grab: a **terrain** of about 2,100 faces for the square kilometre with the
aerial on it; **roads, the motorway, walkways and grass** as flat faces lying a
few centimetres above it, each in a flat colour of its own; and **no modelled
kerbs**: every walkway and traffic island is a flat outline carrying their
*CurbGenerator* geometry-nodes modifier, which raises it and builds the kerb
round it, so editing the outline edits the kerb. The pipeline builds that
from the open data.

With the Hoek van Holland model in hand they asked for three changes, which
are how it is built now. **The ground once**: a terrain under every road is
the ground drawn twice, and deleting it left holes wherever no layer was, so
the ground is one sheet cut into the terrain, road, walkway and grass objects,
meeting edge to edge. **No split by compass point**: one object per layer;
they divide the model themselves, for culling. **One resolution**: no
coarser squares far out and no denser patches where the survey rises, roads
as ladders, and no fans of slivers.

How it is built (`src/layered.py`):

* **What each BGT polygon is.** Road parts, supporting road parts and the
  vegetated and unvegetated terrain parts are read into five layers:

  | BGT | Layer | Material |
  | --- | --- | --- |
  | `wegdeel`, carriageway of a motorway (*autosnelweg*, *autoweg*) | motorway | `Asfalt` |
  | `wegdeel`, footpath or pedestrian area | walkway | its paving; `Beton_Geel` where the BGT does not say |
  | `wegdeel`, flight of steps (*voetpad op trap*) | road, with steps on it | its paving |
  | `wegdeel`, cycle path | road | `Fietspad`, or its brick or setts |
  | `wegdeel`, unpaved | terrain | — |
  | `wegdeel`, any other | road | its paving; `Bakstenen` for open paving, `Asfalt` for closed |
  | `ondersteunendwegdeel`, traffic island, paved / green | walkway / grass | its paving / `Gras` |
  | `ondersteunendwegdeel`, verge, green / paved | grass / road | `Gras` / its paving |
  | `begroeidterreindeel` | grass | `Gras` |
  | `onbegroeidterreindeel`, paved / not | road / terrain | its paving; `Betonstenen` open, `Verharding` closed / — |

  "Its paving" is read from `plus_fysiek_voorkomen`: *gebakken klinkers* is
  `Bakstenen`, *sierbestrating* and *natuursteen* `Sierbestrating`,
  *tegels* `Tegels`, *betonstraatstenen* `Betonstenen`, *asfalt* `Asfalt`,
  *half verhard* and *grind* `Grind`. Round the Ganzenmarkt 116 of 153 road
  parts say which; in Bourtange all 73.

  `Asfalt`, `Bakstenen`, `Beton`, `Beton_Geel` and `Gras` are the modellers'
  own materials, colours included; `Fietspad` and `Verharding` are the two
  surfaces their square did not need. A green polygon of at most 2,500 m² with
  paving round at least 90% of its edge is an island: a walkway, so it gets
  kerbs, still green on top. Parts on bridges and in tunnels
  (`relatieve_hoogteligging` not 0) are left to the structures stage. BGT
  water (`waterdeel`) is a region of terrain of its own, cut into the ground,
  with a flat water surface over it (see *Water* below).
* **Outlines.** The polygons are cut into one region per spot, simplified
  together by up to `outline_m` (25 cm) so that an edge two regions share stays
  shared, and snapped to a 1 cm grid.
* **Hairpins.** The curb generator mitres its kerb at every corner, and at a
  corner that turns back on itself the mitre runs away: measured, a 2° tip
  throws the kerb 3 m, a 3° notch 10 m, and at Hazeldonk a needle in a
  footpath outline sent one kerb vertex 825 m off. A walkway corner under 20°
  is taken out where that moves no more than 2 m² (under 6°, always), from the
  walkway and the piece beside it alike, so the pieces still tile the area; a
  walkway too thin for a kerb on each side, or a small one keeping a corner
  under 6°, becomes part of its neighbour. At Hazeldonk that is 0.3% of the
  footpath area.
* **Level or kerbed.** An old centre's pedestrian street is paved from wall
  to wall, the footpath level with the carriageway, and drawn with a kerb it
  is a road with pavements it does not have. Every half metre along where a
  walkway meets a road, the half-metre survey 0.75 to 1.25 m inside the
  walkway is compared with the same distance into the road; a walkway whose
  median step is under 5 cm is laid as road, in its own paving, with no kerb
  (`flush_walkways`). Round the Ganzenmarkt 30 of the 50 footpaths beside a
  road are level with it; in Hindeloopen 24 of 25.
* **Needle tips after meshing.** The mesher makes its own needles: an outline
  simplified one way on one side and another on the other leaves a wedge, and
  round the Ganzenmarkt one 0.6 m wide ended in a 7° tip, off which the kerb
  flew 4.5 m. Wherever the walkway's faces meet in less than 20° all told,
  the faces at that tip go to the ground beside them.
* **Photographed paving** (`src/paving.py`). Each material wears the Poly Haven
  photograph (CC0) its row in `src/materials.py` names, at the size it covers: brick in a herringbone for
  `Bakstenen`, setts for `Sierbestrating`, 30 cm tiles for `Tegels` and
  `Beton_Geel`, pavers in half bond, asphalt, red asphalt, gravel, lawn,
  with its normal map, on UVs in metres over the photograph's size so a brick
  is a brick's size in the FBX too. Its colour is the street's: the aerial
  sees Utrecht's red-brown brick as grey (129, 125, 119), so the hue comes
  from the checked street photos, sampled on the ground round each camera
  past walls and tree crowns and looked up in the BGT for its material, and
  the brightness from the aerial, softened as the walls' is. A material no
  photo saw keeps a typical colour at the aerial's brightness. The kerb turns
  concrete grey beside it. `layered.paving: false` keeps the flat colours.
* **Ground, in quads** (`src/layered_mesh.py`). The modellers' feedback on
  the first version, a triangulation refined until it fitted the survey, was:
  quads rather than a complete triangulation, with minimal but realistic height
  variation; whole continuous quads along the roads; edge loops that follow
  the shape; points where outlines meet (round a roundabout); the ditches; and,
  on the next version, one resolution everywhere. So each region is meshed the
  way they lay theirs out:
  * *Rungs across.* Every outline gets stations 4 m apart, everywhere; only an
    outline up to 20 m long on the edge of the area is left whole, so a road
    cut off there ends in one quad. A road narrower than about 20 m gets rungs straight across from
    kerb to kerb — one quad across, one after the other along the road, and
    radial quads round a roundabout. A rung must meet the far kerb within 30°
    of square, and lands on the station across from it where one is within
    2 m, so the two kerbs' stations pair up into one ladder.
  * *Loops along.* Grass and open ground narrower than about 13 m — a verge,
    the strip between two carriageways, the slope of a dike — get rungs across
    too, each cut into pieces about 4 m long, so the cuts line up into edge
    loops running along the strip.
  * *Rows and grid.* Wider ground gets a row of quads along each outline (6 m
    on grass and open ground, 10 m along a road, 2 m along a footpath, a yard
    or water) and a grid of 4 m squares inside, the same everywhere, land and
    water bed alike. The squares used to merge up to 32 m in the far fields
    and split to 2 m, and loops were cut wherever a face missed the survey;
    the modellers found the patches of dense faces that left more work than
    detail, and the mix of sizes hard to edit.
  * *Turned to the streets.* The grid is turned to the direction most of the
    outline length runs in, counted modulo 90° (a street and the one square to
    it agree), so a row along a street meets it square on. Across Hoek van
    Holland the streets run 36° off north, and every row along one met a
    north–south grid in a band of triangles. Where no direction holds a
    quarter of the outline length within 4°, the grid stays north–south.
  * *Junctions through the grid.* What the rows leave of a junction is a big
    polygon with a station every 4 m round it and nothing inside, and its
    triangulation was fans of long slivers from the corners. Bigger than two
    grid squares, it is filled through the grid nodes inside it instead, and
    the triangles paired back into quads the size of a square.
  * *A loop down a road on a dike.* A road's rungs run straight from kerb to
    kerb. Where the ground across their middle is more than 0.15 m off them
    (90th percentile), every rung of that road is cut in two: one loop down
    its whole length, so it stays a ladder.
  * *A closed sheet.* Regions are meshed one by one, so a gap between two
    pieces of the outline coverage goes to the neighbour sharing most edge
    with it first; afterwards vertices within 1.2 cm of each other are made
    one, sliver triangles are folded into the face beside them, and any hole
    still left is filled.
  * Heights are the survey grid's at every vertex, read between its nodes
    too. The 0.5 m survey read at an outline point on a retaining wall made
    faces standing nearly upright, on which a draped kerb and the check
    measuring it picked different faces.

  Every outline is an edge of the sheet, so each layer is the faces under it
  and the terrain object is what is left — the pieces share every vertex
  along the edges where they meet, and none lies on another.
* **Water.** Water is meshed like the rest, with rungs across a ditch split
  at the middle: the middle line is the bed, `ditch_depth_m` (0.6 m) below the
  water level (one per connected water, see [Ground surfaces](#ground-surfaces)),
  and the bank keeps its surveyed height; no bank is cut steeper than 45°. A
  wider pond or canal gets a row for its bank and a flat bed inside. Over it
  lies `<Prefix>_Water`, one flat object at the water levels plus
  `water_level_offset_m`: a tide. Move it up or down in Blender for another.
  Trees are kept off water, roads and parking.
* **Harbours** (`src/harbour.py`). Water along a BGT quay wall (`scheiding`,
  type `kademuur`) gets a 0.3 m row instead of 2 m, so the ground drops from
  the quay top almost straight down. In front of that drop stands
  `<Prefix>_Kademuren`, a 35 cm concrete strip along every stretch of
  waterline within 1.5 m of a quay wall, its top flush with the quay and its
  face running 1.5 m under the water: from the water the quay wall, from above
  its coping. The barrier stage's 1.1 m wall on top of the quay is left out.
  Jetties and pontoons (`kunstwerkdeel_vlak`, `steiger` and plus-type
  `ponton`) are decks, `<Prefix>_Steigers` and `<Prefix>_Pontons`, the BGT's
  pieces of one jetty joined into one deck (each piece read its own height,
  and two met in a step with a crack down it), at the height the surface
  model saw on them (the lower quarter of its readings, so
  a moored boat does not count), else 1.2 m (jetty) or 0.5 m (pontoon) above
  the water. Mooring posts (`meerpaal`) are posts from 1.5 m under to 2.5 m
  above the water, `<Prefix>_Meerpalen`. Where a jetty deck stands over or
  within 3 m of the waterline, that waterline is quay too: the BGT draws the
  pier but no wall under it, and the bank otherwise sloped from the quay top
  down to the bed beside the deck, a grey wedge out of the water. Fender works
  (`waterinrichtingselement_lijn`, plus-type `remmingswerk` or `geleidewerk`)
  are the catwalks and dolphin rows at a ferry berth and the fender runs along
  a quay, which the BGT keeps only as lines with the water polygon under them.
  More than 2 m out from the waterline on average, a line is a 2 m catwalk on
  posts every 6 m, `<Prefix>_Loopbruggen`, at the surface model's height or
  2.5 m above the water; closer in, a 30 cm fender from under the water to the
  quay top, `<Prefix>_Remmingswerk`. Over Rotterdam
  Rijnhaven–Maashaven: 2.78 km of quay, 12 jetties, 17 pontoons and 43 mooring
  posts; at the Hoek van Holland ferry terminal 82 m of catwalk and 175 m of
  fender. Ships are not in the open data and are left to the modellers.
* **Piers and quays, fitted out** (`layered.harbour_fittings`). A jetty stands
  on piles, `<Prefix>_Steigerpalen`: a row across the deck every 4 m, from
  1.5 m under the water to a headstock under the deck, and only where the
  deck is over water. A deck 2.5 m wide or more has a kerb round it. A
  pontoon of 6 m or longer lies between two guide piles. Along a quay on open
  water (more than 40 m across: a harbour, not a canal) and at least 1 m over
  it, a bollard stands every 20 m, 0.8 m back from the edge
  (`<Prefix>_Bolders`), and a ladder hangs down the face every 60 m to 1 m
  under the water (`<Prefix>_Kadetrappen`).
* **Cranes** (`src/terminal.py`, `layered.harbour_cranes`). The BGT draws
  crane rails (`spoor`, plus-function `(haven)kraan`), one line a rail; they
  lie in the paving as `<Prefix>_Kraanbanen`. Two parallel rails side by side
  are a track with a gauge, paired across the lanes of a stacking yard and
  not across the 5 m gaps between them. The cranes themselves are in no
  dataset, but the surface model was flown over them: returns more than 18 m
  above the paving between the rails of a track (10 m where no containers
  stand between them) are a crane, one per cluster along the track.
  What it is follows from its footprint. Across its rails and little
  further: a portal crane, the yard crane over a stack. On a track of 15 m or
  wider with its top over 40 m: a ship-to-shore crane, its girder at the
  height most of the returns between the rails are at, its boom down where
  the survey saw a level line out over the water at that height and up
  where it did not. Anything else: a slewing crane, its foot where the most
  of it is and its jib's head where the survey saw the high part furthest
  from there. All are a few dozen boxes and beams at the measured height,
  in one of five paints, in `<Prefix>_Kranen`: the right crane in the right
  place for a skyline, and a stand-in close up. The canopy model reads a
  crane as a clump of tall trees, so the tree detector keeps 8 m off every
  crane, and off every container stack.
* **Containers** (`layered.harbour_containers`). On BGT yard ground
  (`onbegroeidterreindeel`, not an `erf`, someone's own yard) within 500 m
  of a crane rail or of a quay on open water (wider than 40 m; a canal's
  quays and a park's lake do not count), off the buildings, a flat top in the surface
  model at one to six container heights (2.59 m, or a high cube's 2.90 m) is
  a stack that many high. Each flat top is filled with containers 2.44 m
  wide, forty-footers where two twenty-foot lengths lie in a row, along the
  crane track it lies in or else along its own long side, each in one of
  eight paints that depend only on where it stands. Fewer than ten in an
  area are a bus and two site huts and are left out. They are
  `<Prefix>_Containers`: the stacks of the day the survey was flown. Over a
  square kilometre of the ECT Delta terminal on the Maasvlakte: 28.7 km of
  crane rail, 10 ship-to-shore cranes (two with the boom down over a ship),
  38 yard cranes and 10,502 containers in 3,925 stacks, 92,000 triangles of
  container and 8,000 of crane. Over the Eemhaven: 8 slewing cranes on
  0.9 km of rail, 1,182 containers, 1,507 piles under 26 jetties, 88
  bollards and 25 ladders. Needs the surface model, which is read whenever
  water or road geometry is on.
* **Railings** (`src/railings.py`). Along every side of a bridge deck that is
  over water, and down both sides of every catwalk, unless a BGT wall, fence
  or parapet already stands within 0.6 m of the edge: posts every 1.5 m, a
  handrail at 1.0 m and a knee rail at 0.5 m, in plain steel, about 17
  triangles a metre. Never across a deck's ends on the quays. Bridge railings
  are `Structures_railing`, catwalk railings `<Prefix>_Leuningen`; a stand-in
  for the railing of the place. `structures.railings` turns the bridge ones
  off.
* **Guardrails** (`src/guardrails.py`). The BGT draws a motorway's
  carriageways and verges and nothing standing between them, so a steel
  guardrail is laid wherever a motorway carriageway meets grass, open ground,
  water or a hard verge in the ground as built: along every verge and down
  both sides of the central reservation. Not where the carriageway meets
  another road part, a junction mouth or the lane into a service area: the
  rail stops 0.3 m short of that road rather than turning the corner into it.
  Not at a merge, where two motorway parts share an edge and there is none to
  follow. Not across the end of a carriageway that runs onto a bridge or into
  a tunnel, whose deck the structures stage builds: an edge with both ends
  within a metre of a part on a bridge (`relatieve_hoogteligging` not 0) and
  the carriageway beside it clear of that part is such an end. The metre has
  room to spare: in the ground as built the ends of the ramps at Princeville
  (below) stand up to 0.33 m off their bridge parts, and a test 10 cm out
  missed 11 of their 37 edges and ran a rail across them. A verge passing
  under a bridge keeps its rail. Not on a green gore the
  ground kerbs as an island: its kerb is its edge. And not within
  0.6 m of a BGT wall, fence or noise barrier, which guards the edge already.
  The rail's face stands 0.5 m onto the verge and no closer than that to any
  carriageway, so in a gore the rails of its two sides stop where it narrows;
  where two would stand back to back closer than 0.4 m, at a gore's tip or in
  a reservation too narrow for two, the shorter one stops, and a strip under a
  metre wide has room for none. Nothing shorter than 10 m is kept, and a rail
  stops 0.23 m inside the edge of the area, so its posts are over the ground.
  The rail is Rijkswaterstaat's steel guardrail in broad terms: a W-profile
  beam 0.31 m tall and 8 cm deep, its top 0.75 m above the ground at its face,
  on 10 cm square posts. The posts stand every 2 m, a common spacing for Dutch
  steel guardrail (a stiffer stretch has them closer, a softer one further
  apart), which is also twice to every 4 m square of the ground, so the rail
  follows the verge as built. Each post goes 10 cm into the ground under the
  lowest of its corners: on a steep bank a post set by its middle had one
  corner in the air. The beam is folded once down its middle, which catches
  the light the way the W does: about 10 triangles a metre, against the
  railings' 17. Every height is read off the ground the layers are, so a post
  stands on the verge the model has, not on the survey under it. It is one
  object, `<Prefix>_Geleiderail`, in the railings' `Staal`, kept with the
  walls and fences in `Barriers` (the 3D view names that layer already); with
  collision shapes on, `Collision_Guardrails` is its proxy (see
  [Collision shapes](#collision-shapes)). `layered.guardrails` turns it off.
  Over 500 m of the A16 at Tankstation Hazeldonk (RD 109,980 to 110,480 by
  390,170 to 390,670), with 3.4 km of motorway outline, that is 3,229 m of
  rail in 10 runs, 2,144 m of it between two carriageways, on 1,630 posts:
  32,560 triangles, laid out in 0.2 s. Read back from Blender, every corner of
  every post foot is 0.10 to 0.14 m into the ground as built and the top of
  the rail's face 0.750 m above it; every post stands on grass. Over the
  A16/A58 interchange at Princeville (RD 110,200 to 110,700 by 393,050 to
  393,550), where the A58's ramps cross the A16 and the railway on five
  bridge parts, it is 5,125 m in 21 runs on 2,593 posts, none across a ramp's
  end; the A16's verges keep their rails under the ramps. There 274 m of
  motorway edge borders green gores kerbed as islands and has none, and on
  the banks up to the bridges a post goes in up to 0.43 m at its uphill corner.
* **Thin strips.** A ground polygon thinner than 0.5 m (twice its area over
  its perimeter) is folded into the neighbour it shares most outline with
  before meshing, land into land where it can. Three BGT borders 35–40 cm
  wide side by side along a Hoek van Holland quay were narrower than any row
  the mesher lays, and the rows beside them missed their outlines: 21 cracks.
* **Objects.** One object per layer: `<Prefix>_Snelweg`, `<Prefix>_Wegen`,
  `<Prefix>_Voetpaden` and `<Prefix>_Gras`, and `<Prefix>_Terrein` for the
  ground none of them covers — bare ground, the ground under buildings, the
  water beds. The ground used to be split east and west of the middle and by
  quadrant beyond, as the hand-made file is; the modellers divide it
  themselves. `<Prefix>` is `layered.prefix`, or the area name:
  `hazeldonk_west` gives `Hazeldonk_West_Terrein`.
* **Placing things.** Trees, lamp posts and fences stand on the top of the layer
  under them: the ground on a road or lawn, plus the curb generator's raise
  (13 cm) on a walkway.

In Blender nothing holds a layer onto anything: it is the ground. The
modifiers:

| Modifier | On | What it does |
| --- | --- | --- |
| *CurbGenerator* (`TerreinLab_Kerbs_CurbGenerator`) | walkways | lays the walkway flat, runs the modellers' curb generator on it, and puts every point of the result back at the walkway's height straight below it |
| *WeightedNormal* | walkways, terrain | the modellers' shading |
| *Triangulate for export* (render only) | every layer, terrain | cuts quads the same way in every piece, so they stay matched along their shared edges |

The curb generator was made for the modellers' level outlines: on outlines
that follow the survey it threw kerb spikes — over Hazeldonk 1.5% of kerb
vertices stood up to 0.65 m off the ground, at slopes and at outline points a
few centimetres lower than their neighbours — while the same outlines laid
flat came out exact. So the modifier wraps it: the walkway goes in flat, and
every point that comes out is raised by the height of the walkway as it came
in, read straight below it. Every one of the generator's inputs is passed
through, so the modifier panel shows them as it would show the generator's
own, and the generator itself is unchanged inside it. Move the outline, or
raise a vertex of it, and the kerb follows. (It used to read the height off
the terrain under the walkway; there is none now. Carrying each outline
point's own height onto the kerb points made from it was tried and missed by
up to half a metre on steep ground, where a kerb point lands away from the
outline point it came from.)

One more thing the generator needs: every outline vertex with exactly two
outline edges. Where two footpaths touch at a single corner — common in a
city — four meet at one vertex, the generator pairs the wrong two, and the kerb
flies off: over Utrecht by 800 m, elsewhere a metre into the air. Each
walkway object is built with such a vertex split, one copy per side in the same
place, so every outline is a simple loop.

The terrain carries the aerial, seams along its edges where a layer begins
and a vertex group per layer outline (`outline_road`, `outline_motorway`,
`outline_walkway`, `outline_grass`), so *Select* on a group picks every
walkway edge at once. Every ground piece carries its surveyed heights
(`measured_z`), which *Reset terrain to survey* puts back.

**Kerbs need Blender 5.** The curb generator is built on the *Bevel* geometry
node, which only Blender 5 has. `blender/assets/curb_generator.blend` holds it
as the modellers made it, taken unchanged from their Hazeldonk file, and it is
appended into every model, so every walkway in a file shares one node group: change
the group and every kerb changes; change a modifier's inputs and only that
object's do. The pip `bpy` module the launchers install is Blender 5.2, so
this works out of the box; an installed Blender 5 is used in preference. With
an older Blender the walkways are left flat and the run says so
(`walkways_have_kerbs` warns).

The ground's settings, all optional:

| Setting | Default | What it does |
| --- | --- | --- |
| `layered.prefix` | the area name | what every ground object's name starts with |
| `layered.tolerance_m` | 0.5 | how far off the survey the checks let the ground be; under 0.15 also how far a road's rungs may be off it before a loop goes down its middle |
| `layered.square_m` | 4 | the size of the grid squares and the spacing of the points along every outline, the same everywhere, in whole survey grid squares; 8 has about a third of the faces over open ground |
| `layered.ditch_depth_m` | 0.6 | how far below its water level a ditch is cut |
| `layered.water_surface` | true | the flat water object over every BGT water |
| `layered.water_level_offset_m` | 0 | added to every water level: a tide (the survey's is whatever the tide was when it was flown) |
| `layered.harbour` | true | quay faces, jetties, pontoons, mooring posts, catwalks and fenders |
| `layered.harbour_fittings` | true | piles under jetties, kerbs, guide piles, and bollards and ladders on harbour quays |
| `layered.harbour_cranes` | true | the BGT's crane rails, and the cranes the surface model saw on them |
| `layered.harbour_containers` | true | the container stacks the surface model saw |
| `layered.guardrails` | true | steel guardrails along the motorway's verges and central reservation, `<Prefix>_Geleiderail` |
| `layered.outline_m` | 0.25 | how far a simplified outline may stray from the BGT's |
| `layered.kerbs` | true | the curb generator on every walkway |
| `layered.flush_walkways` | true | a walkway the survey shows level with the road beside it is laid as road, without a kerb |
| `layered.paving` | true | photographed paving per material, coloured from the street photos and the aerial; false keeps the flat colours |
| `layered.werven` | true | the walls between canal streets and their wharves (BGT keermuur): the ground drops at them and a brick wall with cellar doors stands on each |
| `layered.curb.*` | the modellers' own | width 0.3 m, height 0.15 m, slant, bevels, materials |

Over the Hazeldonk square kilometre the ground is 84,867 faces, 77% of them
quads, on 75,479 vertices: 4 m squares everywhere, turned 15° to the roads,
rungs across every road and loops along every verge, ditches cut in. 95% of
the 0.5 m survey is within 0.28 m of it, and 1.7% further than half a metre.
The version before, with squares up to 32 m in the far fields and loops cut
to the survey, was 61,810 faces, 58% quads, within 0.24 m on 95%: the even
grid costs faces in the open fields, which `square_m: 8` gives back (41,692
faces, a little further from the survey, and fewer of them quads). The modellers' own terrain has about 2,100
faces and is within 0.98 m on 95%. There are 4 layer objects; the walkways'
3,929 faces become 25,619 with their kerbs. The ground takes 23 seconds to
build; the whole run about 3½ minutes, and it passes all 65 checks.

Over the Hoek van Holland square the modellers commented on, the ground is
82,348 faces, 79% quads (63% before), turned 36° to the streets; 34,542 of
them are the beds of the harbour and the river, under the water object. With
`square_m: 8` it is 38,383.

Over Utrecht centre — quays, retaining walls, underpasses — the terrain was
100,657 faces. A kerb mitred round a sharp corner can stand a few centimetres
outside its band, which `layers_lie_on_the_terrain` allows up to 0.05% of the
vertices and 10 cm each. And where two footpaths touch at a single point on
the edge of the area, the kerb on the cut edge stands its own width outside
it, which the check also allows: a runaway kerb goes metres.

Not in it yet: the modellers' hand-made buildings. The buildings are
3DBAG's.

## Terrain

The ground is built from a height grid read off the survey (AHN), and laid out
as [The ground](#the-ground) describes.

**No heights, no model.** Both AHN models are needed: the bare earth for the
ground, and the surface model for the bridges, the water and the raised
squares. When either cannot be downloaded the build stops, says which one did
not arrive and exits with code 1. It used to go on without the surface model,
and the same square came out different from one run to the next. A busy server
is asked again first, up to `terrain.max_retries` times.

**Every quad is split one way, on purpose.** A quad of four heights is not
flat, so the renderer draws it as two triangles, and which diagonal it picks
moves the ground by up to half the height difference across it. Blender's export
triangulation is told to cut every quad from its first corner to its third
(*Triangulate* modifier, quad method *Fixed*, applied on export only), and the
pipeline writes each quad so that is the diagonal it wants: the one whose
middle lies nearer the surveyed ground. Every height the pipeline places
something at — a tree, a lamppost — is read off those same triangles. Bilinear
interpolation, which is what "the height between grid points" usually means, is
a surface nothing draws; on lumpy ground it put posts a few centimetres in the
air or under it.

**How the grid is made.** AHN is fetched at 0.5 m with a few cells of margin,
block-averaged onto the grid — every output vertex is the mean of the surveyed
pixels around it, not one pixel picked by interpolation — and the holes where
buildings, water and dense vegetation stood are filled inward from their edges.
Only the filled cells are smoothed; surveyed ground is left as surveyed. A
`grid_m` that does not divide the area is rounded so the spacing is never
coarser than asked. The ground's vertices take their height from that grid.

**Two surfaces, kept apart.** `TerrainResult` carries both:

| | Reads | Used by |
|---|---|---|
| `terrain.sample` | the surveyed grid, before anything was moved | buildings, bridges, and every check |
| `terrain.surface` | what the model draws: the layer at the spot, a walkway with its kerb's lift, else the terrain's triangles | trees, furniture, barriers, rails |

The split follows whether a thing is **measured against the ground** or
**placed on what you see**. A building takes its height from the survey,
because that is where the ground is; a lamppost on the footway stands on the
footway, kerb included, because that is what it visibly stands on. The checks read the
survey, because a check against the drawn surface measures the model against
itself.

## Ground surfaces

**Water is the reason this exists.** Lidar does not reflect off water, so the AHN
DTM is 73% empty over a canal against 47% on land, and the returns that do come
back scatter over six metres. The gap filler then interpolates inward from the
banks, which turns every canal into a bulge with lumps in it — the worst
geometric artifact in the model. The BGT has the outlines, so the pipeline stops
guessing: it takes a level per water from the lidar that did return inside
it, sinks the bed below that, and lays a flat surface on top.

**One level per connected water, from the surface model.** The bare-earth DTM
filters the water's own returns out and keeps mostly what stands on the water:
over Rotterdam's Maashaven 1,236 returns, nearly all moored barges, against
41,022 in the surface model (DSM), which has the water too. So the levels are
read from the DSM where the run has one (it is fetched before the surfaces
whenever water is on). And the BGT cuts a river or a harbour into polygons
where its managers' plots meet, lines that mean nothing on the water: read one
by one, the Nieuwe Waterweg at Hoek van Holland came out at −0.99 to +3.55 m
NAP, the high one off the ferries moored in it. Now every polygon's returns
are pooled with those of the polygons it touches (within 1 m), and the level
is the median of the returns from 10 cm below to 15 cm above the lowest (the
1st percentile, `SHIP_CLEARANCE_M`): the water's own returns lie within a few
centimetres of each other, and anything higher is a boat, a pontoon or a
jetty. The band was a metre at first, which let Rotterdam's barges out but
kept Amsterdam's canal boats in: they lie 0.7 m above the water and outnumber
its returns ten to one, and every canal read +0.32 m NAP against a real −0.40.
Now the main canals read −0.39 and −0.41 m. A tidal water flown at two tides
has two water peaks, and this reads the lower.
A water with too few returns takes its banks' level; one with neither takes
the median of the others, rather than being dropped and drawn as land (38,800
m² of the Nieuwe Waterweg was). `one_level_per_water` checks it.

The water runs on under bridges. The BGT cuts every pier of a canal bridge
(`overbruggingsdeel` on the ground) out of the water polygon, 38 holes and 4
notches over Amsterdam's centre; taken for islands, they were filled in from
the quays at about +1 m with the bed sloping up to them, a mound across the
canal under every bridge. A ground-level bridge part with at least half its
outline on water is now water itself, so the surface and the cut bed pass
under the deck; the piers are still built, from the deck down to the bed (the
ground as built, not the survey, so they reach into the water). A bridge's parapets are BGT walls up at the deck's level
(`relatieve_hoogteligging` 1); stood on the ground under them they were walls
from the canal bed to above the deck, closing the canal under every bridge.
A barrier above the ground now stands on the deck under it, read as the
bridges stage reads the decks (`structures.DeckPlan.at`). A deck's height is
the 25th percentile of the surface model over a 0.5 m grid inside it (trees
over a singel put 41% of one deck's readings in their crowns, and the median
followed them); read at the
corners of its triangles, a small canal bridge was six points on its edges,
water and quay, and two of Amsterdam's 43 decks fell back to a guess five
metres over the canal.

Separate waters keep separate levels: levels across one square kilometre of
Utrecht run from −0.57 to 1.00 m NAP, so a single bed taken from the median
would sit above the surface of the lowest canal and poke straight through it.
Waters that meet only outside the area can differ too: Rotterdam's Maashaven
reads +0.26 m and the Nieuwe Maas +0.86 m, flown on different days at
different tides. A lock between two waters whose polygons touch is the one
place this is wrong: both sides get one level. Each water's bed is cut
`layered.ditch_depth_m` below its own level.

Water polygons are clipped to the bbox, unlike buildings. A canal runs a long
way past the area and one Utrecht outline stretched the model 300 m beyond its
terrain. Cutting a building open would show its inside; a water surface is flat,
so trimming it costs nothing.

**Land cover** comes from three more BGT collections: `wegdeel`, plus vegetated
and unvegetated terrain, with `ondersteunendwaterdeel` for quays. Over the demo
area that classifies about 46% of the ground into eleven classes. It leaves as
`landcover.png` and `landcover.json`, a class map registered to the same bbox
as `aerial.png`, for driving materials or walkable/drivable logic in Unity.

**Roads are not one class.** The BGT knows what every road surface is for and
what it is made of, and a Dutch street is unrecognisable without both: the
carriageway is brick as often as asphalt, the cycle path beside it is red, and
the footpath is grey tiles. In the class map `wegdeel.functie` and
`plus_fysiek_voorkomen` separate carriageway, brick street, cycle path,
footpath, parking bay and tram lane. Over Utrecht centre brick carriageway
(6.8%) actually outnumbers asphalt (5.5%), and footpath is the largest class at
17% because the old centre is mostly pedestrianised. Road parts overlap at
junctions and kerbs, so they are painted in an explicit order — broad surfaces
first, the things cut out of them last — rather than in whatever order the API
returned them.

## Street detail

None of this is structurally important, which is exactly the point. A street
with nothing on it reads as a model; the same street with lampposts along the
kerb, a wall between the plots and a hedge behind it reads as a place. Everything
here shares one 25-patch atlas (the materials and the colours) and one material, so a few thousand objects cost
one draw call. Its patches are addressed with V counted up from the bottom of
the image, as Blender reads it; counted from the top, as the image is written,
every lookup read the patch from the other row — metal came out hedge green, a
green roof on every station canopy, hedges dark metal and quay walls glass.

The BGT registers far more of it than the model used to draw. These are real
counts for one square kilometre of Utrecht centre:

| BGT collection | count | drawn as |
|---|---|---|
| `paal` | 1,996 | lampposts 1058, bollards 918, sign posts 16, **flagpole 1** |
| `scheiding_vlak` | 1,450 | walls 1330, quay walls 120 |
| `scheiding_lijn` | 1,563 | fences 1174, walls 332, quay walls 36, noise barriers 4 |
| `straatmeubilair` | 217 | benches 148, **playgrounds 50, art 8, ad columns 6, shelters 3, monument 1, picnic table 1** |
| `gebouwinstallatie` | 114 | **entrance steps 55, awnings 53, stoops 6** |
| `overigbouwwerk` | 82 | **transformer housings 6, canopies 4, open sheds 2** |
| `kast` | 69 | **electrical cabinets 51** |
| `bak` | 41 | **waste collection points 41** |
| `mast` | 40 | **tram catenary masts 40** |
| `vegetatieobject_lijn` | 34 | **hedges 34** |

Bold is what was being fetched and thrown away. The walls and fences are the
bulk of it — three thousand objects that divide one plot from the next, without
which a street is a row of buildings standing in a field. The quay walls matter
more still: an Utrecht canal without its wall is a trench.

### More than one municipality registers

What a municipality puts in the BGT differs a great deal. Rotterdam registers
litter bins, roll containers, parking meters, cameras, direction signs and 245
lights hung on facades in one 600 m square; Utrecht registers none of those.
All of them are drawn now where they exist, with a shape of their own, and two
more sources fill in behind the BGT:

| Source | What it adds | Utrecht centre km² |
|---|---|---|
| NDW charging point register (CC0) | public charging points, one pillar per two connectors | 39 locations |
| OpenStreetMap (ODbL) | bicycle racks with their capacity, litter bins, post boxes, artworks, bus stops, cameras, information boards, fountains | 166 bins, 37 racks with 500 bicycles, 20 cameras, 10 bus stops |
| OpenStreetMap cafes and restaurants with `outdoor_seating` | a terrace in front of the facade: tables, chairs, a parasol and a planter at each end | 22 terraces round the Neude alone |

An OpenStreetMap object is kept only where the BGT has nothing of the same kind
within a few metres (`furniture.OSM_WANTED` gives the radius per kind), and only
outdoors: one inside a building footprint is in a station hall or a garage. A
mural is an artwork but not one that stands in the street; an underground
bicycle garage is bicycle parking but not one you see. Positions from NDW and
OpenStreetMap are an address or a mapper's click, so one that lands on the
carriageway is moved to the kerb.

**Every piece faces its street.** The nearest NWB section or OpenStreetMap road
within 25 m decides it: a bench runs along the road with its back to the
houses, a lamppost's arm reaches out over the carriageway, a bicycle rack runs
along the kerb with the bicycles across it, a sign's face looks along the road.
A BGT light point within 1.5 m of a facade hangs on it as a wall lamp. Where no
road is near, a piece is turned at random, as everything used to be.

Bicycles are capped at `furniture.max_bicycles` (1500): near a station
OpenStreetMap counts racks by the thousand, and every bicycle is about eighty
triangles.

**A fence carries no height; a wall does.** The BGT surveys where a barrier is
and never how tall. A fence is thinner than the half-metre height grid can see,
so its height comes from a table by type in `barriers.LINE_STYLES` and
`AREA_STYLES`. A wall on the ground is measured off the AHN (`src/walls.py`):
the surface model over its footprint less the bare earth round it, and a row of
`walls.WALL_CLASSES` for a tree bench, a pond rim, a ramp's retaining wall or a
wall at a step. A wall the ground drops at (`profiles.holding_walls`) is drawn
as wide as that drop, its foot on the lower side: the drop is its face. The
wall that holds the yard of Utrecht Centraal 3.6 m over the path beside it
stood on the middle of the drop, with a metre of bare earth under its foot.
`barriers.heights` overrides any of them by name.

Three things about the geometry are worth knowing:

- **A barrier is a closed prism, never a plane.** A line is swept: offset either
  side by half its thickness, both edges draped, top and both ends closed. A
  fence is 6 cm thick and a wall 24, and neither is zero — a zero-thickness wall
  is a hole from one side in anything with backface culling on, which is every
  engine.
- **Vertices go where the ground bends, not every two metres.** Cutting each
  line at a fixed step holds straight lines straight at full price: 203,020
  triangles against 88,324 for the same walls followed to 5 cm. The survey's own
  vertices are anchors and always survive, because those are the shape of the
  fence rather than the shape of the ground under it.
- **A polygon follows the ground between its corners, where it bends.** A
  survey draws a 30 m wall as a four-vertex rectangle, and sampling only at the
  corners leaves the base a straight chord over whatever the ground does in
  between: one ring edge in five departed from its chord by more than the 15 cm
  embed, and the worst by 3.9 m. The outline is now draped like the lines are —
  a vertex only where leaving it out would let the base leave the ground by more
  than `barriers.drape_tolerance_m` — rather than cut every metre, which held
  straight walls straight at a hundred triangles each. Over Utrecht Centraal the
  barriers went from 197,613 triangles to 94,743.
- **The top of a wall is a ladder of quads.** Earcut fanned a wall's top from
  one corner to every vertex along the far side. A strip-shaped outline (2.5
  times longer than wide) is now capped by walking both long sides from one end
  to the other: each step is a rung across, and where one side has a vertex the
  other lacks, the other gets one opposite it (on its side wall too, so nothing
  hangs off an edge). Any other top — an L, a curve — is filled the way the
  ground fills a face, a constrained triangulation paired into quads, rather
  than by earcut, which clips ears in order and left a fan of slivers on every
  curved awning. Every side and every rung is written as a pair of triangles
  that the Blender stage joins back into one quad.
- **Every barrier faces out.** The survey does not promise which way round it
  drew an outline, and a wall drawn clockwise came out inside out — black in a
  lit viewport, invisible with backface culling. Outlines are now turned
  anticlockwise (holes clockwise) first, and the ends of a swept wall, which
  faced into the wall on every run, face out.
- **A polygon's base is sampled per vertex.** One height for a whole outline
  fails exactly where these objects live — a quay wall runs along a canal bank,
  the steepest ground in a Dutch city — and on a test surface a single median
  buried one end of a wall by 0.65 m. Awnings are the exception: they hang off a
  facade at one height, so they stay flat, keep only their corners, and are
  taken from the *highest* ground under their footprint, not the median. The
  median looks like the fair choice and is not: an awning whose footprint
  straddles a slope ends up half buried, by 1.43 m on the Gelderland square. Too
  high at one end is a thing nobody notices; underground is not.
- **A canopy takes its roof from the survey.** `overkapping` is anything from a
  bicycle shelter to the roof over a station's platforms, and its old fixed
  2.6 m put the platform roof at Utrecht Centraal a few metres over the
  platform. The AHN surface model sees the roof: its median reading inside the
  outline, a metre in from the edge, between 2 and 30 m above the ground, is the
  top. Where under 30% of the outline gives such a reading — glass, a mesh roof
  the laser went through — the fixed lift is kept. A canopy the survey sees on
  several levels is not laid flat at all: Utrecht Centraal's is one 3.5 ha
  outline that the survey reads anywhere from 7 to 26 m NAP, the hall roof high
  over the tracks and the platform roofs beside it. Where the readings spread by
  more than 2 m, the roof is a slab draped on the survey on a 4 m lattice — the
  ground's own constrained fill, quads where they fit — closed all round. And a
  canopy stops where a building starts: its outline ran over the station hall,
  whose own roof the survey reads at the same height, and the two flickered
  through one another. The buildings' footprints are cut out of it first.
- **A slot down a roof is bridged.** Two platform roofs at the north end of
  Utrecht Centraal have a slot about 4 m wide down their middle, and there the
  survey sees down to the platform, 4 m under the roof. That spread their
  readings as far as two roofs on two levels, so they were draped, and dipped
  into the slot at every lattice point: crumpled foil. The roof is now read on
  a 1 m grid, and a cell with roof higher than itself within 8 m on both sides,
  along any of four lines, is lifted to the lower of the two. Both roofs came
  out flat at 9.4 m, and the flat roofs' median uses the same readings, so a
  slot no longer pulls a roof down either. Both sides, not just near: a plain
  closing (the highest within 4 m, then the lowest of those) also filled a dip
  open to the edge, and lifted an awning three metres deep to the roof of the
  building it hangs off, which the survey reads along its back edge. For the
  same reason the test for draping reads only the cells a metre in from the
  edge, like the flat roof's median always did: on its edge cells alone, a
  narrow awning was draped up the facade behind it.
- **Corners are matched to the micrometre.** The survey's own corners were
  found among the draped points with numpy's default *relative* tolerance —
  metres at RD coordinates — so a small wall lost every corner but one and came
  out as a point, and a fence could lose the corner it turned at. The same
  comparison closing a ring is fixed in the surfaces, bridges, road network and
  rails code too.
- **A fence is see-through.** It gets its own alpha-clipped material and a
  palisade texture that tiles along the run — about two thirds open, so the
  uprights read as uprights. Drawn as a solid slab a railing is a hoarding, and
  a fence and a hedge come out the same object. `barriers.fence_tile_m` sets how
  long one tile is; the texture maps once over the height, so every fence gets
  its top rail wherever that height falls.

Over the demo square kilometre that comes to 2,799 objects and 88,329 triangles,
with no non-manifold edges and no degenerate faces. They arrive as one object per
type — `Barriers_fence`, `Barriers_quay_wall`, `Barriers_hedge` and so on — so a
designer can hide the fences to see the plots, or swap the hedge material,
without selecting anything by hand.

**A word on why this is not Google Earth.** Google's 3D is photogrammetry: a
mesh reconstructed automatically from oblique imagery, which has hedges and
flagpoles in it because it does not know what anything *is*. That is also why it
cannot be used here — no semantics, no separable objects, trees fused into
rooflines, topology far worse than anything in this pipeline, and a licence that
does not permit extraction. What is above is the other route to the same
density: every object is a known thing, in a named group, that a level designer
can take apart.

### Werven: the wharves and the cellar walls

Along Utrecht's Oudegracht the street runs four metres over the water, the
houses on one side and an iron railing on the other, and below the railing a
second street: the wharf at the waterline, with the cellars under the street
opening onto it. Round the Ganzenmarkt the survey has the street at 5.1 m NAP
and the wharf at 1.2 m. The layered ground, reading a 4 m grid, made a bank
of it, a slope from the street to the water, and the wharf was gone.

The BGT draws the wall that holds the street up: `kunstwerkdeel`, plus-type
`keermuur`, a strip 0.29 m wide (the median of 49 round the Ganzenmarkt) in
pieces of about six metres, one per cellar (`src/werf.py`). Each strip on the
ground is

* a region of its own in the layered ground, widened 0.16 m either side so
  the mesher keeps it, its edge on the street side at the street's height and
  on the wharf side at the wharf's, each read from the half-metre survey just
  beyond it: the ground drops at the wall;
* a wall standing on it, from just under the wharf to flush with the street,
  brick, an arched cellar door and an arched window to every six metres of
  it (`<prefix>_Werfmuren`, its texture `werf_wall.png`). Its foot is the
  lowest of the wharf within 3 m: round a corner beside a bridge one point
  read the canal and the next the street, and its foot went up and down with
  them;
* the fence the BGT draws along it is the railing at the street's edge, hip
  high and on top of the wall (`barriers._on_the_wall`). The ground drops under
  the width of the wall, and read there the railings along the Oudegracht hung
  ragged halfway down it.

Steps down to a wharf run along the wall and no longer stand on it. Strips at
level -1 are walls too: the cellar wall carried on into a bridge and the
walls of the wharf's passage through it. Left out, the street sloped down to
the wharf beside every bridge. `layered.werven: false` leaves the walls out
and the ground as it was.

### Beyond the BGT: OpenStreetMap, Mapillary and the survey

What makes a square a place is mostly what no register keeps. Three sources
fill in round the BGT's own street furniture (`src/street_objects.py`):

* **OpenStreetMap** (`src/osm.py`), read from the main API in cached tiles of
  0.004°: benches, bins, bicycle racks with their capacity, fountains, post
  boxes, statues and memorials, terraces and steps. © OpenStreetMap
  contributors, ODbL, credited in `ATTRIBUTION.txt` when used.
* **Mapillary's map features**, with the Mapillary source on: what its
  detectors found in several photos and placed by triangulation. Shop signs,
  bins, bike racks, benches, traffic signs, manhole covers, lamps.
* **The survey**, for heights: a statue is as tall as the surface model within
  half a metre of it, less the ground in a ring round it (the bare earth has a
  hole where the statue stands).

They merge by trust: the BGT first, OpenStreetMap where the BGT has nothing
of the same kind close by, Mapillary where neither has, each kind with its
own distance (4 m for a lamp, 1.2 m for a bollard in a row). A ground object
just inside a building is moved out to the wall and one deep inside is left
out. Shop signs hang on the nearest wall: store and advertising signs flat
on it at the top of the shop front, banners out on a bracket. Mapillary's own
direction for a sign does not tell them apart: round the Ganzenmarkt 88 of
163 point more than 60° off their wall, the way the cameras looked. A street
light Mapillary places within 2 m of a facade is a lantern on that facade,
which is how the old centres are lit: 33 of the 52 it found beyond the BGT's
63 lampposts round the Ganzenmarkt.

**Terraces** (`src/terraces.py`) come from OpenStreetMap. An outlined one
(`leisure=outdoor_seating`) is filled with tables and chairs on a 2 m grid
turned to its long side, parasols over every other table. A café, bar or
restaurant tagged `outdoor_seating=yes` with no outline gets a row of three
along its own facade, where the BGT says there is paving in front that is not
asphalt, water or a yard. The row ends in a planter at each end, square to
the facade, like the side screens of a real terrace. A planter is left out
where it would stand off the paving or too close to the next café's table or
planter.

**Steps** (`src/stairs.py`) are cut into treads: the BGT's flights of public
steps (*voetpad op trap*), OpenStreetMap's `highway=steps` where the BGT has
none, and the BGT's stoops. A flight climbs along its outline's long side;
the survey, read just beyond each end, says which end is up, and the ground
as drawn at the two ends says how far, one riser of about 17 cm per tread,
the top tread level with the ground above. The treads go down to the ground
under each corner and no further. A flight steeper than 51° is the quay wall
beside it read as the flight, and one the drawn ground does not climb with
would be steps up to nothing or steps buried in it: both stay flat. A stoop
climbs to its building, as high as the surface model sees its landing, three
steps where it cannot, and stays the block it was on ground that slopes more
than 40 cm under it.

| Setting | Default | What it does |
| --- | --- | --- |
| `furniture.osm` | true | OpenStreetMap's street objects, terraces and steps |
| `furniture.terraces` | true | café terraces from OpenStreetMap |
| `furniture.mapillary_objects` | true | Mapillary's detected objects, when the Mapillary source is on |

In the villages these are most of what there is. Westerwolde and
Súdwest-Fryslân register no street furniture in the BGT at all, so Bourtange
and Hindeloopen had bare streets; OpenStreetMap has 20 benches, 8 bins,
3 terraces and 26 flights of steps in Bourtange, and Mapillary 44 photos and
10 objects. Hindeloopen has 7 mapped objects and 29 detected ones.

## Traffic signs

The BGT registers a traffic sign as a post and nothing more, and rarely at
that: over one square kilometre of Utrecht centre it has 16 sign posts. The
same square has 696 signs on about 570 poles. Those come from the **NDW
traffic sign register**, the national register of every sign on every Dutch
road, which NDW (Nationaal Dataportaal Wegverkeer) builds by driving the roads
with cameras and publishes as open data: the sign's RVV code, the number on
it, the plates under it, which way it faces and which road section it
belongs to. `src/signs.py` reads it; `src/sign_faces.py` draws what is on
each sign.

| | count in the Utrecht square |
|---|---|
| BGT `paal` / `verkeersbordpaal` (a bare post) | 16 |
| BGT `bord` / `verkeersbord` | 3 |
| NDW signs | 695 |
| on poles, rebuilt from the records | 564 |
| overhead | 16 |
| with plates under them (onderborden) | 310 |
| distinct RVV codes | 50 |
| no code (`onbekend`) | 46 |

**The register is read per municipality.** NDW's API has no bbox filter, so
the run asks PDOK which municipalities the square touches and reads each one
whole: Utrecht is 31,236 signs and 18 MB. It is kept under `work/_ndw/` for
`signs.cache_days` (30), shared by every area in that municipality, because NDW
rebuilds the register monthly. A square on a border reads both, and a sign on
the boundary that both registers list is drawn once.

**Each sign is turned to its own road, not to the register's bearing.** The
bearing is rounded to the compass: 94% of Utrecht's are exactly 0, 90, 180 or
270, so a sign on a street at 30 degrees would stand a third of a right angle
off its road. What the bearing does say is which way the traffic it addresses
drives. Measured over the square, 453 of 459 signs with a road section have a
bearing within 45 degrees of that section's direction, and 69% of them stand
on the right of it, as Dutch signs do. So the face looks back down the road,
and the exact angle comes from the NWB section NDW links the sign to: along
it where NDW says `FORTH`, against it where it says `BACK`. A sign with no
section takes the nearest road within `signs.road_search_m`, the bearing
choosing which way along it. Over the square that is 564 signs turned by their
own section, 128 by the nearest road and 3 left on the rounded bearing.
`signs.json` says which, per sign.

**Poles are rebuilt from the records.** Two signs on one pole are two records
a few centimetres to a metre apart, and nothing in the register says they share
a pole. Records closer than `signs.pole_merge_m` (0.5 m) are joined, chained,
so five signs strung along a kerb are one pole whatever order they arrive in.
Over the square that is 564 poles, with up to five signs on one.

**A pole is stacked from the top, and stands clear underneath.** Signs facing
the same way share a stack, in the order the RVV puts them: priority (B) first,
then speed (A), prohibitions (C), and so on, each followed directly by its own
plates. Two stacks facing opposite ways hang back to back at the same heights.
A stack at an angle to another goes below it, where the two cannot pass through
each other. The whole column is then lifted until the lowest plate is at
`signs.clearance_m` (2.2 m), so a cyclist passes under it.

**Sizes are the regulation's series, not measured.** Nothing in the register
says how big a sign is. A round sign is `signs.size_m` (60 cm) across, a
triangle half as wide again (90 cm), a square as wide as the disc, and the
plate under a sign as wide as the sign. Like the barrier heights, these are
assumptions kept in one place.

**Overhead signs hang where the register cannot say.** `placement: ABOVE`
means a sign over the carriageway, on a span wire, a gantry or the face of a
bridge, none of which the register describes. They hang from a short hanger at
`signs.overhead_clearance_m` (4.6 m). A height limit (C19) hangs just above the
limit it shows, because that is where the bridge it is fixed to is: a C19 for
3.5 m at 4.6 m would be inside the deck.

**A pole stands where a pole can** (`src/sign_poles.py`). The register has
each sign where the survey car saw its plate. Over the Utrecht square 41 of
751 poles stood where no pole can: the bike-parking bans on two canal
bridges are recorded on the parapets' outer edge, and one stood in the canal
and four on the wharf under a deck; others stood in a garden wall, in the
crown of a retaining wall or inside a shop. A pole within 0.5 m of a BGT wall, fence, railing or
quay wall, or of a deck's edge, is fixed to it: 0.15 m off its face, on the
side the sign serves. That is the deck for a sign recorded on a bridge, the
path under a viaduct for one recorded under it, and of two sides more than a
metre apart in height, the upper one. Any other pole in the water, a
building or a wall moves to the nearest free ground within 1.5 m, or is left
out and counted. A pole on a carriageway moves off it, to the nearest free
ground within 6 m: a car, bus or tram lane, a cycle path, a parking bay, a
driveway, track or a level crossing (`KEEP_OFF`). Over the Utrecht square 61
poles were recorded in a lane, the no-entry sign on the car park's ramp
among them; none is left there, and none was left out. A pole that stands
against a building's front or a wall at its own level, within 0.2 m, stays:
that is an old street with no pavement, or a bridge whose road runs up to
its parapet. Each sign moves with its pole, so `signs.json` has it where
it is drawn.

**A pole on a bridge stands on the deck, unless it is under it.** A deck's
outline covers both the road on the bridge and, for a viaduct, the road under
it. The BGT ground where the pole stands settles which: ground at
`relatieve_hoogteligging` above zero and none below is the bridge; a street or
a path at zero and none above is the road under it; with no street or path
under the deck, only the canal or the bank, it is the bridge. Where the BGT
has ground at both, the nearest road surface's level decides.

**The BGT's own post goes where NDW has the pole.** A BGT sign post within 3 m
of an NDW pole is the same post, and drawn twice it was two poles side by side,
one with nothing on it. Posts with no NDW pole near them stay, as the plain
proxy they always were. Over the Utrecht square that is 2 of the 16 dropped.
The other 14, eight of them traffic-light poles, are 30 to 90 m from any NDW
sign, along one road in the south-west of the square where the register has
nothing. It is not complete, and that is where the BGT still helps.

### What is on each sign

**The artwork is the RVV's own, from Wikimedia Commons.** The signs are an
appendix to a regulation, and a regulation carries no copyright in the
Netherlands (Auteurswet article 11), so Commons publishes every one as a
public-domain SVG named `Nederlands verkeersbord C2.svg`. The run fetches
Commons' own PNG rendering of each from `upload.wikimedia.org`, at an address
derived from the MD5 of the file name, rather than the SVG: no SVG renderer to
install, and no API, which is rate limited per address and refuses a shared
office or cloud address after a request or two. One request a second; a 429
waits as long as Commons asks; three refusals in a row and the rest of the run
draws its own. Everything fetched is kept under `work/_signs/` for every later
area, and a name Commons does not have is remembered so it is not asked for
again.

**Whatever cannot be fetched is drawn.** Offline, or rate limited, a face is
drawn from its code: the right shape and colours, the number on a speed or
weight sign from NDW's black code (`30`, `3,8 m`, `2 t`), STOP on the octagon,
a P on the parking signs, and no attempt at the pictograms. From across a
street that reads as the sign. The validation report says how many were drawn
and warns when none came from Commons. A speed sign's own number is also
painted onto the Commons art, which has one A1 with a sample number on it.

**Plates carry their text.** NDW records what an onderbord says,
"uitgezonderd", "ma t/m za 08.00-18.00 uur", "opladen elektrische voertuigen",
and each distinct text is drawn as a white plate with a black edge. A plate
NDW recorded as unreadable stays blank. Half of Utrecht's plates say ten
characters or fewer and one says 258, so a plate takes as many lines as its
text needs, up to six, and grows taller rather than dropping words. A few texts
in the register were stored as UTF-8 read as Latin-1, some twice over ("bij
groen één auto" arrived as a row of accented capitals); they are decoded back
when read, and a pictogram NDW writes as `[[bus]]` is printed as its name.

**One atlas, cut to each outline.** Every face goes into `signs.png` with
real transparency round it, on an alpha-clipped material `M_signs`: a round
sign is a disc, not a square. Its back is the same outline in bare aluminium,
one cell per distinct outline, so a few backs serve every sign. The whole
layer is one object, `TrafficSigns`, in one collection, at one draw call.

`signs.json` beside the model lists every sign with its code, the value on it,
its plates and texts, its facing as a Unity Y rotation and what that facing
came from, for a simulation that needs to know what the signs say.

## Lights and road markings

The BGT draws the carriageway and stops there. A street built from it alone is
grey from kerb to kerb, and the only trace of traffic on it used to be a handful
of blank sign posts. The signs are the signs stage's ([Traffic signs](#traffic-signs)).
Over the Utrecht centre square kilometre the registers below hold the rest,
and all of it is now in the model:

| What | Source | In the square |
| --- | --- | --- |
| Lane counts, crossings and how they are marked, speed humps | OpenStreetMap (ODbL) | 570 m of lane line, 15 crossings, 23 humps |
| Signal poles | BGT `paal` | 8, plus 11 placed at junctions OpenStreetMap tags as signalled |
| Manholes and gullies | BGT `put` | 1074 and 2005 |

**Lane lines** are not surveyed by anyone. OpenStreetMap has the lane count,
and the BGT has the kerbs, so a line is put where the count says it must be:
the carriageway is measured kerb to kerb at every dash and divided by the
number of lanes. Where the measured width is not what that many lanes need —
at a junction, a bus bay, a flare — the dash is left out, which is why the
lines stop at a junction instead of running across it. Ways tagged
`lane_markings=no` get none.

**Crossings** are painted as OpenStreetMap tags them: a zebra as half-metre
stripes from kerb to kerb, a signalled crossing as two dashed lines. A speed
hump gets the row of white blocks on its ramp.

**Give-way teeth and stop lines** are in no register, but the signs that
require them are, and the signs stage has placed them. Every B6 gets a row of teeth across the lane it governs, at
the sign, pointing at the driver; every B7 a line. On a carriageway wide enough
for two directions that is the right-hand half.

**Traffic lights** stand on the BGT's `verkeersregelinstallatiepaal` points,
which used to be drawn as one more blank sign post, and face the traffic that
has the pole on its right. Not every municipality surveys them, so a junction
OpenStreetMap tags `highway=traffic_signals` with no surveyed pole within 30 m
gets one pole per approach, on the kerb, six metres back from the middle of
the junction. An approach is a way bringing traffic in: a road that ends at
the junction brings it one way only. Every approach gets a solid stop line
across its lanes, a metre and a half before the light.

**Parking bays** get white lines between their stalls. The BGT draws a row of
bays as one polygon, so the polygon's own shape decides how the stalls run:
nose to tail in a strip by the kerb, side by side across a deeper bay, back to
back in a car park. 1616 stall lines in 219 bays over the Utrecht
square.

**Road symbols** are textured quads with transparent surroundings, in their
own object `RoadSymbols` with an alpha-cut material: a bicycle every 50 m on
each BGT cycle track that NWB or OpenStreetMap runs a cycle path along, and
"BUS" on bus lanes. A track wide enough for both directions gets one each way,
on the right-hand half.

**Hydrants** are under the pavement in the Netherlands: a small lid with a
yellow frame round it, from the BGT's `brandkraan / -put` points, 188 of them
over the Utrecht square.

**Manholes and gullies** lie flat on the road where the BGT has them, the
gullies turned along the nearest road.

`traffic.json` lists every light and crossing, in RD and in the model frame
(`signs.json` the signs). The meshes
make the FBX look right; the list says what each thing is, which is what a
traffic simulation needs, or a swap for your own prefabs.

What this does not have: turn arrows, edge lines, cycle-lane colour and the
markings of parking bays. OpenStreetMap carries `turn:lanes` on six ways in the
square, too few to be worth a pictogram yet. Outside the Randstad the lane
tagging thins out, and a road with no lane count gets no lines.

OpenStreetMap is read from its main API rather than Overpass, which office
proxies refuse often enough that a run could not depend on it, and from the
same cached tiles as the street objects (`src/osm.py`): one download for
both. These sources are soft: when one is not answering, the run says so and
builds the rest.

## Bridges and tunnels

The parts of the ground that are not the ground. Until now both were dropped:
tunnels skipped outright, bridges draped onto the surface, which sank the
Erasmusbrug into the Maas.

**A bridge can be measured.** BGT `overbruggingsdeel` comes split into `dek` and
`pijler` — the deck and the piers holding it up, as separate polygons — and a
deck is a hard surface, so the AHN *surface* model sees it where the terrain
model, which is bare ground by definition, does not. Over a square kilometre of
the Maas the DSM returns a reading on all seventeen decks. The height is the
25th percentile over each deck rather than a point sample, because the DSM also
caught the railings, the gantries, the trees leaning over it and whatever was
driving across when it was flown, all of it above the deck.

**A canal bridge is a hump.** A deck over water is part of
[the streets' sheet](#the-streets-sheet): it stands at the height the surface
model read over the water and bends down to the street at each end, and the
street bends up to meet it. The singel bridge at the Maliebaan stood flat
0.7 m and 0.9 m above the streets at its two ends, a step up onto it. An end
that leads onto water is left free, and a bridge in several parts is one hump,
because the parts are tied to each other. The railings, the parapets and
whatever else stands on the deck follow it. Piers are extruded from the deck
down to whatever they stand on. A deck that carries track takes its top from
the track's bed instead, and a bridge built without the sheet still eases
down to its streets (`decks.deck_profile`). Such a deck is one plane through
its beds, and a bridge that turns as it climbs is none: where the beds leave
the plane by more than 5 cm the deck is cut in two, each half a plane of its
own. In one piece, the tram's bridge beside Utrecht Centraal stood 11 cm over
one track's bed where it meets the street, and the rails stepped 15 cm there.

**The street up to a bridge is the street.** AHN files a canal bridge's ramps
with the bridge, so the bare earth has a hole three to five metres into each
street beyond the deck. The hole was filled in from all round, the canal
included, and every street sloped down toward the water right where it met
the deck: at the Maliebaan from 3.3 m to 1.5 m, a ditch in front of each end.
The ramps are now laid to the sheet (`street_sheet.lay_grid`), which crosses
the hole from the street's own slope to the deck's. The ground beside the
street, where the survey saw nothing either, is drawn in from the sheet and
from the readings round it, with the water left out: the ground drops to the
water at the quay, not in front of it. What lies under a raised deck, over a
tunnel or on a flight of steps to an underpass keeps the height it had.

**A deck is a slab.** It was its top alone, a sheet laid over the canal. From
the water, from the quay and from a car under a viaduct a bridge is mostly its
edge and its underside. Each deck now has an underside `deck_thickness_m`
(0.8 m) below its top, and sides round its outline between the two. The BGT
splits a bridge into parts, one per carriageway or span; where two parts meet
level no wall stands between them, and where one is higher the step is drawn.
The surface model sees only the top, so the depth is chosen: an Amsterdam canal
bridge is about 0.6 m at its fascia, a concrete viaduct 1 to 1.5 m. Piers stop
under the slab.

**A canal bridge is a body.** A deck used to be a sheet at one height: from
the water a slab floating over the canal, its ends a step off the street.
Now (`structures.bridge_bodies`) each deck over water is cut into 0.4 m strips
across its span, and each point given a top, the deck's level or the ground
as drawn where that is higher, so the deck meets the street at the street's
own height; and an underside: over the water an arch, springing 0.3 m above
the water at the quays to 0.9 m under the deck at its crown; over the land
the body goes down into the ground, an abutment; and where the BGT draws a
passage under the bridge (`tunneldeel` at level -1, a wharf going through
it) 2.5 m over the passage's floor. The sides and the arch are brick, the
deck the paving the BGT gives the street on the bridge. Where the pavement on
the deck ends in a needle, or leaves a slit beside the street's, it has no kerb
(`deck_storey._flat_at_sharp_corners`): the kerb's mitre ran 58 m up a slit of
2 cm. A pier in the canal
(BGT `pijler`) splits the arch: the two bridges over the south Oudegracht
stand on one mid-canal, so each has two arches landing on a brick pier.
A side across the street, where the edge of the area cuts a bridge, is in
pieces of 2 m, so it follows the street's fall from its middle to its sides.
Over more than 30 m of water it is a beam bridge: a slab 0.9 m thick. A tunnel part under a deck
is that passage, and no longer a road tunnel eighteen metres deep.
`structures.bridge_bodies: false` keeps the flat deck.

**The ground under a bridge is the ground beside it.** The bare-earth survey
cannot see under a deck: it is drawn in from the streets at either end, a
ridge at street height across the canal, and the ground built on it put the
wharf four metres up under every bridge and a mound in the canal's bed. Under
a deck over water the ground is read beside the bridge, along the water, both
ways: the wharf under it is the wharf beside it, and where the two sides
disagree the lower wins, so a wharf that goes under the bridge stays open.
Water under a deck stays under the water surface, and so does water within
3 m of one: the survey's ridge spills past the deck's outline, and a point
in the canal beside a bridge on the Oudegracht stood at 1.8 m, its faces a
shoal across the water under the arch.

**The ground stays 0.3 m under a deck over water.** At an abutment the two are
at the same height, and the ground would show through the road. It goes down
just inside the deck's edge (`deck_storey._let_down`), also under a deck too
narrow to have a corner of the ground under it alone, such as the 3 m ends of
the viaduct over the Maasdeltatunnel's ramp. `the_ground_stays_under_the_decks`
warns where ground still comes through any deck, over land included. What lies
2 m or more under a viaduct is seen from under it and keeps its own layer, and
a wall on the ground that passes under a deck stays in the deck's thickness
(`barriers._under_decks`): the walls of the Maasdeltatunnel's ramp stood half
a metre high across the road on the viaduct over them.

**A deck over land is a plane for each thing on it** (`src/raised.py`). A
canal bridge is one deck at one height; Utrecht Centraal is not. Its decks
carry squares at 10.3 m, a footbridge at 12.1 m, viaducts at 4.4 m, and the
flights of steps between them, and one height per deck, read at the 25th
percentile of a surface model that also saw the hall roof, the canopies and the
trees, put railings 24 m up and piers 34.6 m tall. Now each road, path and
square the BGT draws on a deck over land (`relatieve_hoogteligging` above 0,
no water under it) is a piece of its own, and so is what is left of the deck
round them. Each piece gets the plane that fits the surface model's readings on
it: planes through three readings at random, scored by the readings on them
less twice those more than 0.3 m under them, so the floor wins over the roof
over it even where the roof has more readings. A piece too big for one plane
(the Stationsplein) is cut in two, up to three times. Nothing is read under an
awning, a canopy or a building's roof. A piece nothing reads takes the level
of the pieces it touches, then its deck's reading as a whole in the open air,
then the nearest piece within 40 m. A strip along a piece, no wider than 5 m,
takes that piece's slope as well: the kerb along a bridge that climbs 2 m was
level, a metre under the deck at one end and a metre over it at the other.
Pieces that meet within 8 cm meet at one
level, their corners are welded, and where one is lower its side is drawn as
a step, down to 2 m. Over the square kilometre round Utrecht Centraal: 27
decks over land in 250 pieces, 122 measured, 80 from what they touch, 5
guessed; the decks' tops run 1.3 to 14.8 m. `structures.deck_planes: false`
builds every deck whole, as before.

**A flight of steps is treads.** A path the BGT calls a stair (`voetpad op
trap`) climbs from the piece at its foot to the piece at its head, along the
outline's axis nearest the way the survey climbs, in risers of about 17 cm,
each tread a block of its own (the `stairs` kind of `Structures_*`). An end
reads the piece beyond it only where that agrees with the stair's own climb:
from the Moreelsebrug's stairs the footbridge itself, overhead in plan, read
as the foot. Where a foot reads lower than the ground, the ground is the foot.
Over Utrecht Centraal that is 36 flights, the big stair down to the
Jaarbeursplein from 2.5 m to 10.3 m among them; 19 that climbed nothing the
survey could see, or impossibly steeply, are left out.

**A deck under a roof is the building's.** What a building's roof covers is
cut out of a deck over land, and a deck with half of it or more under roofs is
not built at all: the passage through Hoog Catharijne over the
Catharijnesingel, read off the shopping centre's roof at 23 m, was a bridge on
piers 34 m tall with a railing in the sky. The building and its passage (see
[Under a building](#under-a-building)) are that bridge. What of such a deck is
out in the open is still a bridge: each piece the roofs leave, wider than
1.2 m and 4 m² or more, is a deck of its own (`decks_under_a_roof_open_ends_kept`).
Left out with the rest, the walkways at either end of Hoog Catharijne, 194 and
287 m², were gone, and its bridges ended in the water. Such a piece takes the
height of the street it lands on, read along its edge off the water. The survey
over it and the streets' sheet both see the floors that hang over it: read
from them, the walkways stood 20 m over the canal. A pier under no deck,
or under one left out, is left out with it. The hall's awnings over the
concourse, a hectare of them, are read off the survey as the roof they are
(`awnings_read_as_roofs`), not hung 2.4 m over the floor.

**A bridge part with no type above the ground is a deck.** The railway's own
viaducts at Utrecht Centraal are `overbruggingsdeel` at level 1 with no
`type_overbruggingsdeel`: left out, the track on them lay on the ground and the
road under them ran into a bank. Track over a viaduct now lies on the deck as
it is built, rather than on the surface model's cell under it, which is as
often a train or a wire (`tracks_on_a_deck`).

**The ground under a viaduct is the road under it**
(`structures.fill_under_decks`). Under a deck over land the bare-earth survey
sees no ground, and where the deck is wide and open it reads the deck itself
as the ground: on the squares over Utrecht Centraal's bus station four
readings in five were the deck, 10.3 m up. The grid filled the rest from all
round, which is the embankment at both ends: the road through the underpass
under the track ran into a bank 5 m up, and the square stood on a mound. Now,
before the roads are laid, every grid node under a deck over land, or under a
road or square the BGT draws above the ground over one at it, is read again.
A survey reading counts as ground only where the surface model stands at
least 1 m over it and the deck the survey read within 15 m does too; under a
tree or a lamp on the deck the first holds and the second does not. Every
other node takes the height of the road, path or verge at ground level there,
from that part's own surveyed ground beside the deck, eased so it slopes from
one side to the other. What no such part reaches is filled from round about,
from surveyed ground at ground level only: the square on the bus station's
roof, which the survey also reads as ground, is no ground to fill from. Over
the same square kilometre that is 41,000 nodes, 8,100 of them where the survey
read the deck; a road through an underpass under the railway came down from
4.6 m to −1.3 m, the bus lane under the viaduct from 4.5 m to 0 m.
`structures.ground_under_decks: false` leaves the ground as the grid filled it.

**A wall on a bridge is its parapet.** The BGT draws the parapets of the
Utrecht bridges as walls (`muur`) at level 1, with no height, and a wall is
two metres: every bridge over the Oudegracht stood boxed in between brick
walls a head taller than the people on it. A wall on a deck is a parapet of
1 m now (`barriers.heights.parapet` changes it), and a fence on a deck is a
railing of 1 m (`barriers.heights.railing`): at a fence's 1.8 m every deck and
stair at Utrecht Centraal was caged in bars a head taller than the people on
them. So is a wing wall: a wall
the BGT puts on the ground within 3 m of a deck, on the street the deck comes
down to. As a two-metre wall its top dropped with the bank into the canal, a
brown wedge each side of the bridge; as a parapet its top stays 1 m over the
street or the deck, and its foot goes down the bank. A wall down on a wharf
under the bridge is metres below the deck and stays a wall. The wall is read
every metre along, and is a wing wall only where its ground meets the deck
beside it: a wall 155 m along the bus lane at Utrecht Centraal passed a low
deck piece at one end and the station square at the other, and as a wing wall
it went up 8 m to the square. A parapet drawn just outside its deck stands at
the deck's height too, up to 1 m past the edge: read off the ground there, it
hung from the deck like a curtain, 7 m long. A street photo taken on a
bridge stands on its deck as well: placed on the survey, the camera stood on
the wharf four metres down, inside the bridge, and was matched against walls
it could not see.

**A tunnel is measured at its mouths.** The BGT draws a tunnel (`tunneldeel`) as
the part that is covered. Its open approaches are ordinary roads at level 0 in a
cutting, and the AHN terrain model sees them all the way to the tunnel's edge:
at the Maastunnel −3.6 m NAP at the south mouth and −5.8 m at the north one,
with the ground on the tunnel at +4 to +5 m. The first version of this started
every tunnel at ground level, so the measured ramp ran into an eight metre wall.
It also drew one depth profile along one axis through every tunnel in the area,
and a square kilometre of Rotterdam holds thirteen tunnel parts: the car tunnel,
the cycle tube with its escalator shafts, four underpasses by the Parkhaven, two
metro sections. An underpass further north became the end of "the tunnel", and
the Maastunnel's north mouth went 18 m down.

Now (`src/tunnels.py`):

- Touching parts are one tunnel, and each tunnel is planned on its own, on its
  whole outline as the BGT has it. Where the area cuts a tunnel is not a mouth:
  the road carries on underground there.
- A stretch of a tunnel's edge is a mouth where the survey just outside reads at
  least 2.7 m below the ground just inside, on a road, path or track bed at
  ground level. The floor at the mouth is the height read in front of it. A
  street beside a tunnel can read like that too; beside the Maastunnel's south
  mouth it lay seven metres higher, three metres along, which no tunnel floor
  climbs. Of two mouths no floor can join, the higher goes, and a mouth's floor
  is level across it, so it is never joined round a corner to the street.
- Between the mouths the floor is drawn. It stays a roof and a clearance under
  what is over the tunnel: 4.7 m for a road, 6.2 m for a train, 4.6 m for a
  metro, 2.8 m for a cycle path, and less where the mouths show less room. It
  runs no steeper than a tunnel is built, 4.5% for a road and 2.5% for a train,
  and down from each mouth without climbing before the deepest point.
- Under water, what is over the tunnel is the bed, which nothing here measures.
  It deepens a quarter metre per metre out from the bank, to
  `tunnel_water_depth_m`. The Maastunnel comes out at −17.4 m NAP under the
  Maas, where the real one is at about −20 m. Where a short tunnel cannot reach
  a guessed bed at its grade, the measured mouths win.
- Where the terrain model sees nothing over a tunnel, something is built there:
  the roof of an underpass, or one of the Maastunnel's ventilation buildings.
  The gridded terrain fills such a hole from the cutting floors either side, four
  metres too low, and the surface model reads the building's roof 19 m up. The
  highest ground the survey saw within 20 m stands in for it.

Over the Maastunnel and the eight underpasses near it every mouth is read
whole, and the floor meets each one within a centimetre
(`tunnel_floor_meets_its_mouths`).

**A tunnel is a tube.** An asphalt floor along the drawn profile; walls and a
ceiling that look inward, because from inside the back of the terrain is no
ceiling (an engine culls it and shows the sky); and at each mouth a concrete
headwall over the opening, a cap over the roof's edge, an apron on the cutting
floor and wing walls down both sides of it. `tunnel_walls: false` leaves the
floor alone.

**The ground opens at each mouth.** A height field cannot have a hole in its
side. Wherever a cutting meets a tunnel, the ground would climb from the
cutting floor straight onto the roof, across the opening. So the mouths are
read before the ground is built, and the ground is cut away just behind each
(`tunnels.mouth_holes`): the hole lies under the headwall and the cap, the
road in the cutting is set on the tunnel's floor along the mouth line, and the
street beside the cutting stays as surveyed. The terrain check counts the
edges round a mouth as an opening rather than a crack.

**Track in a tunnel runs on its floor.** Railway, metro and tram track below
ground used to be left out. It now follows the floor of the tunnel it is in,
and is left out only where it runs below ground in no tunnel the BGT draws. A
wall the BGT puts below ground is left out: the Maastunnel's dividing wall,
stood on the ground, ran up over the headwall and across the park on top.

**A ramp into a car park has a mouth.** The BGT draws the way down into a car
park under a street as a road below ground (`wegdeel` at level -1) with no
tunnel part over it, so the ground ran over it and the ramp ended in the
grass. Each such road, driven on (not a path, a stair or a track) and 4 m² or
more, is planned as a tunnel of its own, and kept where a mouth is found on
it the way a tunnel's is: a headwall, a cap, the ground opened behind it, and
a short tube into the dark. One where no mouth is found is left as it was.
Round Utrecht Centraal that is four ramps, each with one mouth 2.6 to 3.1 m
high. The street lies on a ramp's roof, so the cap over its mouth is level with
the street (over a slab 0.2 m thick) and has no parapet. The cap is one level:
the median of the street behind the mouth, not the highest point there, as the
survey sees the ramp's own low wall. The ground over the ramp is lifted to no
more than that slab over its ceiling either. With a road tunnel's roof and
parapet, the cap over the ramp in the Catharijnebaan was a block 0.4 m tall
and 6 m deep on the street, and the street over the ramp rose 0.1 m to it.
A tunnel's floor holds the streets' sheet only on a part the survey reads
down in its cutting: a mouth's line runs on past the cutting to the BGT's
outline, and held at the ramp's floor there, the street and the paving beside
it came 3 m down into the cutting in 5 m. The footpaths
down into the station's tunnels are not ramps and are left alone.
`structures.car_park_ramps: false` turns it off.

### Under a building

3DBAG stands every building on the ground over its whole footprint, and that
footprint is the BAG's view from above. Where a building spans a street or a
canal, the block comes down on top of it. Hoog Catharijne in Utrecht is where
that shows: the Catharijnesingel ran into a brick wall, the road under the
shopping centre ran into a facade, and Utrecht Centraal's hall stood on its
own tracks.

The BGT draws the ground at ground level, so a `wegdeel` or `waterdeel` at
`relatieve_hoogteligging` 0 inside a BAG footprint is ground the building
stands over. Wherever one does, the building gets a tunnel through its base
(`src/passages.py`):

* the walls are opened where the road or water crosses them or runs along the
  outline, below a ceiling height, so the facade over a tunnel mouth stays as
  a lintel;
* a roof lower than that ceiling is cut away over the passage, which is then
  open to the sky;
* the hole is lined: side walls where the passage meets the rest of the
  building, and a ceiling over it, in the concrete the bridges and tunnels are
  drawn in, as a material slot of the building's own `Pand_*` object.

Paving and station platforms (`onbegroeidterreindeel`, and `kunstwerkdeel`
of type `perron`) widen a passage that a road, track or water makes, so the
station hall spans its platforms as well as its tracks. On their own they make
none: a paved yard under a building is no road through it. Footbridges and
decks (level above 0) and tunnels (below 0) are left to the structures.

The ceiling height is drawn, like a tunnel's depth: lidar does not see under a
building, and neither 3DBAG nor the BAG records an underpass. It is a clearance
above the highest ground under the passage, by what passes under it, and stays
half a metre under the lowest roof over it:

| `buildings.passages` | Default | |
| --- | --- | --- |
| `clearance_m.road` | 4.5 | carriageways, bus and tram lanes, parking |
| `clearance_m.rail` | 6.0 | room for the catenary |
| `clearance_m.path` | 3.0 | footpaths and cycle paths |
| `clearance_m.water` | 3.0 | above the banks |
| `clearance_m.paved` | 3.0 | paving and platforms beside one of the above |
| `min_headroom_m` | 2.2 | less than this under the roof and the building is left whole, and counted |
| `min_width_m`, `min_area_m2` | 1.0, 4.0 | narrower or smaller is BGT and BAG disagreeing about a facade |
| `slab_m` | 0.5 | between the ceiling and the lowest roof |
| `enabled` | true | |

Several polygons side by side under one building, a carriageway with the
pavements either side, are one tunnel at the height the tallest of them needs.
The BGT and the BAG disagree about where a facade is by tens of centimetres
all over the country, so a pavement grazing a wall is no passage: anything
narrower than `min_width_m` is dropped before anything is cut. A pavement two
metres in under a cantilevered storey is one, and comes out as an arcade.

Over a 500 m square round Hoog Catharijne that is 55 passages under 25
buildings, 4.1 ha in all, most of it the station hall and the streets under
the shopping centre. The check `passages_under_buildings_open` reads the cut
geometry back and fails if any wall or roof still stands in a passage below its
ceiling; `metadata.json` carries the counts under `buildings.passages`.

### What is under a deck

A deck used to be a sheet: its road surface and nothing under it, so from a
boat every bridge was a plank at street level. Every deck now has a body. Its
sides run down from the deck's edge and its underside closes it.

**The water boards know the room under a bridge.** Every water board keeps a
register of the structures in its water, published together through PDOK as
IMWA. Over the Utrecht centre square kilometre all fourteen bridges are in it,
with the height of the underside in NAP, the clear width of the opening, the
length along the water and the material, and every one is masonry. Each IMWA
bridge point lands on a BGT deck, so the two are matched by position.

| Deck | Underside | Body |
|---|---|---|
| over water, masonry in the register or not in it | the register's height at the crown, or 0.9 m under the deck | brick arches, split at the piers ("A canal bridge is a body" under [Bridges and tunnels](#bridges-and-tunnels)); a beam over more than 30 m of water |
| over water, another material in the register, or a bridge that opens | the register's height | a concrete beam |
| over land | the deck less `deck_thickness_m` (0.8) | concrete slab |

The register gives the height; the shape is the canal bridge's own: its arches
span across the water and land on the BGT's piers, as described there.

**`waterworks.json`** lists every bridge over water with its underside, the
water level, the clearance between them, the span and where the numbers came
from (`source`: "water board" or "estimated"), and the locks and weirs below.
It is what a boat simulation needs, and the mesh cannot tell it: over the
Oudegracht the four bridges clear the water by 4.2 to 4.5 m.

### Locks and weirs

The register places every lock and weir as a point. A lock's chamber is found
in the water itself: walking along the channel from the point, the lock is
where the water narrows to the register's width (or, without one, the
narrowest stretch near the point). A narrow stretch longer than 12 m is the
chamber, with a pair of mitre gates at each end; shorter ones are the heads,
with a pair in each. The gates point at the higher water where the levels
either side differ, and each leaf carries a white balance beam reaching five
metres past its heel over the quay. Over the Weerdsluis that is two pairs of
gates 13 m apart across an 8 m chamber.

A weir is a plate across its ditch at the register's crest height, where that
is within two metres of the water, with a frame over it for the kinds that are
wound up and down. There are 211 in the 10 by 10 km round Utrecht and none in
its centre.

## Railways

BGT `spoor`, and the first linear dataset here. Everything else arrives as
polygons to fill or points to stand something on; a track arrives as a
centreline, so the geometry is built out sideways from a line rather than
filled in from an outline. What comes back is one line per *running track*, not
per route, so a station throat resolves into the individual tracks through the
points: 265 of them and 17.7 km within 800 m of Utrecht Centraal.

`functie` separates heavy rail from tram and light rail, and that matters
because they are built differently. A railway sits on a raised ballast bed; a
city tram is set flush into the street. Drawing a gravel bed down a shopping
street would be worse than drawing nothing, so a tram gets rails and no bed, and
the road surface underneath shows between them. Each kind is its own object —
`Rails_train`, `Rails_tram`, `Rails_metro` — for the same reason the roads are.

What counts is where a track runs, not what runs on it. The BGT calls
Utrecht's tram `sneltram`, which is light rail on a bed. Where such a track runs
in a road (plan rule `street_track`), it is a street tram. Where it runs in a
road on a viaduct (`raised_street_track`), such as the bus lane over the
Westplein, it is planned with its deck like any track on a bridge, but drawn as
a street tram is: no bed, and the rails 3 cm over the lane
(`tracks_in_a_road_on_a_viaduct`). Before, a ballast bed 3.3 m wide ran down
the middle of the buses' lane.

Four details are worth knowing:

- **Each rail of a tram lies in the street under itself.** The street is read
  under both rails every 25 cm, and only the points it bends at are kept. Read
  every 4 m midway between them, one point in twenty of the tram's rails beside
  Utrecht Centraal was under the street. `tram_rails_lie_in_the_street` checks
  it, and that they climb no steeper than a tram can.
- **Sleepers are in the texture, not the geometry.** There are 38 km of track
  within a kilometre of Utrecht Centraal, which at one sleeper per 600 mm is
  63,000 of them. As bands in a tile repeating along the track they cost
  nothing. The UVs run in metres along the centreline, so the spacing holds
  through curves.
- **A curve is cut like a straight.** The BGT draws a curve as a vertex every
  few centimetres, and the track was cut at every one: a comb of hundreds of
  edges beside straights cut every 4 m. Each line is simplified to within
  3 cm first and then cut every 4 m at most, and each step of a bed or a
  rail is one quad, the strip one piece. Over Hoek van Holland the metro's
  ballast went from 8,078 triangles to 667 quads.
- **The ribbon is mitred.** Using each segment's own normal would leave a notch
  on the outside of every bend; averaging the two adjacent normals and widening
  by `1/cos` keeps the edge continuous. The widening is capped, so a hairpin
  cannot send a corner off to infinity.
- **Elevated track takes its height from the AHN DSM.** A fifth of the track
  around Utrecht Centraal is up on a viaduct, and drawing that at ground level
  would put a railway through the street. A deck is a hard surface, so the
  surface model sees it where the DTM — bare ground by definition — does not,
  which makes the height a measurement rather than a guess. The reading is only
  trusted where it is plausibly a deck: high enough above the ground to be one,
  low enough not to be a gantry. The DSM arrives with the trees stage; without
  it, elevated track is drawn at ground level and the run says so.

Tracks are clipped to the bbox. A railway does not stop at the edge of the area
and the BGT returns any track that touches it in full, which stretched an 800 m
model to 1592 m across before the clip went in.

### Station platforms

The BGT draws a platform as a structure, `kunstwerkdeel` of type `perron`, not
as paving, so the ground stage never painted it and the terrain was whatever
the survey made of it. At Oldenzaal two of the three platforms are in the DTM
as a bump 0.95 to 1.0 m over the ground at the track, its sides sloping into
the ballast; the third, 280 m east of the station, was built after the AHN was
flown and is not there at all. So the height is not read off the survey.

- **Beside a platform the track lies on the survey's own profile.** The ground
  as drawn is no measure of it there: on the layered ground's 2 m squares the
  survey's platform bump spills into the bed, and where the passenger tunnel's
  stairs open the ground between the tracks it drops 2 m. Over Oldenzaal the
  rail heads beside the platforms stood a median 0.37 m over the DTM, against
  0.32 m of bed and rail, up to 0.87 m, and dipped 2 m at the stairs. The DTM
  along a track's own centreline has neither fault, and what it sees there is
  the top of the ballast. So before the rails are drawn, `plan_stations` finds
  the platforms and reads the DTM every metre along the train tracks near
  them; within 6 m of a platform the bed's top is laid on the median of what
  it read within 3 m (15 m where there is nothing nearer: the DTM leaves out
  the bridge over the tunnel), and over the next 40 m the track eases back
  onto the ground as drawn. Track on a viaduct or in a tunnel keeps its own
  height. Without the DTM the track lies as before.
- **The top stands `rails.platform_above_rail_m` (0.76 m) over the rail.** That
  is the Dutch standard, and the rail top is known: 0.20 m over the bed's top
  beside a platform, so the platform stands 0.96 m over the survey's ballast,
  which is where the survey has the old platforms. Every vertex takes the rail
  top of the nearest of its own tracks there, so on a gradient the step into
  the train is the same along the whole platform.
- **The edge is where a train track runs along the outline**: within 2.5 m of
  it and no more than 30° off parallel, so the short ends, near the track too,
  are not edge. Along it lie edge stones 0.30 m wide and, from 0.60 m in, a
  tactile strip 0.30 m wide, each a material of its own (`Perronrand`,
  `Geleidelijn`); the rest is `Tegels`, the layered ground's paving by name,
  so a photographed `Tegels` is the platform's too. The bands' widths and
  colours are a first guess, to check against photographs.
- **The body is closed**: top, sides down to 0.3 m under the lower of the track
  bed and the ground, and a bottom, every face looking out, for whatever is
  made of it downstream (a collider, a NavMesh).
- **The ground gives way only where it would show.** Under the platform where
  the bump rises to within 5 cm of the top, and for 1.5 m out from the edge
  towards the track, down to 3 cm under the ballast, where the bump's slope ran
  into the bed; and across the ballast of every track the profile moved.
  Behind the platform the forecourt is at platform height already and is not
  touched. It is the roads' `lower_under`, as little as that takes, and the
  terrain and the layered ground are saved again after it.
- **A track through a yard has a bed of its own.** The ground is cut along the
  ballast's edges and is gravel between them (`track_profile.split_on_beds`),
  laid at the bed's height a whole grid square past them. The harbour track on
  the Maas lay under 360 m2 of yard before; now none of it does.

- **A platform on a viaduct stands on its deck.** Where the tracks cross an
  underpass the BGT draws the platform at level 1. It is built beside the
  train tracks at that level, at the same 0.76 m over their rail. Its body goes
  down to the deck under the bed, not to the ground under the viaduct. No
  ground is lowered under it. At Utrecht Centraal, three pieces of platform over
  the underpass were left out before, so the platforms stopped at it
  (`built_on_a_viaduct`).
- **A tram stop is a platform too.** A platform beside a tram or metro track,
  with no train track along it, is a tram stop (`Tramhalte_01` onwards). It
  stands `rails.tram_platform_above_rail_m` (0.30 m) over the rail: the low
  floor of Utrecht's trams, an assumption to check against photographs. Tram
  stops are not in `station.json`. Before, the six around Utrecht Centraal were
  flat ground with the aerial photo on them.

A platform below the ground, or with no track along it, is left out and
counted. `metadata.json` carries the counts
under `platforms`, and three checks hold the result: `platforms_above_rail`
(every metre of edge within 2 cm of its height over the rail beside it),
`station_track_on_survey` (the ballast beside the platforms within 5 cm of a
fresh reading of the DTM at the median, 15 cm at the 90th percentile) and
`ground_under_platforms` (the ground as drawn under every point the ground was
lowered for).

Over Oldenzaal, after this: the ballast beside the platforms is +0.00 m off the
DTM at the median and 0.02 m at the 90th percentile; the rail heads stand a
median 0.16 to 0.20 m over the DTM next to them; the two old platforms' tops
are within 2 cm of the survey's platforms at the median; and over the tunnel
the rail heads run 45.64 to 45.96 m NAP where they dipped by 2 m, and the
platform tops 46.61 to 46.88 m where they ran from 44.61 to 47.37.

**Numbers, stops and `station.json`.** The BGT has neither a platform's
number nor where a train stops; OpenStreetMap usually has both, and
`rails.osm` reads them (from the same cached tiles as the street details).

- A `railway=platform` over a BGT outline gives it its number, the track it
  serves: it covers 30% of the smaller of the two, or runs 3 m along it. The
  object is `Perron_1a`, `Perron_2_10` for an island between tracks 2 and 10,
  and carries `platform_ref` (`1a`, `2;10`), which the viewer shows as
  "spoor". Where nobody mapped one it stays `Perron_01` and so on. Over
  Oldenzaal the three are 1a, 1b and 2.
- `output/<name>/station.json` is for an engine that runs a train. A *stop*
  is a `railway=stop` within 8 m of a platform, or, where none is mapped, the
  middle of each platform edge. A *track* is the path through a stop: the
  drawn train track it lies on, joined at each end to the track that runs on
  straightest (within 25°, ends within 1 m), out to the edge of the area,
  every 2 m with the rail top as drawn. Each stop has its distance along its
  track, its rail top, the heading of increasing distance as a Unity Y
  rotation, and which side the platform is on. Same frame and conventions
  as `signs.json`: RD, `local.x`/`local.z`, heights NAP.
- What was placed on the survey before the platform was built (benches,
  bins, lamps) is set on its top; the check `furniture_on_platforms` holds
  it there. Over Oldenzaal four of nine stood 0.4 to 0.9 m into a platform.

What is not done yet:

- The stairs and ramps from the platforms down into the passenger tunnel are
  not built: over them the ballast spans the cut, and the platform's side
  runs down into it.
- Signs and canopies on a platform keep the heights they were drawn at.

## What a building is

3DBAG gives every building its shape and the BAG its use; neither says that
one of them is a church. Four sources say more, and `src/kinds.py` reads them
into a `kind` per building ("church", "school", "barn", "garages"), each filling
in only what an earlier one left empty:

- **OpenStreetMap** tags the building itself. Its Dutch buildings were imported
  from the BAG with the building id as `ref:bag`, so a tag joins to a 3DBAG
  building on its key, exactly: `building=church`, `building=garages`,
  `man_made=water_tower`, a mosque as `amenity=place_of_worship` with
  `religion=muslim`, the roof over a petrol station's pumps as
  `building=roof` with `amenity=fuel`.
- **TOP10NL** types its buildings: church, mosque, tower, water tower,
  windmill, greenhouse, car park, school, hospital, sports hall, station, town
  hall, silo, tank. Its polygons are generalised, and a church in a terrace is
  often one polygon with the block ("huizenblok|kerk"), so a type only passes
  to a building that is most of its polygon.
- **The national monument register** places every rijksmonument with its
  category: a religious monument is a church, a mill a windmill. A monument
  point inside a footprint is exact where TOP10NL is not: 162 of the 179 along
  the Oudegracht stretch land on a building.
- **The BAG** for the rest, by its purposes and its empty buildings; see
  [Building function](#building-function).

The points OpenStreetMap places inside a building say what its ground floor
is: a cafe, a hotel lobby, a supermarket, a fire station's doors. A hotel's
lobby outranks the bar in it.

Each kind has walls and openings of its own (`src/facades/`): a church
brick with tall lancets and no shop front at its foot; a mosque render with
round-headed windows; a tower a door, slits up its stair and its belfry
openings near the top; a school or an office from 1960 window bands; a hall,
a shed or a depot steel with a roller door to the street; a greenhouse glass;
a car park open decks, set back a metre under each floor; a water tower,
chimney, mast or wind turbine or a silo closed. A
monument with storeys, a canal house or a town hall, is laid out by them as
any building of its age.

**A mast is tall for the ground it covers** (`src/building_shape.py`). That
ground is the larger of what 3DBAG registers (`b3_opp_grond`) and what the
roofs cover seen from above. The register's figure can be a sliver of the
building: Rabobank's 106 m office on the Croeselaan is registered on 88 m2
under 16,989 m2 of roof, and came out a mast with not a window in it.

**A hall's tag gives way to the people inside.** Over Utrecht centre 85 of
the 87 buildings OpenStreetMap tags `building=industrial` or `warehouse` came
with its BAG import of 2014, and 79 have shops, offices or homes in them now.
Where the BAG's main use has people in it (a home, a shop, an office,
assembly, education, health care or lodging), the hall's kind is dropped and
the use decides (`kinds.GIVES_WAY`). A garage box or a shed the BAG files
under its house stays one. The check `tall_buildings_have_openings` lists
any building of 12 m and more that people use with no opening built on it.

**A petrol station's canopy is open.** The BAG registers the roof over the
pumps as a building, and 3DBAG extrudes it from the ground into a closed box.
Its walls are cut back to a fascia, a soffit closes it underneath, and posts
hold it up.

**Doors.** A barn, a garden shed, a transformer house or a closed building
gets its one door in the wall facing the road (a barn's in a gable end):
boarded in its own cladding, or steel (`src/doors.py`).

**Ground floors follow what is inside.** A cafe, a restaurant, a hotel or a
supermarket gets a shop front, as a shop does. A cafe OpenStreetMap seats outside
(`outdoor_seating`) gets a terrace in front of it from the street objects:
tables, chairs and a parasol each, in `Street furniture`.

Every building carries its kind into the model in Dutch as the custom property
`kind` ("kerk", "schuur of stal", "garageboxen"), every rijksmonument its
number as `rijksmonument`, and a building TOP10NL types its type as `landmark`
("kerk", "toren"), next to `bag_id`, so a postprocessor can swap the Domtoren
for a modelled one. A monument the BAG gives no year gets a historic wall.

**Names.** A building OpenStreetMap names on its `ref:bag` carries that name as
`building_name`; else the name TOP10NL gives a typed building. A name is the
building's when OpenStreetMap says what the whole building is (a church, a
school, a hotel, a supermarket); a building tagged only with a shop that sits
in it, a bakery, gives the name to `occupants` instead. `occupants` lists the
named shops, cafes, offices and hotels whose points lie inside the footprint,
three of them and how many more: "De Gouden Leeuw, Mr. Jansen, Broese +1".

**Windmills and wind turbines** are drawn from the registers too. A building
whose kind is windmill gets four sails on its cap, facing the prevailing
south-westerly, sized to the body 3DBAG has. Every wind turbine in RIVM's
register gets a tower to its registered hub height and a three-bladed rotor of
its registered diameter. They are in the `Landmarks` collection, as
`WindmillSails` and `WindTurbines`.

**Solar panels** come from OpenStreetMap (`src/solar.py`). From the aerial a
solar park is a field painted dark blue, flat from any angle but straight
down; OSM maps the parks, and in the Netherlands mostly row by row:

* **A mapped row** (`power=generator`, `generator:source=solar`, no wider than
  12 m) is one table on posts. Its shape says which kind: a row running
  east-west is tilted 20 degrees to the south, low edge 0.8 m, top at most
  3.2 m; a row running north-south is an east-west tent, two panels at 10
  degrees on a ridge down the middle. Heights are above the surveyed ground
  under each corner, and a long row is cut every 20 m so it follows the field.
* **A park with only its fence mapped** (`power=plant`, `plant:source=solar`,
  no rows inside), or a generator area too wide to be a row, is filled with
  south-facing rows of our own: 3.8 m deep, every 6 m, 4 m inside the fence,
  laid only where a row's whole depth fits.
* **A roof array** (`generator:location=roof`, or a solar generator over a
  3DBAG building) lies 15 cm above the roof 3DBAG measured, in 2 m cells that
  bend over a ridge where the array crosses one.

Zonnepark Cothen (13.9 MW, 129 rows mapped, each 4.25 m by about 140 m) comes
out as 11,000 panel and 68,000 post triangles. A row is kept by the model whose
area its middle is in. What OSM does not map stays as the aerial shows it: a
roof with panels nobody mapped keeps them in its photo only. Parks drawn as
multipolygon relations are not read, since the OSM tiles keep ways only.
They are in the `Landmarks` collection, as `SolarPanels` (dark glass) and
`SolarPosts`. `structures.solar_panels: false` leaves them out.

## Building function

3DBAG says how tall a building is and when it was built, but not what it is for.
The BAG does. Its `pand` layer carries, per building, the purposes of every
unit in it (`gebruiksdoel`) and how many units it has
(`aantal_verblijfsobjecten`), under the same building id 3DBAG uses, so the two
join on a key rather than by geometry.

The eleven purposes are kept apart. They used to be six: assembly, education,
health care, sport, lodging and detention were all "public", which made a
school, a hospital and a restaurant the same building. Now a school gets the
school wall, so does a big hospital, a big low sports building the hall, and a
prison the closed wall.

**A building with no units** has nothing anyone lives, works or shops in: a
garden shed, a garage, a transformer kiosk, a barn. It used to fall back on the
housing facade, so every shed had a front door and bay windows, and there are
hundreds of them in a model. Now one under 120 m² with walls under 5 m is a
shed, long and low a row of garages, and anything bigger up to 2500 m² and
14 m high a barn. Bigger than that, it keeps the wall its shape gives it.

The function also decides which ground storey a building gets. Shopfronts along a residential
street look as wrong as a blank wall along a shopping street, so only retail and
public buildings get them; housing gets doors and windows. Where a building holds
several uses, the most street-facing one wins — a shop under flats is a shop at
street level.

**Addresses** (`src/addresses.py`). A pand has no address of its own; its units
do. The BAG's `verblijfsobject` layer carries each unit's street, number,
postcode and place with the id of the pand it is in, so it is read over the
area (30 m wider, for the units of a building the edge clips) and grouped on
that id. A building gets one line as `address`, and the number of addressed
units as `address_count`:

| Units | `address` |
|---|---|
| one | `Dam 1, 1012 JS Amsterdam` |
| a block on one street | `Oudegracht 12–30 (14 adressen), 3511 AB Utrecht` |
| a corner, two postcodes | `Oudegracht 12–30; Lijnmarkt 5 (15 adressen), Utrecht` |

The street with the most units comes first, at most three streets are named,
and the postcode is only given when the units share one. Withdrawn and
never-built units are left out. It is one record per unit, about three times
the records of the pand layer (5,238 units against 1,693 buildings over a
square kilometre of Utrecht centre); `usage.addresses: false` skips it, and a
failed read costs the addresses only.

## Street photos

Everything above is measured except the walls: the facades are drawn from a
building's age and height, so a terrace of real houses comes out as a plausible
one. Street photos are how a model starts to look like the place itself. They
come from Mapillary, open street-level imagery that covers most Dutch cities,
and from a folder of your own photos for whatever Mapillary never drove past.

What it does: the photos are gathered, put in place, lined up with the model
and checked; the walls they see well are read (wall colour, window columns,
storeys) and drawn from what was read; and the walls they see sharply wear the
photos themselves.

**Switching it on.** Tick *Straatfoto's* under Lagen, or set it in the config:

```json
"photos": {"mapillary": true, "folder": "photos/arnhem"}
```

Mapillary needs a free access token from
<https://www.mapillary.com/dashboard/developers>. The pipeline reads it from the
`MAPILLARY_TOKEN` environment variable, or from `mapillary_token.txt` next to
`pipeline.py`, which git ignores. It is never read from the config: a config is
written by the UI and travels with the model, and a token in it would travel
too. Without a token the layer shows *geen sleutel* and the model builds without
photos; the photos add detail to a model that is complete without them, so they
are never the reason a run fails.

**Your own photos.** Point `photos.folder` at a folder of JPEGs. Each needs a
position, and a heading helps:

- A phone writes both into the EXIF when location is on: GPS position, and the
  direction it pointed.
- A 360 camera writes its GPS and, often, the heading of the picture's middle
  column into the GPano XMP block. A 360 photo with no heading is still used:
  it sees every wall around it, and the heading is solved against the model.
- Anything else, or anything the camera got wrong, is fixed with a sidecar:
  `IMG_0042.jpg.json` next to the photo, or an entry under the file name in a
  `poses.json` in the folder. It takes `lat`/`lon` or RD `x`/`y`, and
  optionally `heading` (degrees on the RD grid), `pitch`, `roll`, `height_m`
  above the ground, and `kind` (`perspective`, `fisheye` or `spherical`).

Photos without a position are listed in the log as skipped.

**Where a photo is.** Mapillary runs its own reconstruction over every
sequence and publishes the result per image: a corrected position, the full
camera rotation, and the lens's focal length and distortion. Those are used as
they are, turned from true north onto RD's grid north, which differs by up to
1.5° across the country. A photo's height comes from the AHN under it plus a
camera height (2.0 m for Mapillary, mostly car roofs and helmets; 1.6 m for
your own), because neither GPS nor Mapillary knows its altitude to better than
several metres. A dashcam takes a frame every metre or two, so a sequence is
thinned to one photo per 4 m.

**What it scores.** Every wall is split into its flat faces, the same grouping
the facade textures are fitted over. For each face and each photo within 40 m,
the stage asks how much of the face lands inside the picture without another
building in the way, and how many pixels of photo a metre of wall gets. A face
is *texture ready* when one view sees at least 60% of it at 40 px per metre or
better within 55° of square-on, and *measurable* at 12 px per metre. Party
walls, the faces that touch a neighbour, are left out of the shares, since no
camera could ever see them.

It leaves `photo_coverage.png` next to the model, a plan over the aerial with
the walls coloured green (texture ready), orange (measurable), red (seen, too
far or too skew) and grey (not seen), and the cameras as dots. The same numbers
are in `metadata.json` under `street_photos`. Over 300 m of central Arnhem,
where 360 cameras have been down every street, 785 photos see two thirds of the
exposed wall area well enough to measure and half well enough to texture; 86 of
89 buildings have at least one wall that can wear a photo.

**Lining a photo up, and catching the ones that will not.** Mapillary's poses
are good to a metre or two and a degree or two: enough to know what a photo
sees, not enough to paint with, since a degree at fifteen metres is half a
window. So the photos that are among the two best views of some wall (at most
`refine_max`, 250 by default) are downloaded at 2048 px, and each is moved
until the model's building edges sit on edges in the picture. Only the edges a
pedestrian sees take part: wall corners and wall tops, so eaves, parapets and
gable rakes. Ridges, rooftop plant, the line where two terraced houses meet,
and the foot of each wall behind the parked cars are left out. The match is a
capped distance to the nearest edge running the same way, searched over
heading, tilt and position, with a prior that makes a correction larger than
the source's own error pay for itself in evidence.

The check matters as much as the correction. A photo can be ranked the best
view of a wall and show a plaque on it, or a glass curtain wall whose mullions
match nearly anything drawn over them. The verdict is per building: a photo may
paint a wall only when that wall's building lines up in it, which over central
Arnhem means enough of its edges land on edges in the picture, clearly more
than when the model is moved a few degrees or metres off. The photo as a whole
has to beat the moved model too, a correction that runs into the edge of its
search is refused, and a correction its own Mapillary sequence disagrees with
is withdrawn. The limits are set by eye against Arnhem photos, and they are
stricter for ordinary photos than for 360 ones, which see the model all round.

Over 300 m of central Arnhem the check passed 228 of the 250 photos, moved the
median camera 0.86 m and 0.25 degrees, and raised the share of model edges
landing on picture edges from 24% to 42%. `work/<area>/alignment.json` has
every verdict and its reason, and `output/<area>/photo_checks/` a dozen of the
photos with the model drawn on, magenta where Mapillary put the camera and
green where the check moved it.

With only checked photos allowed to texture, 43% of the exposed wall area can
wear a photo and 56 of the 89 buildings have at least one such wall; 65% can be
measured. Trees and parked cars in front of a wall are not yet counted as
obstructions, so these shares are still optimistic.

**Reading the facades.** The largest walls the checked photos see well are
straightened: every pixel of a picture laid out in the wall's own metres, left
to right as seen from the street and up, is a point on the wall projected into
each photo that sees it. Pixels behind another building count for nothing,
pixels seen through a tree crown for little, and oblique or distant views for
less than square-on near ones. Up to four views are lined up with each other by
phase correlation on their edges and fused, so a van parked in one photo and
gone in the next drops out. From the straightened wall the stage reads:

- the wall colour: the largest colour cluster that turns up in nearly every
  square metre, read somewhat above its middle brightness, clear of the shade
  under sills and short of the glare of a low sun. Sunlit and shaded parts of
  one wall are merged by hue, since shade is bluer as well as darker;
- the bay width and the storey height, from the rhythm of how unlike the wall
  each pixel is, across and up, taking the fundamental period rather than a
  multiple of it. Columns are read from the upper storeys, which carry a
  building's typical rhythm: a hotel's double-height lobby once outvoted its
  windows;
- how wide and tall the windows are and where their sills sit, by folding the
  wall over one bay and one storey.

The bottom two metres are not read, nor the ground storey where one is split
off: that is where the parked cars are, and the model draws it separately.

Each measured wall gets an observed facade style, its era's style with the
measured colour, windows and bay in place of the era's; walls that measured
alike share one, up to `observed_styles_max` (24). A building's walls that no
photo saw wear the style of its largest measured wall, and its storey count is
replaced by the counted one when the two agree to within a storey. Churches and
sheds keep their own compositions. `output/<area>/facades.json` lists every
building and wall read, and `photo_checks/wall_*.jpg` shows a dozen straightened
walls with the measured bays and storeys drawn on.

**The photos' brightness.** Street photos come from many cameras on many days,
and an overcast one makes red brick brown. Every photo also sees the pavement
around the camera, which the aerial sees from above, so the ratio of the two
brightnesses is the photo's exposure against the aerial's. It is taken as the
median over each Mapillary sequence, applied at 0.7 of its stops
(`brightness_strength`), and never lifts a wall colour past a light render.
Only brightness is matched, not colour: where buildings shaded a street on the
day of the flight the aerial's paving is bluish, and matching colour turned
walls blue. Over central Arnhem the photos came out about one stop darker than
the aerial.

What this cannot do is draw a facade the generator has no words for. It draws
one window per bay, so a terrace of paired windows comes out evenly spaced, an
office of ribbon glazing reads unreliably, and a white block with a red awning
on every storey can be read as either. The photo textures are for those.

**Walls built from what the photos measured.** Pasting the photographs on
the walls put a photograph's detail, its parked bicycles and reflections and
half-hidden people, next to the model's own detail, and the mix reads as
uncanny. So the photos are used as a measurement: every exposed wall is
built from its layout (see [Materials](#materials)), measured where the
photos read it well enough (`src/facade_layout.py`).

A reading has to explain its picture to be used: its windows unlike the
wall, the piers between them like it (a tree, a sign or a missed window
stands in a pier; a cornice or a sill does not), enough of the wall seen,
two windows or more, and rows for a fair share of the storeys the wall's
height holds (`drawn_min_quality`, 0.5). Street photos mostly see walls
past parked bicycles, terraces, trees and construction fences, so this is a
strict bar: over the Ganzenmarkt 6 of the 102 walls read pass it, and 447
walls of the buildings they belong to take their colours and storey height.
The rest are laid out from the registers, in the
colours and material the photos did read reliably: the colour from the
sunlit half of the building's walls, and never darker than its material
plausibly is (street photos are exposed for the sky, and the pale stone of
the Winkel van Sinkel read as charcoal). A storey height the photos measured
holds for all of a building's walls.

**Walls no photo saw** are laid out from the registers too: storeys to the
eaves at the era's height (a metre taller before 1920 for shops, offices and
public buildings, and taller again for a palace of a building over 600 m²),
3DBAG's own storey count where it is believable for the building's age,
windows centred in bays of the era's width (one up the middle of a face too
narrow for more), attic windows in a gable, a shop front where the BAG says
shop, and a door per house along a terrace. One building wears one palette
on all its walls.

**Walls that wear their photos.** Only when asked for (`photos.textures`
`own` or `all`): a wall a checked photo sees sharply,
square-on and mostly unobstructed is textured with the photo itself. It is
straightened as for reading, but at up to 60 px per metre
(`texture_max_px_per_m`) and from the full-size photos: a 360 photo is fetched
at its original 7680 px for this, since at 2048 px it gives a wall ten metres
off a third of the detail. Views are fused per pixel by taking the single best
one, with the seams between photos feathered over a few decimetres; light that
changes over metres, a building's shadow across half a front, is evened out at
half strength (`texture_flatten_light`), and brightness is matched to the
aerial as for reading.

What no photo saw is filled, in this order:

1. from the wall's own rhythm: the same spot a whole number of bays across or
   storeys up, using the periods the reading measured. A tree in front of one
   bay is usually not in front of the next. The ground storey only copies
   sideways, never from the storeys above;
2. from the wall's generated facade, its observed style in the same bay and
   storey grid as the model's own;
3. blended in with a soft edge, and never letting a hole show through: a
   reading behind a parked car keeps a fifth of its weight, and a fifth of a
   car floats on the wall as a ghost.

Parked cars are known before any photo is looked at: the BGT draws every
parking bay, and a ray to the foot of a wall that crosses one below 1.8 m most
likely ends on a car. Those readings, and those through tree crowns, count for
little.

All photographed walls of an area are packed onto a few 4096 px pages,
`photo_wall_00.jpg` and on, with their edges padded so filtering never reaches
the neighbour; each page is one material, `M_photo_wall_00`, so a street of
photographed buildings is a handful of draw calls in Unity. The pages are
beside the FBX and in the 3D view in the browser. Over 300 m of central Arnhem
120 walls went onto 9 pages from 185 photos.

**Licence.** `photos.textures` decides whose photos may become textures:
`off` (the default) none, `own` only your own, `all` Mapillary's as well. A
texture made from a Mapillary photo is a derivative of a CC BY-SA 4.0 image:
it has to be credited and shared under the same licence. `photo_credits.json`
lists every photo used and its author, and `ATTRIBUTION.txt` says so when
Mapillary photos were used.

**Pinning a photo to a wall.** For a photo nothing else can place, an old one,
one from a courtyard with no GPS, one whose compass was off: mark the four
corners of one wall in it, top left, top right, bottom right, bottom left as
seen, and say where that wall is on the map. In a sidecar:

```json
{"pin": {"corners": [[412, 233], [1610, 301], [1598, 1180], [430, 1214]],
         "lat": 51.9801, "lon": 5.9093}}
```

The model knows where that wall's corners are, its two ends at the street and
at the eaves, and four points on one plane seen through a known lens fix the
camera exactly. When the photo does not say what lens took it, the focal
length is found from the same four points. A pinned photo is trusted for its
wall and is not moved by the automatic alignment; one whose corners do not fit
the wall it points at is reported and left out.

**Licence.** Mapillary images are CC BY-SA 4.0. `ATTRIBUTION.txt` credits
Mapillary's contributors whenever a run used their photos. A wall measured from
a photo carries no licence of its own, but a texture made from one is a
derivative and has to be shared alike.

## Trees

Two national sources combine into something neither has alone. The BGT registers
individual trees as points with authoritative positions but no height. AHN has
height everywhere but does not say what is a tree. Subtracting the DTM from the
DSM leaves a canopy height model, and sampling that at each BGT point gives every
tree its own measured height. Over a square kilometre of Utrecht that is 1488
trees, 91% of them with a measured height.

Two things make the difference between plausible trees and nonsense:

**The BGT returns the full version history of every object.** A naive read finds
4834 "trees" in that same square kilometre, because superseded versions stack up
on the same spots. Only rows with no closed registration are kept.

**A tree point marks the trunk, not the crown.** Sampling the canopy model at the
point lands on whatever is beside the tree and reads far too low, so the height
is the local maximum within a few metres. Building roofs are cut out of the
canopy model first, otherwise a tree standing near a wall inherits the height of
the building next to it.

**A tree on a deck stands on the deck.** Heights are measured from the AHN
ground model, which runs on under a bridge, so a tree in a planter on the
station deck at Utrecht Centraal stood on the tracks beneath it, its top against
the deck's underside. A registered tree inside a deck's outline now stands on
the deck, its height what it reaches above it (the default where the survey sees
nothing above the deck); one whose top stays clearly under the deck is under
the bridge and stays. A tree the canopy model *found* there has to show a crown
above the deck: of the 353 found over Utrecht Centraal's decks, 286 reached no
higher than the deck — they were the deck — and the rest were the roof over it,
and all of those are dropped. The same tree registered twice under two
identifiers, at the same spot to the centimetre, is now drawn once.

**No tree is found on the railway.** The canopy model finds trees by their
rough tops, and a station is all rough tops: the ragged edge of a platform
roof, a departure board, a signal gantry, the masts of the overhead line. 277
of them stood in rows on the platforms of Utrecht Centraal. The detector now
finds none on a train platform at any level, nor within 2 m of a train track's
centreline. A tram stop in a street is left alone, and a tree the BGT
registers on a platform or a footbridge stays: the six in planters on the
Moreelsebrug are real.

### Finding the trees nobody registered

The BGT tree register is a municipal asset list, not a survey of vegetation. It
has the street trees the council maintains and knows nothing about the tree in
someone's garden. Over the demo square kilometre **45% of the canopy above 2.5 m
is nowhere near a registered tree** — and that is the flattering case, because
the register is at its best in a city centre.

So the canopy model is now read as a source of trees rather than only as a
lookup at 1,489 points. Over the same square: **1,489 registered, 7,211 found,
8,700 in the model**, in about three seconds.

**Colour is not the way to do it, in this country.** The obvious approach is
Google Earth's apparent one — find the parts that are tall and green. PDOK
publishes a real colour-infrared ortho at 8 cm, so a proper NDVI is available
rather than a guess at greenness, and it does not work here:

| | NDVI |
|---|---|
| park trees | **+0.075** |
| water | −0.005 |
| big roof | −0.181 |
| road | −0.184 |

Summer foliage would read +0.6. Dutch national orthos are flown deliberately
**leaf-off** in early spring, so that the ground and the buildings are visible
rather than hidden under canopy — which makes them excellent for everything else
this pipeline does and useless for finding trees by colour. A quarter of an index
point between a tree and a road is not a detector. Height is the signal.

**Difference against the filled ground, not the raw download.** The bare-earth
DTM arrives **51% measured** over this square, and its holes are exactly under
dense canopy, because dense canopy is what stops a ground return reaching the
lidar. Subtracting one raster from the other therefore leaves the canopy model
undefined in the middle of a wood, which is the one place it is most wanted.
Using the terrain surface the pipeline has already filled and smoothed takes
coverage from 51% to 96%, costs nothing, and has the trees standing on the same
ground everything else is draped on.

Four filters turn canopy into trees, and each is there because of something that
went wrong without it:

- **Off the building footprints, and 2 m clear of the eaves.** A roof overhangs
  its own footprint; without the clearance the eaves come out as a line of trees
  along every terrace.
- **Extra clearance the taller the candidate.** Measured: 65% of detections above
  25 m sat within 5 m of a building against 32% of those under 10 m, and the
  tallest were one tight cluster around a tower the footprints do not cover. The
  taller a thing is, the likelier it is part of the building it leans on.
- **Rough, not smooth.** A crown is a mess of leaves at half-metre scale where a
  made thing is a surface: roughness at a registered tree runs to a median of
  3.1 m against 0.67 m on a roof. This cleans up what the footprint mask misses;
  it does not replace it, because a roof *edge* is as rough as any crown.
- **One seed per crown.** Every cell of a crown clears the height threshold, so
  the peaks are found first and each tree then reserves its own crown. Registered
  trees reserve theirs before any seed is taken, every one of them, even
  where two surveyed trees stand inside each other's crowns — with a token three-metre
  reservation instead, a quarter of the detections landed inside a tree the model
  already had. Every registered tree reserves, also one standing inside another's
  reservation. Made to claim its spot like a seed, the second of two trees 2.77 m
  apart in central Arnhem reserved nothing, and the detector found its crown
  again 0.77 m from its trunk.

**A found tree is not allowed to stand on a carriageway.** A tall rough thing
on a road is a lorry, a bus, scaffolding or a crane far more often than a tree:
over a square kilometre of Gelderland **9.5% of everything the canopy model
found was standing on a drivable surface**. Avenues do exist and this costs the
odd real one — a street tree whose crown leans far enough over the road for its
peak to land there — which is a good trade at ten to one. It applies only to
what the detector found: where the BGT has surveyed a trunk, the trunk is
there, whatever surface the survey says it stands on. Footpaths are in the set too: they
were left out at first to protect the tree in a pit on a pedestrianised street,
but a surveyed tree is never filtered by this at all, so the exclusion protected
nothing and cost a great deal — footpath is 305 of the 871 road parts over that
square, and in a park every winding path through the lawns is one.
`trees.detect_off_surfaces` names the classes.

**On a yard, a found tree needs a crown, not a flat top.** Lorry parks, depot
yards and big car parks are not parking bays in the BGT but *erf* or paving, so
the road mask misses them, and a parked trailer is 4 m tall and rough at its
edges. Over the Hazeldonk square 991 found trees stood on yards, 91% of them
grey in the photo and a median 4.06 m tall: a lorry park full of them. Masking
yards outright would take the gardens and the woodland the BGT also files as
*erf*, so on those surfaces a peak is refused only when its top is flat: more
than 15% of the 4.5 m window around it within 25 cm of the peak. A round crown
runs about 1% of that window; a trailer, container or van roof 20 to 60%.
`trees.detect_flat_top_on` names the surfaces (`paved` by default), and
`detect_flat_top_share`, `detect_flat_top_tolerance_m` and
`detect_flat_top_window_m` set the test.

**Every found peak has to be a crown of its own.** Measured over the disk the
tree would be drawn with, three more checks, each aimed at what was still
getting through over Utrecht centre and the north of Arnhem:

- **Fill.** At least 15% of the disk stands above the detection floor. A lamp
  post, a catenary mast or a flagpole is tall and rough but one or two cells
  across, and along a railway every mast was a tree.
- **Texture.** At least 40% of the crown is speckled: more than 30 cm off the
  median of its 3 x 3 neighbourhood. Lidar falls into leaves to a different
  depth on each return and bounces off a roof at the same one, so this is what
  catches the roofs 3DBAG does not have: station platform canopies, the glass
  domes of a shopping centre, a deck. Registered trees run 0.77 at the median;
  a quarter of the found peaks ran under 0.37, nearly all of them roofs. Roof
  cells inside the disk are left out of both measures, because the step off a
  gutter is as speckled as any leaf.
- **Shoulder.** Nothing within 1.5 m stands more than 1 m above the peak.
  Where a crown's top is refused (it hangs over the road, it is too close to
  the eaves) or already taken by a registered tree, the highest cell left is
  on its flank, and drawing it gave that crown a second tree at its edge.
  Cells above the height cap and roof cells do not count, so a beech that
  tops the cap does not hold off the tree beside it.

Over the Utrecht square these take the found trees from 3347 to 1932, over
the Arnhem one from 6621 to 4981. They also cost some real trees in dense
woodland, where one crown's flank rises into the next. `detect_min_crown_fill`,
`detect_min_crown_texture`, `detect_shoulder_m` and `detect_shoulder_rise_m`
set them, and 0 turns each one off.

**Detected trees arrive under their own parent.** The model gets
`Trees_registered` and `Trees_detected`, each holding one object per tree
(`Tree_00001`, `Tree_d00001`), sharing one material. The detector is good rather
than perfect — scaffolding, roof plant and the odd parked lorry will get through
— and a bad patch has to be deletable as a group, or a tree at a time, rather
than cut out of a merged mesh. Turn
it off with `trees.detect`, and the thresholds are all under `trees.detect_*`.

**Point clouds would not fix this.** They would improve crown *shape* and let the
understory be separated from the canopy, but the 0.5 m surface model already
resolves crowns well enough to place a tree, and AHN has no vegetation class at
all — vegetation sits in "unclassified", so the work would be the same
height-above-ground reasoning at higher resolution and considerably more cost.

### What a tree looks like

A tree used to be a sphere on a prism, which reads as a lollipop from any
distance you can still see the trunk at, and as eight identical lollipops in a
row from closer. Three things fix that, and together they cost four triangles a
tree — 42 to 46 on a real height mix:

- **The crown is pushed out of round** by two frequencies of noise, so it lobes
  rather than merely leans.
- **A mature tree gets a second lobe**, offset sideways and vertically. One
  deformed ellipsoid is still an ellipsoid — push it about as much as you like
  and the outline stays convex, which is what makes a lollipop a lollipop. The
  billowy mass photogrammetry gives you needs more than one lump, and stacking
  the second lobe on the axis is not enough: from above that is still one round
  crown.
- **The trunk tapers, flares at the foot and leans a little**, because a
  cylinder meets the ground like a pipe.

Everything is broadleaf. An earlier version made a third of them conifers, which
is a fair description of a Dutch verge and the wrong thing for these models — a
wood of spikes reads as a Christmas tree farm.

All of it is seeded from the tree's **own position** rather than from a running
generator, so the same tree is the same shape every run. Turning detection off,
or rebuilding one group and not the other, must not reshape the trees that were
already there — and a sequential generator cannot promise that, because the
order it is drawn in changes with the membership.

Detail follows size through the lobe count rather than through a coarser
primitive: one lobe under fourteen metres, two above. A cheaper ball was tried
for saplings and only ever looked like a gem on a stick. The finished cluster is
then scaled to exactly the crown it was asked for — lobes overlap, so their
union is smaller than any one of them implies, and without the fit every tree
came out a sixth shorter than the canopy model measured it to be.

Over a wooded square kilometre that comes to **63 triangles a tree**, against 42
for the sphere-on-a-prism it replaced.

Trees leave in two forms, and you get both:

- Low-poly geometry in the FBX — a trunk prism and a subdivided-octahedron
  canopy, about 42 triangles each, all sharing one `M_tree` material so the whole
  set is a single draw call. Solid geometry rather than crossed billboards, so
  nothing depends on alpha settings surviving FBX and being set up again.
- `trees.json`, a spawn list with position, height, crown radius, trunk
  height and setting, in both RD and the model's local frame, for dropping in
  real Unity tree prefabs instead. *Tools → TerreinLab → Place trees* does
  that with a SpeedTree library (below).

Set `trees.enabled` to `false` to skip them entirely.

### Real trees in Unity

The blobs are right for a map and wrong for a close shot. In Unity, *Tools →
TerreinLab → Place trees* puts a SpeedTree prefab on every tree in
`trees.json`, under `Trees_SpeedTree` in the selected model, and switches the
FBX's `Trees_registered` and `Trees_detected` off rather than deleting them, so
you can switch them back on to compare.

**Which species goes where** is a palette, `Assets/TerreinLab/TreePalette.asset`,
made on first use. Each rule names a setting, a height range and a crown shape,
and the species it may pick; the first rule that matches a tree wins. The
setting comes from the pipeline, which reads it off the ground around each
tree:

| Setting | When |
|---|---|
| `water` | water within 6 m |
| `forest` | five or more other trees within 8 m, on green or unpaved ground |
| `park` | on green ground |
| `yard` | on ground the BGT does not map, which is mostly back gardens |
| `street` | everything else |

**Size.** Each prefab is scaled to the tree's measured height, then stretched
or squeezed across, by up to a quarter, toward its measured crown. A palette
whose height rules fit the species keeps that from showing.

**The same tree every time.** The species and the turn come from a hash of the
tree's RD position, not from a running count, so placing again, or over a
smaller radius, gives each tree the same species as before.

**Wind.** SpeedTree's wind needs a `WindZone`; the tool adds one when no open
scene has one. A radius around the Scene view pivot keeps a first try quick;
0 places the whole area. One undo takes it all back.

**Before the first use**, the SpeedTree `.st` files must be in the project,
and their materials made for URP: with URP the active pipeline, select the
`.st` files and choose *Reimport*. The SpeedTree importer makes its materials
for the pipeline in use, so a library imported before the switch stays pink
until then. The species the palette names are checked when it is read;
one that is missing is left out with a warning.

### Grass and groundcover in Unity

*Tools → TerreinLab → Scatter plants* scatters Megascans grass and
groundcover over the green and unpaved ground `landcover.png` marks, which
lies beside `model.fbx`. *Find Megascans plants* lists the plant folders in
the project; each gets a weight for lawns and for unpaved ground, and the
density, a cap on the total and a seed apply to all of them.

The plants are not GameObjects. A scatter of a million would choke the
Hierarchy, so the positions go into an asset beside the scene, and a
`Plants_Megascans` object in the model draws them with GPU instancing, culled
and with its level of detail chosen for each camera, the Scene view
included. The tool turns instancing on in the plants' materials; they must use
a URP shader.

## Materials

**`M_aerial`** carries `aerial.png` with a top-down planar UV taken from world XY
normalised to the aerial bbox. It goes on the terrain.

**`M_roof`** carries `roofs_00.png`, the same flight over the roofs only, at a
finer resolution (see [Roofs](#roofs)). Each roof triangle's UV is top-down too,
into its building's rectangle on the page, so a roof still lines up with the
ground beside it. With more than one page the materials are `M_roof_00`,
`M_roof_01` and so on, one per page, and a building's roof is always on one
page. `buildings.roof_cm: 0`, and the Draft level, put the roofs back on
`M_aerial` as before, with the planar UV the terrain has.

**Walls** wear rows of the material table (`src/materials.py`,
`src/facades/materials.py`): a shed or a hall profiled steel, a technical
building smooth concrete, a garden shed boards, a car park cast concrete;
every other wall its era's brick, render or stone, as the layout says it is
built (measured where the street photos read it). The wall's colour picks
the brick among its era's by family (red, orange, yellow, dark, grey) and
tints the photograph towards it, in steps of 8 a channel and at most 8
tints a row, so a street of one palette shares a few materials: a tinted
material is named after its row and colour, `Gevel_Baksteen_Rood_985040`.
UVs are metres along the wall and up from the building's ground, over the
photograph's size, so a brick is a brick's size.

**Openings are geometry.** Every exposed wall of at least 1.5 by 2.2 m gets
the openings of its layout (`src/facade_layout.py`, by kind in
`src/facades/layouts.py`): storeys and bays of its era, a door to every
house along its street, a shop front where the BAG or OpenStreetMap says
shop, roller doors on a shed, window bands on an office, lancets on a
church. Each is cut out of the wall's own 3DBAG triangles, set back by its
reveal (Appendix B of `docs/PLAN.md`) and closed by its glass, `Glas`:
dark, smooth and opaque, as the buildings are hollow. A wall another
building stands against, or stands within a metre of, gets none
(`openings_on_open_walls`). Doors go on the walls a look out of which
reaches an OpenStreetMap road within 30 m (`doors_on_houses_with_a_street_side`).

**Parts** stand in front of the glass, merged into the building's object, on
table rows (`src/facades/parts.py`, `edges.py`): a frame in the layout's
frame colour (`Kozijn`) with the bars of its era (a cross before 1920, top
lights to 1945, one pane after) and a stone sill (`Dorpel`) standing out of
the wall; a door's leaf just in front of its glass, panelled in the
layout's door colour (`Deur`), glazed on a shop or an office, steel
(`Staaldeur`) on a shed or a hall, boarded in its own cladding on a garden
shed or a barn, a fanlight over a tall one, a step where the street lies
lower; on a shop front a stall riser, piers and a sign board (`Pui_Bord`)
standing out of the wall with a cornice; a roller door's slats (`Roldeur`);
a zinc gutter (`Goot_Zink`) along every pitched eave, an aluminium trim
(`Daktrim`) along every flat roof's edge, a plinth (`Plint`) along every
wall's foot. Every door, a shed's included, is one of these
(`src/doors.py` says which kind).

**Shop names** go on the sign boards and on the shop signs
(`src/shop_names.py`). A board, or a flat or hanging shop sign, takes the
name of the named OpenStreetMap shop, cafe, office or hotel nearest it in
its own building, within 8 m. A place on the street's floor, or with no
`level`, comes first, one below it next, one upstairs never; an ATM, a bicycle park or a work of art is no name over a
door. Each name is drawn once on `shop_names.png`, in white or near-black
letters on its board's colour (white for a sign alone), and worn by
`M_shop_names`: on a board as a quad 5 mm in front of it, in its building;
on a sign as the UVs of its board's street face (both faces of a hanging
sign's panel). A board or a sign with no name keeps its plain look.

**Pitched roofs**, steeper than 10 degrees (but a crease 3DBAG leaves in a
flat roof, under 8 m² and 25 degrees), wear tiles chosen by their own
8 cm photo (`src/facades/roofs.py`): red clay where a quarter of the photo is
warm, slates on a pale roof from before 1940, dark tiles otherwise,
corrugated steel on a shed, UVs along the eaves and up the slope. Flat roofs
keep the photo, which shows what stands on them.

Building `GroundSurface` faces are dropped — they sit under the terrain.


### The street furniture's materials

The furniture and the barriers are drawn on a colour atlas, each face
pointing its UVs at the middle of one flat patch: one draw call for the whole
streetscape, and everything in it the same plastic.
A galvanised lamp post and a wooden bench differed in colour and nothing
else, and what tells steel from wood on screen is mostly how rough a surface
is, whether it is metal, and the relief a normal map gives it.

So the patch a face points at now picks its row of the material table,
`src/materials.py`, and the face gets that material (`M_kit_metal`,
`M_kit_wood`, `M_kit_red` ...) and UVs boxed out of its own position in metres, so a texture is sampled
at its real size: a 3.6 m bench on a 1.8 m plank photo shows two lengths of
plank. The builders do not know: anything drawn with the atlases is converted
after it is built (`apply_kit_materials` in `blender/scene/materials.py`).

| Surface | Poly Haven asset |
| --- | --- |
| metal, bronze | `blue_metal_plate` |
| paint, red, white, black, green, blue, yellow, grey, orange | `green_metal_rust` |
| wood | `weathered_brown_planks` |
| brick | `brick_wall_10` |
| concrete | `brushed_concrete` |
| stone | `granite_tile` |
| canvas | `rough_linen` |
| rattan | `hessian_230` |
| terracotta | `clay_plaster` |
| hedge | drawn (`drawn:leaf`) |
| glass, water | none: smooth, no texture |

**Surfaces that differ only in colour share one set.** The paint photograph
is reduced to a light grey grain and the colour goes on the material, so nine
paint colours cost one download and one set of maps. Wood, brick and stone
keep the photograph's own colour, which is half of what makes them read as
what they are.

Each set is `kit_<asset>.png`, a `*_normal.png` (OpenGL convention, as
Unity's) and a `*_ms.png` laid out as URP's Lit shader reads it: metal in R,
smoothness in A, made by `src/polyhaven.py`. Poly Haven publishes AO, roughness and metal packed in one `arm` file,
which is one download for both. Assets were picked by looking at them: the
obvious `metal_plate_02` has panel seams every half metre, which on a bollard
look like a fault.

`export.pbr_materials: false` keeps the flat atlases;
`export.pbr_photo_textures: false` draws every set instead of downloading it,
offline and identical every run; `export.pbr_texture_px` (1024) is the size
of each map. The download is cached under `work/_textures/` for every area,
and a set that cannot be had is drawn without failing the run.

**`materials.json`** lists every material in the model as Unity's Lit shader
should have it: the maps, the colour that multiplies the base map, metalness
and smoothness where there is no map, and whether it is clipped and
two-sided. The FBX carries a colour map, a normal map and a diffuse colour and
loses the rest, so the Unity importer reads this file and applies it (see
[Importing into Unity](#importing-into-unity)). Materials made without a
description of their own are read off their node trees, the kerb's too, which
the curb generator puts on in geometry nodes.

### The kit's models

The street furniture, the terraces, the statues, the containers and the
cranes are modelled pieces, not boxes. They are `.glb` files in
`assets/kit/`, made in Blender by the builders in `blender/kit/`. To remake
them, open `assets/kit/kit.blend` and run `from kit.build import build;
build()` with `blender/` on Blender's Python path. Each piece has a triangle budget in
its node's extras (`kit_budget`), and `tests/test_kit_assets.py` keeps it to
that budget.

`src/kit_models.py` reads them with numpy, without a glTF library. It turns
glTF's Y up back to Z up, and writes every piece to
`work/<area>/kit_models.npz` for the Blender stage. A piece is modelled
once, at one size, and the extras say how to fit it to its spot:

| Extra | What it does |
| --- | --- |
| `kit_stretch_z` | a lamp post or a sign pole gets longer between these two heights; its head keeps its shape |
| `kit_stretch_x`, `kit_length_m`, `kit_section` | a crane member gets longer along X, and a `unit` section is scaled to the member's width and depth |
| `kit_top_m` | where a statue's plinth ends, and the figure stands |
| `kit_stands` | where a bicycle's front wheel goes in a rack |
| `kit_bay_m` | the spacing of the posts on a catwalk, and of the bays in a jib |

A face's material names its atlas patch (`metal`, `wood`, `red` ...) or a
`swap_` slot that the placement fills: a bicycle's frame, a parasol's
canvas, a crane's paint. The models keep their own normals, so a rounded
bin looks round at 300 triangles.

Most kinds are drawn with a model (`MODELLED` in
`blender/scene/furniture.py`). A kind that has no model yet is still drawn
as boxes. If a model file is missing, the Blender stage logs the kinds it
could not draw.

## Collision shapes

Off by default (`export.collision`, or "Add simplified shapes for physics" in
the UI). This is for driving or flying something through the model rather than
looking at it, and it costs FBX size that most imports do not want.

Three extra objects appear, and a fourth where the motorway has guardrails; only these earn their place:

| Object | What it is | Against the drawn mesh |
|---|---|---|
| `Collision_Trees` | a trunk prism and a box round the canopy, per tree | 28 triangles against 52–84, so **2.3×** cheaper over a real height mix — or 16 with `export.collision_tree_crowns` off, **4×** |
| `Collision_Barriers` | the same walls and fences, fattened | one extra prism per thin run |
| `Collision_Buildings` | the plain shell: every wall as 3DBAG gave it, before the openings were cut, the roofs and the passages | the drawn `Pand_*` carry every reveal, frame and sill |
| `Collision_Guardrails` | a block along each guardrail, from the rail's face back over its posts and from below the ground to the rail's top, fattened as a fence is | 8 triangles per post against the drawn 20; 13,000 over the Hazeldonk A16 square |

Everything else in the scene is already the right shape to collide with, and
`metadata.json` names which object to use for each layer instead of shipping a
copy of a mesh that is already minimal:

```json
"collision": {
  "objects": {"Collision_Trees": 365204, "Collision_Barriers": 5120},
  "reuses_its_own_mesh": {"*_Terrein, *_Wegen, ...": "...", "*_Water": "..."},
  "note": "Add a Mesh Collider to each Collision_* object and untick ..."
}
```

In Unity: select the `Collision_*` objects, add a Mesh Collider, untick Mesh
Renderer. That is the whole setup, which is the point of the naming.

**A fence is 6 cm thick, and that is thin enough to fly through.** This is the
reason the barrier proxies exist. Unity's default physics step is 50 Hz with
discrete collision detection, so a body doing 20 m/s moves 40 cm between steps:
it starts one side of the panel, finishes the other, and no contact is ever
generated. `barriers.collision_thickness_m` defaults to 0.30 m, which covers
15 m/s and is invisible because the drawn fence stays 6 cm. Above that, set the
moving body's Collision Detection to **Continuous Dynamic** as well — that
cannot tunnel at any speed, and thickening is a mitigation rather than the cure.
A guardrail's beam is 8 cm deep, rail and post 18 cm together, so its block is
fattened to the same 0.30 m, onto the verge behind the rail and never into the
carriageway in front of it, where a car would meet a wall it cannot see.

Which dimension gets fattened depends on how the barrier was surveyed. A line
barrier is a swept prism, so its `thickness_m` is the thin direction. An area
barrier takes its width from its own outline — the BGT only draws a wall as a
polygon when it is wider than half a metre — so there the thin direction is
`height_m`, and that matters for one family: an awning is a 12 cm plate hanging
2.4 m up, and something climbing a facade goes straight through it.

**A collider has to contain what it stands in for, and a plausible-looking one
does not.** The first tree proxy here was the ellipsoid inscribed in the
canopy's bounding box: 32 triangles, convex, a good visual fit. Measured
against the drawn vertices, foliage stuck up to **4.3 m** out of it, because
the drawn crown fills that box while an inscribed ellipsoid only touches it on
the axes. A drone would have flown through visible leaves and felt nothing.

So the canopy proxy is the box itself — fewer triangles, and it contains the
drawn crown by construction, since that is the box the lobes were scaled to
fit. Where it is wrong it is wrong in the safe direction. The cost is invisible
margin at the corners: 2.2 m on a 7 m tree, 8.9 m on a 25 m one, measured to
the nearest drawn foliage. If flying close to trees matters more than never
clipping them, turn `export.collision_tree_crowns` off and only wood is solid.

A test contains every drawn vertex inside its own proxy, over a height sweep
and at the one position in the whole hash where a tall tree leans its hardest
— the only case where the trunk prism needs the lean added to its radius, and
one that a sweep of ordinary positions never produces.

## Choices worth knowing about

Some of these differ from the original plan, because the services or the export
format turned out to require it.

**The facade is a generated image, not a Blender node material.** Procedural node
graphs do not survive FBX export; Unity would receive a flat grey material and
the walls would lose their pattern entirely. `src/facade.py` generates the same
kind of pattern offline with Pillow, which keeps it procedural and parametric
while staying inside what FBX can carry. This is the plan's own stated fallback,
promoted to the default because it is the only version that reaches Unity.

**Every 3DBAG page is decoded with its own transform.** The API returns a
`transform` per page and *it changes between pages*. Merging raw CityJSON pages
and applying one transform afterwards silently warps every page but the first.
`buildings.py` decodes each page to real RD coordinates before merging anything.

**The aerial image is a mosaic, always.** The PDOK WMS advertises
MaxWidth/MaxHeight of 2500 and refuses a 4096 px request with `image size too
large` — delivered as an XML document under HTTP 200, so the status code alone
never proves success. A 4096 px image is stitched from 3x3 tiles. The WMTS
mosaic fallback exists and is covered by a test, since a fallback nothing
exercises is a fallback that does not work.

**The WMS layer name is not its title.** `Luchtfoto Actueel Ortho 8cm RGB` is the
title; GetMap wants `Actueel_orthoHR`. The config accepts either and resolves it
against the capabilities document. GetMap only offers `image/jpeg`, so tiles
arrive as JPEG and are written out as one PNG.

**EPSG:28992 is easting-first in both WMS 1.1.1 and 1.3.0** for this service.
Sending northing first returns a blank white image rather than an error, so
`imagery.py` also rejects a uniformly flat result.

**owslib is not used.** For the AHN WCS it follows the operation URL advertised in
the capabilities document, which currently 404s, and it serialises a list-valued
coverage id into the query string. A plain GET avoids both.

**A DTM over a city centre is mostly holes, by design.** Buildings are removed
from the bare-earth model, so around 49% of the source pixels over Utrecht
centre are nodata (the marker is float32 max, ~3.4e38, not zero and not NaN).
Filling those is a routine step: source pixels are block-averaged onto the
target grid, then remaining gaps grow inward from their edges.

**Buildings are assigned to the area containing their centre.** The API returns
every building that *intersects* the bbox, whole. Near Utrecht Centraal that
pulls in the Jaarbeurs halls — one 296 x 462 m object whose centre lies 300 m
outside the box — which on its own stretched the model 360 m past the terrain.
The centroid rule is the usual tiling convention: each building belongs to
exactly one tile, and geometry is never cut open. Set
`buildings.clip_mode: "intersect"` for full coverage with an unbounded overhang.

**Every building is its own object.** One merged mesh was cheaper to draw and
impossible to edit: deleting a building, or moving one aside for a scenario,
meant cutting it out of a mesh holding a thousand others. Unity's static
batching recovers the draw calls for buildings that do not move.

**Wall bases are pushed below the terrain.** Because the DTM's building-shaped
holes are filled by interpolation, the reconstructed ground can sit slightly
above a building's own base. Since the `GroundSurface` is dropped, that would
show as a gap under the walls, so each wall base is extended down past the lowest
terrain sample under its footprint.

## Validation

Every run writes `work/<area>/validation.json` and exits non-zero if anything
fails. The checks cover the bbox size and RD domain, terrain coverage, gap fill
and NAP plausibility, building count, heights and triangulation, whether every
building actually reaches the terrain, aerial size, content and georeference, the
output files, model span and centring, and a re-import of the exported FBX to
re-measure it.

A run over 400 m of Bronbeek in Arnhem (`golden/woonwijk.json`), offline,
passes 69 of 72 checks with 3 warnings in about 70 seconds: a ground of 15,426
faces, 673 buildings, 1,103 trees, 1,796 objects and 197,847 triangles in all,
a 15 MB FBX and a 3 MB `.blend`.

The ground checks are the ones to read after a change to it, most read back
from what Blender built: `ground_layers_built` (every road, walkway and grass
object is in the model), `layers_lie_on_the_terrain` (each layer's vertices,
after the modifiers, stand their lift above the terrain, and a walkway no
higher than its kerb), `walkways_have_kerbs` (the curb generator ran),
`terrain_is_one_closed_sheet` (no cracks, no overlaps, nothing upside down),
and `terrain_follows_the_survey`, which holds the coarse terrain to its own
tolerance. `terrain_exported_as_triangles` checks the FBX holds the terrain
cut as the pipeline cut it.

When the roofs have their own photo, four checks read it back:
`roof_atlas_written` (every page on disk at its planned size, with content in
it), `roof_atlas_within_size_cap` (no page over `roof_atlas_px`, and all of them
within `roof_max_mpx`), `roof_uvs_inside_their_rectangles` (every corner of
every roof triangle inside its own building's rectangle, at least the padding
from its edge) and `roofs_use_the_atlas` (Blender put as many roof triangles on
`M_roof` as were planned). `roof_resolution_as_asked` warns when the budget
made the roofs coarser than `roof_cm`. An atlas that could not be fetched is a
warning too: the roofs are then on the aerial, as they were before.

The guardrails have three: `guardrails_present` (how many metres, posts and
triangles, and a warning where a motorway with verges has none),
`guardrails_on_the_verge` (every post and every point of the rail's face on a
face of grass, open ground or a hard verge, read off the ground's own faces
rather than the distances the rails were laid out by) and
`guardrails_stand_on_the_ground` (read back from Blender: the object has every
post foot and rail top the layout placed, no corner of any foot is less than
8 cm into the ground as built, so none is in the air, and the top of the
rail's face is within 2 cm of 0.75 m above that ground at every post; where a
post stands on a bridge that ground is the street on its deck, and never the
street of a bridge overhead).

`web_view_written` says whether the 3D view was written. It only ever warns:
the model is whole without it, and the page writes the view from the `.blend`
when it finds none.

## Attribution

The sources are open but they ask for credit, and 3DBAG requires a copyright
notice on reuse. `ATTRIBUTION.txt` is written next to every model.

- **3DBAG** — 3D geoinformation research group, TU Delft, and Kadaster (CC BY 4.0)
- **AHN** — Actueel Hoogtebestand Nederland via PDOK (CC BY 4.0)
- **Aerial** — PDOK / Beeldmateriaal Nederland (CC BY 4.0)
- **Trees, water, land cover, road surfaces, railway track, bridges, tunnels,
  street furniture, parking bays and mooring posts** — BGT (Basisregistratie
  Grootschalige Topografie) via PDOK (CC BY 4.0)
- **Building function** — BAG (Basisregistratie Adressen en Gebouwen) via PDOK
  (CC BY 4.0)
- **Road centrelines and street names** — NWB-Wegen (Nationaal Wegenbestand),
  Rijkswaterstaat, via PDOK (CC0)
- **Traffic signs**: the NDW traffic sign register (Nationaal Dataportaal
  Wegverkeer), published as open data. NDW names no licence; copies on
  data.overheid.nl are listed under CC0 and CC BY 4.0, and the credit line
  covers both.
- **Traffic sign artwork**: the RVV 1990 signs from Wikimedia Commons, public
  domain because a regulation carries no copyright (Auteurswet article 11).
**Public charging points** — NDW charging point register (CC0)
- **Bridge clearances, locks and weirs** — the water boards' register (IMWA),
  Het Waterschapshuis via PDOK (CC BY-SA 4.0); `waterworks.json` is shared
  under the same licence
- **Building types** — BRT TOP10NL, Kadaster via PDOK (CC BY 4.0)
- **Rijksmonumenten** — national monument register, Rijksdienst voor het
  Cultureel Erfgoed
- **Wind turbines** — RIVM Atlas Leefomgeving
- **Lane counts, crossings, speed humps, signalled junctions and building
  kinds** —
  © OpenStreetMap contributors (ODbL). Credited in `ATTRIBUTION.txt` only when
  a model actually contains OpenStreetMap data; the ODbL asks that you keep
  that credit with the model.
- **Wall surfaces** — [Poly Haven](https://polyhaven.com) (CC0). No attribution
  is required for these; they are credited because it is the decent thing, and
  listed here so you know nothing in the model carries an obligation you did not
  choose.
- **Street photos** — Mapillary contributors (CC BY-SA 4.0), when a run used
  them
