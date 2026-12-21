"""The kit models: street furniture, terrace sets and the crane parts, built
with bpy and exported to ``assets/kit/*.glb`` for the pipeline to place.

Runs inside Blender (the GUI with the Blender MCP, or ``blender --background``),
imported as ``kit`` from the folder above it, the way ``scene`` is::

    import sys
    sys.path.insert(0, r"<repo>/map_pipeline/blender")
    from kit.build import build
    build(["bench", "crane_kit"])      # rebuild and export; build() does all

Modules: `lib` (the Kit builder, sections, export), `street` (street
furniture, bikes, containers, transit), `terrace` (chair, table, parasol,
planter), `crane` (the crane part kit), `crane_demo` (the three cranes put
together from the parts, the way the reader will) and `build`.

Conventions, agreed for every piece:

* Z up, metres, origin at the foot centre.
* Along-the-road pieces: +X along the road, +Y (the front) towards it.
  Towards-the-road pieces (a lamp's arm, a stop's flag): +X towards the road.
* Material names are the furniture atlas's cells (``src/atlases.py``), the
  harbour's own (``Kraan_*``), or ``swap_*`` placeholders the reader replaces
  per object.
* Every piece has a triangle budget (``kit_budget``); tests/test_kit_assets.py
  holds the exported files to it.
"""
