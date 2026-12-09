"""The buildings' walls and roofs as geometry on table materials (package B).

* `materials`: which row of the material table (`src/materials.py`) a wall
  or a roof wears, and the wall colour it is tinted to.
* `layouts`: the openings of every exposed wall, from its building's kind:
  a house's windows and door (`facade_layout.layout_from_data`), a shed's
  roller doors, an office's window bands, nothing on a mast.
* `walls`: every wall cut along its openings into a grid, the wall cells on
  their material with UVs in metres along the wall and up, the opening
  cells on the painted openings.
* `openings`: the painted openings, one small atlas of windows, doors and
  shop fronts every opening cell is stretched over until they are geometry.
* `roofs`: pitched roofs on tiles, slates, thatch or corrugated steel by
  the colour of their own photo, UVs along the eaves and up the slope; flat
  roofs keep the photo.
* `sets`: the texture sets of the rows the model wears, tinted where a wall
  colour asks for it.
"""
