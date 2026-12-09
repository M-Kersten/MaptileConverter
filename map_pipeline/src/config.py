"""Config loading, with defaults for everything the plan leaves implicit.

``config.json`` only has to carry the interesting bits. Every knob below has a
default that works for a 1 km² area, so a minimal config stays readable.
"""

from __future__ import annotations

import copy
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .facade import MAX_LOOKS_PER_ERA
from .geo import BBox, GeoContext, parse_bbox, validate_bbox

LOG = logging.getLogger(__name__)

# The aerial layer is an 8 cm ortho, so a 1 km area resolves fully at about
# 12500 px. Above that the pipeline is upsampling a JPEG, not gaining detail.
AERIAL_SOURCE_M_PER_PX = 0.08

DEFAULTS: dict[str, Any] = {
    "name": "demo_area",
    # How the ground is built. "layered" is the way the modellers build it by
    # hand: a coarse terrain with roads, walkways and grass as separate flat
    # objects on top and the curb generator on every walkway (see
    # src/layered.py). "survey" is the dense terrain that follows the survey
    # to the centimetre, with every street its own quad-strip object.
    "style": "layered",
    "layered": {
        # What every ground object's name starts with; empty takes the area
        # name ("hazeldonk" gives Hazeldonk_Terrein, Hazeldonk_Snelweg).
        "prefix": "",
        # How far a surveyed point may be from the ground before the checks
        # warn, and what the "triangles" mesher refines to. The hand-made
        # Hazeldonk terrain is within 0.98 m on 95% of the ground.
        "tolerance_m": 0.5,
        # How far a simplified outline may stray from the BGT's.
        "outline_m": 0.25,
        # How the ground is laid out: "quads", rows along the outlines and one
        # grid of square_m squares everywhere, turned to the way the streets
        # run; "ribcage", no grid -- ribs across what is narrow and a lattice
        # turned to each space in what is wide, 2 x square_m where the ground
        # allows, with triangles at the edges; or "triangles", the
        # triangulation refined until it is within tolerance_m everywhere.
        "mesher": "quads",
        # The size of the grid squares, the same everywhere, and the spacing
        # of the points along every outline: rounded to whole survey grid
        # squares. 8 has about a third of the faces of 4 over open ground.
        "square_m": 4.0,
        # How far below the water level a ditch is cut.
        "ditch_depth_m": 0.6,
        # A flat water surface over every BGT water, as an object of its own
        # (<prefix>_Water), at the level read from the survey.
        "water_surface": True,
        # Added to every water level: a tide. The survey's level is whatever
        # the tide was the day it was flown; +1.0 over Rotterdam is about high
        # water. In Blender the water object can be moved up and down too.
        "water_level_offset_m": 0.0,
        # Quay faces along the BGT quay walls, jetties and pontoons as decks,
        # mooring posts as posts (src/harbour.py).
        "harbour": True,
        # On top of that: piles under the jetties, kerbs, bollards and quay
        # ladders; the BGT's crane rails with the cranes the surface model
        # saw on them; and the container stacks it saw (src/terminal.py).
        "harbour_fittings": True,
        "harbour_cranes": True,
        "harbour_containers": True,

        # Steel guardrails along the motorway's verges and down its central
        # reservation, as one object (<prefix>_Geleiderail; src/guardrails.py).
        "guardrails": True,
        # The curb generator on every walkway and traffic island. Needs
        # Blender 5; with an older one the walkways stay flat.
        "kerbs": True,
        # Lay a walkway the survey shows level with the road beside it as
        # road, without a kerb: an old centre's pedestrian street is paved
        # from wall to wall. False kerbs every walkway, as the modellers'
        # hand-made file does.
        "flush_walkways": True,
        # The walls between a canal street and its wharf (BGT keermuur): the
        # ground drops at them, and a brick wall with the cellars' doors in it
        # stands on each, as along Utrecht's Oudegracht (src/werf.py).
        "werven": True,
        # Photographed paving (Poly Haven, CC0) on every road, walkway and
        # lawn, in the material the BGT says it is paved with and the colour
        # the street photos or the aerial show. False keeps the flat colours
        # of the hand-made file.
        "paving": True,
        # The modellers' own settings for it.
        "curb": {
            "width_m": 0.3,
            "height_m": 0.15,
            "height_offset_curb_m": 0.02,
            "slant": 0.6,
            "bevel_m": 0.02,
            "bevel_inner_m": 0.015,
            "walkway_height_offset_m": 0.05,
            "bevel_curb_outer": True,
            "bevel_curb_inner": True,
            "smooth_angle_deg": 46.0,
            # Empty keeps each walkway's own material (Beton_Geel, or Gras on
            # a green island); a name puts that material on every walkway.
            "walkway_material": "",
            "curb_material": "Beton",
        },
    },
    "aerial": {
        "layer": "Luchtfoto Actueel Ortho 8cm RGB",
        "size_px": 4096,
        # How much of the flown sun to take back out, 0 to 1. The ortho is
        # shot on one morning in late winter, so every roof and every square
        # metre of ground carries a hard shadow at one sun angle -- measured
        # over Bronbeek, about 20 m long at 23 degrees elevation, across 29%
        # of the photo. An engine lighting the scene at any other hour then
        # has two suns disagreeing. 0 leaves the photo as flown.
        "deshadow": 1.0,
        # The PDOK WMS advertises MaxWidth/MaxHeight of 2500 and answers
        # anything larger with a ServiceException, so the mosaic is not
        # optional above 2500 px. Kept below the cap for headroom.
        "max_request_px": 2000,
        "wms_url": "https://service.pdok.nl/hwh/luchtfotorgb/wms/v1_0",
        "wmts_url": "https://service.pdok.nl/hwh/luchtfotorgb/wmts/v1_0",
        # The service only offers image/jpeg for GetMap. Tiles come back as
        # JPEG and are written out as a single PNG.
        "request_format": "image/jpeg",
        "timeout_s": 180,
        "max_retries": 4,
    },
    "terrain": {
        "ahn_model": "DTM",
        "resolution_m": 0.5,
        # Spacing of the terrain grid, in metres. A regular grid of quads,
        # because it is edited: sculpting, loop selection and subdivision all
        # expect rows and columns. Measured against the 0.5 m survey over
        # Bronbeek: 2 m is within 11 cm on 95% of the ground at 251k vertices;
        # 4 m within 22 cm at 63k; 1 m within 6 cm at 1M.
        "grid_m": 2.0,
        # Outlines the terrain's edges follow: the waterline, the road edge,
        # the building outline, each with a row of quads along it and the grid
        # inside. Empty gives the plain grid.
        "feature_edges": ["water", "roads", "buildings"],
        "wcs_url": "https://service.pdok.nl/rws/ahn/wcs/v1_0",
        "timeout_s": 300,
        "max_retries": 4,
        # DTM strips buildings out, so dense city centres come back mostly
        # nodata. Filling is a normal part of the job, not an error path.
        "max_nodata_fraction": 0.95,
        # Passes of smoothing over the ground the filler invented under
        # buildings and water. Measured ground is never smoothed.
        "smooth_iterations": 1,
    },
    "buildings": {
        "lod": "2.2",
        "api_url": "https://api.3dbag.nl/collections/pand/items",
        # 3DBAG publishes the same LoD2.2 data twice, on two separate services.
        # api.3dbag.nl is the one that goes down, so a run that cannot reach it
        # falls through to the static CityJSON tiles on data.3dbag.nl instead of
        # failing. Put "tiles" first to skip the API entirely; the tiles are
        # cached across areas and runs, so a warm cache needs no network.
        "sources": ["api", "tiles"],
        "tiles_url": "https://data.3dbag.nl/{version}/tiles",
        "tiles_index_url": "https://data.3dbag.nl/api/BAG3D/wfs",
        # 3DBAG keeps every dated release and publishes no "latest" alias, so
        # this is bumped by hand. Releases are listed at 3dbag.nl/en/download.
        "tiles_version": "v20250903",
        # A short knock on the API before committing the full timeout budget:
        # without it a dead API costs timeout x retries before the fallback
        # gets a turn, which is long enough that people kill the run instead.
        "probe_url": "https://api.3dbag.nl/collections/pand",
        "probe_timeout_s": 8.0,
        "page_limit": 500,
        "timeout_s": 180,
        "max_retries": 4,
        "max_pages": 2000,
        # Anything taller than this in a 1 km² Dutch area is a data error.
        "max_height_m": 200.0,
        "min_height_m": 1.0,
        # Buildings are pushed this far below the terrain under their footprint
        # so no gap opens up where AHN and the 3DBAG ground level disagree.
        "ground_skirt_m": 0.5,
        # "centroid" assigns each building to the area containing its centre,
        # which keeps the model bounded without cutting geometry open.
        # "intersect" keeps every building the API returns.
        "clip_mode": "centroid",
        # A road or water at ground level inside a building's footprint runs
        # under it: 3DBAG stands the building on it anyway, so a tunnel is cut
        # through its base and lined. How high is drawn, not measured; see
        # src/passages.py and the README.
        "passages": {
            "enabled": True,
            # Ceiling above the highest ground under the passage, by what
            # passes: road, footpath or cycle path, railway, water, and the
            # paving -- a platform, a forecourt -- that widens one of those.
            "clearance_m": {
                "road": 4.5, "path": 3.0, "rail": 6.0, "water": 3.0, "paved": 3.0,
            },
            # A building that leaves less than this under its lowest roof is
            # left whole.
            "min_headroom_m": 2.2,
            # Narrower or smaller than this is the BGT and the BAG disagreeing
            # about where a facade is, not a passage.
            "min_width_m": 1.0,
            "min_area_m2": 4.0,
            # The ceiling stays this far below the lowest roof over it.
            "slab_m": 0.5,
        },

        # Roofs get their own photo, finer than the ground's, fetched only
        # where the roofs are and packed into roofs_00.png and up (see
        # src/roofs.py). Set by `detail`. 0 puts the roofs back on the aerial,
        # as they were before. The ortho is 8 cm, so finer is clamped to that.
        "roof_cm": 10,
        # The most pixels all roof pages together may hold. When the roofs of
        # an area need more at roof_cm, they are fetched coarser and the run
        # says so. Over Utrecht centre, roofs at 10 cm come to 29 Mpx per
        # quarter square kilometre.
        "roof_max_mpx": 48,
        # The largest a page may be. WebGL and many GPUs stop at 8192; Unity
        # imports up to 16384.
        "roof_atlas_px": 8192,
        # Photo kept around each roof inside its rectangle, so a mipmap does
        # not blend the roof with whatever was packed beside it.
        "roof_padding_px": 4,
    },
    "facade": {
        # Churches, towers and rijksmonumenten from TOP10NL and the monument
        # register, so a church gets a church's wall whatever its storeys.
        "landmarks": True,
        # One storey per texture tile vertically, so windows line up per floor
        # whatever the building height.
        "floor_height_m": 3.0,
        "tile_width_m": 4.0,
        "texture_px": 512,
        # One style per era. 3DBAG supplies a construction year on effectively
        # every building, and era predicts a facade far better than height.
        # Set to 1 for a single wall material.
        "variants": 5,
        # The most looks any one era may get. Looks are handed out per era in
        # proportion to how many buildings that era actually holds, so this is
        # a ceiling rather than a count: an area with sixteen pre-1920 houses
        # spends one texture on them however high this goes. Measured over
        # Bronbeek -- 1322 buildings, 73% of them interbellum -- a flat 12
        # would cost 62 wall textures where the allocation costs 20.
        # 1 switches the whole thing off and gives one wall per era.
        "looks_per_era": 12,
        # How many buildings of one era should share a texture. The lever that
        # actually decides how repetitive a street looks; lower buys variety
        # with textures. At Bronbeek 80 puts 81 houses on the busiest wall,
        # against 967 before any of this.
        "buildings_per_look": 80,
        "seed": 20240501,
        # A normal map gives the windows and storey bands real relief under a
        # moving light. It costs one extra texture and exports through FBX.
        "normal_map": True,
        "relief_depth": 0.035,
        # A distinct ground storey is what stops a facade reading as a
        # repeating grid. Walls are cut at this height to carry it.
        "ground_floor": True,
        "ground_floor_height_m": 3.6,
        # Buildings without ordinary storeys get their own spacing. A church
        # bay and a warehouse bay are both much larger than a domestic one.
        "monumental_tile_m": 7.0,
        "monumental_bay_m": 9.0,
        "industrial_tile_m": 9.0,
        "industrial_bay_m": 6.0,
        # Photographed masonry under the generated windows, from Poly Haven
        # (CC0). Downloaded once and cached under work/_textures, so only the
        # first run needs the network; set false to stay fully procedural.
        "photo_textures": True,
        # How far the photograph is pulled towards the era's colour. 0 keeps
        # the photograph as shot, 1 lands it exactly on the palette.
        "photo_tint": 0.6,
        # Draw every exposed wall for itself (src/wall_atlas.py): storeys
        # fitted to its height, windows centred in its bays, a door, a shop
        # front where the BAG says shop; and where the street photos read a
        # wall well enough, its measured layout and colours. False keeps the
        # era tiles on every wall.
        "drawn_walls": True,
        # The most walls drawn, measured walls first, then the largest; the
        # rest keep their era tile. 25 px/m draws a 6 cm window frame.
        "drawn_walls_max": 1500,
        "drawn_px_per_m": 25.0,
        "drawn_page_px": 4096,
        # How well a wall has to be read before its own layout is drawn
        # rather than the registers' in the colours it was seen in.
        "drawn_min_quality": 0.5,
    },
    "trees": {
        "enabled": True,
        # BGT registers individual trees as points. Heights come from AHN.
        "api_url": (
            "https://api.pdok.nl/lv/bgt/ogc/v1/collections/"
            "vegetatieobject_punt/items"
        ),
        "wcs_url": "https://service.pdok.nl/rws/ahn/wcs/v1_0",
        "page_limit": 1000,
        "timeout_s": 180,
        "max_retries": 4,
        "max_pages": 200,
        # A BGT point marks the trunk; the crown top is metres off it, so the
        # canopy height is the local maximum within this radius.
        "crown_search_m": 3.0,
        "min_height_m": 2.0,
        "max_height_m": 40.0,
        "default_height_m": 7.0,
        "crown_radius_ratio": 0.26,
        "trunk_height_ratio": 0.38,
        # How far the aerial is darkened under a canopy, 0 to 1. Dutch orthos
        # are flown leaf-off on purpose, so the ground under a tree is
        # photographed in full sun and the leafy tree the model then stands
        # over it reads as not touching the ground. Ambient occlusion, not a
        # sun shadow: it is correct at any time of day and adds to a
        # real-time shadow instead of fighting it. 0 leaves the photo alone.
        "ground_shade": 0.35,
        # The BGT tree register is a municipal asset list, not a survey of
        # vegetation: over one square kilometre of Utrecht centre 45% of the
        # canopy above 2.5 m is nowhere near a registered tree, and the
        # register is at its best in a city centre. The rest is found in the
        # canopy height model. Detected trees stay flagged, and arrive as their
        # own object, because the detector is good rather than perfect.
        "detect": True,
        # Below this a crown is a shrub, and shrubs are not worth a tree mesh.
        "detect_min_height_m": 3.0,
        # And above this it is a structure, not a tree. Urban trees top out
        # around thirty metres; the forty-metre "trees" the first run found
        # were one tower the building footprints do not cover.
        "detect_max_height_m": 30.0,
        # Extra clearance from a building per metre of height. Measured: 65% of
        # detections above 25 m sat within 5 m of a building against 32% of
        # those under 10 m, so height near a roof is the tell.
        "detect_clearance_per_metre": 0.15,
        # How rough the surface has to be. Once the building footprints are
        # masked this is what rejects scaffolding, roof plant and lorries:
        # roughness at a registered tree runs to a median of 3.1 m against
        # 0.67 m on a roof.
        "detect_min_roughness_m": 0.4,
        # A roof overhangs its own footprint, and without this clearance the
        # eaves read as a line of trees along every terrace.
        "detect_eaves_clearance_m": 2.0,
        # No two detected trees closer than this, whatever their crowns say.
        "detect_min_spacing_m": 3.0,
        # A found peak has to be a crown of its own, measured over the disk
        # it would be drawn with. Fill: the share of that disk above the
        # detection floor; a lamp post or catenary mast is one cell of it.
        # Texture: the share of the crown that is speckled, as lidar falling
        # into leaves is; a roof the footprints miss -- a station canopy, a
        # dome -- is a surface. Shoulder: nothing within this many metres
        # stands more than the rise above the peak, or the peak is the flank
        # of another crown. 0 turns each one off.
        "detect_min_crown_fill": 0.15,
        "detect_min_crown_texture": 0.4,
        "detect_shoulder_m": 1.5,
        "detect_shoulder_rise_m": 1.0,
        # Surfaces a found tree is not allowed to stand on. A tall rough thing
        # on a carriageway is a lorry, a bus or scaffolding far more often than
        # a tree: 9.5% of everything found over a square kilometre of
        # Gelderland was standing on one. Avenues exist and this costs the odd
        # real one, which is a good trade at ten to one -- and it is only
        # applied to what the detector found, never to a surveyed trunk.
        #
        # Footpaths included, on second thoughts. They were left out to protect
        # the tree in a pit on a pedestrianised street -- but a surveyed tree is
        # never filtered by this at all, so the exclusion protected nothing and
        # cost a great deal: footpath is 305 of the 871 road parts over the
        # Gelderland square, and in a park every winding path through the lawns
        # is one. Trees were standing on them.
        "detect_off_surfaces": [
            "road_asphalt", "road_brick", "cycle_path", "parking",
            "transit_lane", "footpath",
        ],
        # Surfaces where a found tree must also have a crown, not a flat top.
        # Lorry parks and depot yards are not parking bays in the BGT but
        # "erf" or paving, and the trailers parked on them are 4 m tall and
        # rough at the edges: over the Hazeldonk square 991 found trees stood
        # on yards, 91% of them grey in the photo. Masking yards outright would
        # take the gardens and the woodland the BGT also files as "erf" with
        # them, so here a tree is only refused when its top is flat: more than
        # `detect_flat_top_share` of the window around the peak within
        # `detect_flat_top_tolerance_m` of it. A crown is round and runs about
        # 1% of that window; a trailer roof runs 20 to 60%.
        "detect_flat_top_on": ["paved"],
        "detect_flat_top_share": 0.15,
        "detect_flat_top_tolerance_m": 0.25,
        "detect_flat_top_window_m": 4.5,
        "geometry": True,
        "texture_px": 512,
    },
    "surfaces": {
        # Water is the reason this exists: lidar does not reflect off it, so
        # the DTM is mostly empty over a canal and the gap filler turns every
        # one into a bulge. BGT outlines replace the guesswork.
        "water": True,
        "land_cover": True,
        # Roads as their own geometry: quads across every street, cut along
        # the national road network (NWB), one object per street.
        "road_geometry": True,
        "nwb_url": (
            "https://api.pdok.nl/rws/nationaal-wegenbestand-wegen/ogc/v1/"
            "collections/wegvakken/items"
        ),
        # How far the road surface floats above the surveyed ground. The
        # terrain is pushed down under it as well, so this only has to keep
        # the two apart, not clear the terrain's error.
        "road_lift_m": 0.03,
        # Height of the kerb between a footway and the carriageway beside it.
        "kerb_m": 0.10,
        # How far above a water surface a path crossing it is held. The
        # bare-earth grid has a hole over every body and the filler dips across
        # it -- 1.45 m below its own bank over the Gelderland square -- so a
        # footpath draped on that follows it under the water.
        "road_water_clearance_m": 0.25,
        # How far the bed is sunk below the water surface.
        "water_depth_m": 1.2,
        # Grain mixed into the aerial per surface class, to counter how mushy
        # an ortho looks close up. 0 disables it.
        "detail_strength": 0.22,
        "page_limit": 1000,
        "timeout_s": 180,
        "max_retries": 4,
        "max_pages": 200,
    },
    "furniture": {
        "enabled": True,
        # OpenStreetMap fills in what the municipality did not register:
        # bicycle racks, litter bins, post boxes. Only where the BGT has no
        # object of the same kind close by.
        "osm": True,
        # Public charging points from NDW's national register.
        "chargers": True,
        # Tables, chairs and parasols in front of every cafe OpenStreetMap
        # says has seats outside.
        "terraces": True,
        # A ceiling on bicycles in racks, which are the one piece of
        # furniture that comes by the thousand near a station.
        "max_bicycles": 1500,
        "page_limit": 1000,
        "timeout_s": 180,
        "max_retries": 4,
        "max_pages": 200,
        "lamp_height_m": 5.0,
        "bollard_height_m": 0.9,
        "bench_length_m": 1.8,
        # The BGT gives a position and a type but no size, so the proxies need
        # a height from somewhere. These two are the only ones tall enough to
        # be worth arguing about.
        "flagpole_height_m": 7.0,
        "catenary_height_m": 7.5,
        # What the BGT does not register, from OpenStreetMap: benches, bins,
        # bicycle racks, fountains, post boxes, statues and memorials, and the
        # café terraces (src/street_objects.py, src/terraces.py). Westerwolde
        # and Súdwest-Fryslân register no street furniture at all.
        "osm": True,
        "osm_url": "https://api.openstreetmap.org/api/0.6/map",
        "terraces": True,
        # Objects Mapillary's detectors found in its photos and placed on the
        # map: shop signs, bins, bike racks, lampposts, traffic signs, manhole
        # covers. Needs the Mapillary source on (photos.mapillary).
        "mapillary_objects": True,
    },
    "signs": {
        # Traffic signs from NDW's national register: which sign, which way it
        # faces, what the plates under it say. 696 signs on about 570 poles
        # over one square kilometre of Utrecht, where the BGT has 16 bare posts.
        "enabled": True,
        "api_url": "https://data.ndw.nu/api/rest/static-road-data/traffic-signs/v5/current-state",
        "timeout_s": 300,
        "max_retries": 3,
        # The register is served per municipality and rebuilt monthly, so one
        # download serves every area in it for a month.
        "cache_days": 30,
        # CBS codes ("GM0344") to read instead of asking PDOK which
        # municipalities the area touches.
        "municipalities": [],
        # Records this close together are one pole.
        "pole_merge_m": 0.5,
        # How far to look for a road to turn a sign with no road section to.
        "road_search_m": 25.0,
        # The regulation's sizes: a round sign's diameter (a triangle is half
        # as wide again), the clear height under the lowest plate, and the
        # space between plates.
        "size_m": 0.6,
        "clearance_m": 2.2,
        "gap_m": 0.05,
        "pole_diameter_m": 0.06,
        # Signs hung over the road, from a span wire or a gantry the register
        # does not describe. A height limit hangs just above its own number.
        "overhead_clearance_m": 4.6,
        # Draw the signs NDW could not read the code of, as a blank plate.
        "unknown": True,
        # The RVV artwork from Wikimedia Commons, one request a second. Off,
        # or offline, every face is drawn here instead.
        "commons": True,
        "commons_pause_s": 1.0,
    },
    "traffic": {
        # What the road tells a driver besides its signs (those are the signs
        # stage's, `signs`). Each is its own source and checkbox; see
        # src/traffic.py.
        #
        # Signal poles from the BGT, and from OpenStreetMap where a
        # municipality did not survey them.
        "signals": True,
        # Lane lines, zebras and humps from OpenStreetMap, give-way teeth and
        # stop lines under the signs that require them.
        "markings": True,
        # Manhole lids and gully grates from the BGT.
        "covers": True,
        "page_limit": 1000,
        "timeout_s": 180,
        "max_retries": 4,
        "max_pages": 200,
        # How far paint lies above the road it is on. Enough to stay clear of
        # the surface in a depth buffer, too little to cast a shadow.
        "marking_lift_m": 0.03,
        "cover_lift_m": 0.015,
    },
    "barriers": {
        # Walls, fences, hedges and the small structures bolted onto buildings.
        # The largest thing the BGT publishes that the model used to ignore:
        # over one square kilometre of Utrecht centre, 1563 separations drawn
        # as lines and 1450 more drawn as polygons.
        "enabled": True,
        "page_limit": 1000,
        "timeout_s": 180,
        "max_retries": 4,
        "max_pages": 200,
        # How finely a swept line is cut before the height profile is thinned.
        "step_m": 1.0,
        # How far a barrier may stray from the ground between vertices. Cutting
        # at a fixed step instead more than doubled the geometry to hold
        # straight lines straight.
        "drape_tolerance_m": 0.05,
        # The BGT surveys where a wall is, never how tall. These are the
        # assumption, in one place, for someone to argue with. Keys are the
        # names in barriers.LINE_STYLES and AREA_STYLES, and "parapet" and
        # "railing": a wall and a fence up on a bridge deck.
        "heights": {},
        # How long one tile of the fence texture is. The uprights keep this
        # spacing however long the run, which is the point of tiling it.
        "fence_tile_m": 2.5,
        # The thinnest a physics proxy may be, which is not the thinnest a
        # fence may look. Only used when export.collision is on; see
        # barriers.DEFAULT_COLLISION_THICKNESS_M for why 30 cm.
        "collision_thickness_m": 0.30,
    },
    "vehicles": {
        # Nobody publishes where cars are parked or boats are moored, but the
        # BGT publishes the parking bays and the mooring posts, which is the
        # same information one step back.
        "cars": True,
        "boats": True,
        # Not every bay holds a car and not every pair of posts holds a boat.
        "car_occupancy": 0.72,
        "boat_occupancy": 0.8,
        "car_height_m": 1.5,
        "seed": 1807,
        "page_limit": 1000,
        "timeout_s": 180,
        "max_retries": 4,
        "max_pages": 200,
    },
    "structures": {
        # Bridges and tunnels: the parts of the ground that are not the ground.
        "bridges": True,
        "tunnels": True,
        # A railing along every side of a deck that is over water and not
        # already walled by a BGT parapet or fence.
        "railings": True,
        # A bridge over water as a body: its deck meeting the streets at their
        # height, brick sides, an arch over the water, abutments into the
        # ground and the wharves' passages under it. False keeps the flat
        # deck sheet (src/structures.py, bridge_body).
        "bridge_bodies": True,
        # A deck floats this far over its measured height, so it does not fight
        # the road riding on it for the same depth.
        "deck_lift_m": 0.05,
        # From a deck's top to its underside, edge beam included: what shows
        # from the water, the quay and the road under a viaduct. The surface
        # model sees only the top, so this is chosen; 0 is the old flat sheet.
        "deck_thickness_m": 0.8,
        # The water boards' register of bridges, locks and weirs: a bridge's
        # clearance over the water, and the locks' gates and weirs' crests.
        "water_boards": True,
        # The solar panels OpenStreetMap maps: rows in the parks as tables on
        # posts, parks with only a fence filled with rows, and the arrays on
        # the roofs (src/solar.py).
        "solar_panels": True,
        # Used only when the surface model has no reading over a deck, which is
        # rare. A Dutch road bridge clears what it crosses by about this much.
        "fallback_clearance_m": 5.0,
        # A deck over land -- a viaduct, a raised square, a footbridge over a
        # road -- built a plane for each road, path and square the BGT draws
        # on it, its flights of steps cut into treads (src/raised.py). False
        # builds it whole, one level, as a deck over water is.
        "deck_planes": True,
        # The ground under a deck over land at the height of the road or path
        # that runs under it, read beside the deck: the survey sees none there,
        # or reads the deck as ground (structures.fill_under_decks).
        "ground_under_decks": True,
        # A tunnel's mouths are measured: the AHN sees the cutting in front of
        # each down to the tunnel's edge. Between them the floor is drawn, a
        # roof and a clearance under what is over the tunnel. Under water that
        # is the bed, which nothing here measures: it deepens from the bank to
        # at most this. The Maas at the Maastunnel is dredged to about 12 m.
        "tunnel_water_depth_m": 12.0,
        # The tube: walls and a ceiling looking inward, and at each mouth a
        # headwall, a cap and wing walls over where the ground is opened.
        # False leaves the floor alone, for a road to drive on.
        "tunnel_walls": True,
        # A road the BGT lays below ground with no tunnel part over it is the
        # way down into a car park: where the survey shows its mouth, it gets
        # one too, a headwall, a cap and a short tube, as a tunnel does.
        "car_park_ramps": True,
        "page_limit": 1000,
        "timeout_s": 180,
        "max_retries": 4,
        "max_pages": 200,
    },
    "rails": {
        # BGT spoor: one centreline per running track, with the function that
        # says whether it is heavy rail, a street tram or light rail.
        "enabled": True,
        # How far apart points along a track may get before the ground under
        # it stops being followed.
        "step_m": 4.0,
        # Station platforms (BGT kunstwerkdeel perron) beside train track, as
        # bodies standing this high over the top of the rail: 0.76 m is the
        # Dutch standard. See src/platforms.py.
        "platforms": True,
        "platform_above_rail_m": 0.76,
        # Platform numbers (railway=platform ref) and where trains stop
        # (railway=stop) from OpenStreetMap, written with the track through
        # each stop to output/<name>/station.json.
        "osm": True,
        "page_limit": 1000,
        "timeout_s": 180,
        "max_retries": 4,
        "max_pages": 200,
    },
    "usage": {
        # BAG building function, joined to 3DBAG on the building id.
        "enabled": True,
        # And the addresses of the units in each building (src/addresses.py),
        # shown when a building is clicked: one record per unit, about three
        # times the records of the function alone.
        "addresses": True,
        "page_limit": 1000,
        "timeout_s": 180,
        "max_retries": 4,
        "max_pages": 60,
    },
    "photos": {
        # Street-level photos, used to read the facades the open data does
        # not describe. Mapillary needs an access token in the
        # MAPILLARY_TOKEN environment variable or in mapillary_token.txt next
        # to pipeline.py; it is never read from this file's output.
        "mapillary": False,
        "mapillary_url": "https://graph.mapillary.com",
        # A folder of your own photos, absolute or relative to the pipeline
        # folder. Empty for none. See src/own_photos.py for what each one
        # needs.
        "folder": "",
        # Mapillary images older than this year are left out: a facade from
        # 2014 can have been painted, re-glazed or replaced since.
        "min_year": 2016,
        # A dashcam takes a frame every metre or two. One per this many metres
        # of each sequence is plenty, and costs a fraction of the work.
        "spacing_m": 4.0,
        # Photos are this high above the measured ground. Mapillary is mostly
        # car roofs and bicycle helmets; your own are held at eye height
        # unless a sidecar says otherwise.
        "mapillary_camera_height_m": 2.0,
        "own_camera_height_m": 1.6,
        # A wall further than this from a camera is not worth reading.
        "max_distance_m": 40.0,
        "max_incidence_deg": 75.0,
        # Image widths fetched from Mapillary: 256, 1024, 2048, or 0 for the
        # original. A 360 photo spreads its pixels over every direction, so
        # a 2048 px one has a quarter of the detail of a 2048 px phone photo;
        # it is fetched at full size.
        "image_size": 2048,
        "pano_image_size": 0,
        # What a view has to manage before a wall counts as covered: this
        # share of the wall in the picture and unobstructed, and this many
        # pixels per metre of wall to measure it, or to wear it as a texture.
        "min_visible": 0.6,
        "measure_px_per_m": 12.0,
        "texture_px_per_m": 40.0,
        "texture_max_incidence_deg": 55.0,
        # Check the photos that are the best views of some wall against the
        # model, and move each until the model's edges sit on the picture's.
        # A photo that will not line up is not trusted to texture or measure.
        "refine": True,
        # The most photos checked in one run, best views first. Each costs a
        # download and about a third of a second.
        "refine_max": 250,
        # Width photos are checked at. 360 photos are fetched at this size
        # for the check too; the full size is only fetched to paint with.
        "refine_image_size": 2048,
        # Read the facades the checked photos see well -- wall colour, window
        # columns, storeys -- and draw those buildings from what was read
        # rather than from their era's average.
        "read_facades": True,
        # Read each read wall's layout too -- its window rows and columns,
        # storeys, door and shop front -- for the drawn walls.
        "read_layouts": True,
        "read_max_walls": 400,
        "read_m_per_px": 0.05,
        # Bring every photo to the aerial's brightness, measured on the
        # ground around the camera, so a wall photographed on a dull day
        # does not come out darker than the roofs beside it.
        "colour_from_aerial": True,
        # How much of that lift is applied, in stops: 1 takes the walls to
        # the aerial's sunlit brightness, 0 leaves the photos as they are.
        "brightness_strength": 0.7,
        # The most textures the measured facades may add. Buildings that
        # measured alike share one.
        "observed_styles_max": 24,
        # Whose photos may be pasted on walls as they are: "own" only yours,
        # "all" Mapillary's too, "off" none. Off by default: the walls are
        # drawn from what the photos measured (facade.drawn_walls), and a
        # photograph's detail next to the model's own reads as uncanny. A
        # texture made from a Mapillary photo is also CC BY-SA 4.0.
        "textures": "off",
        "textures_max_walls": 300,
        # Sharpest a photo texture is made, in pixels per metre of wall.
        "texture_max_px_per_m": 60.0,
        "texture_page_px": 4096,
        # How much of the light that changes over metres is evened out of a
        # photo texture: a building's shadow across half a facade. 0 keeps
        # the photo as it is.
        "texture_flatten_light": 0.5,
        "timeout_s": 60,
        "max_retries": 4,
    },
    "export": {
        "fbx_name": "model.fbx",
        # The same scene for editing: collections per layer, quads and
        # n-gons kept, the TerreinLab tools inside.
        "blend_name": "model.blend",
        "aerial_name": "aerial.png",
        "metadata_name": "metadata.json",
        # Collision_* objects alongside the visible ones, for a simulation
        # rather than a picture. Off by default because they cost FBX size and
        # most imports do not want them.
        "collision": False,
        # Whether a tree's collider includes its canopy. True encloses the
        # crown, which is what stops a drone flying through foliage; false
        # leaves the trunk alone at a quarter of the triangles, for a sim that
        # treats leaves as soft.
        "collision_tree_crowns": True,
        # The street furniture, cars and boats as physical materials --
        # steel, paint, wood, glass -- each with colour, normal and
        # metal/smoothness maps, instead of one flat colour per face. Written
        # for URP Lit; materials.json beside the FBX tells the Unity importer
        # what the FBX cannot (src/kit_materials.py).
        "pbr_materials": True,
        # Photographed sets from Poly Haven (CC0, cached once for every
        # area); false draws them, offline and identical every run.
        "pbr_photo_textures": True,
        "pbr_texture_px": 1024,
    },
}


# One choice in place of a page of sliders. Each level sets how sharp the
# aerial is (as ground resolution, so it means the same over any area), how
# closely spaced the terrain grid is, and how large the wall images are. A
# config file names one with a top-level "detail"; anything it also sets
# explicitly wins. The UI shows the same table (ui/index.html, DETAIL), and a
# test keeps the two equal.
#
# Roofs have a resolution of their own (roof_cm, 0 is the aerial) and a
# budget in megapixels for all roof pages together (roof_mpx). Draft keeps
# the roofs on the aerial, because Draft is about waiting less.
DETAIL_PRESETS: dict[str, dict] = {
    "draft": {"aerial_cm": 50, "grid_m": 4.0, "facade_px": 256,
              "buildings_per_look": 160, "normal_map": False,
              "roof_cm": 0, "roof_mpx": 16},
    "standard": {"aerial_cm": 25, "grid_m": 2.0, "facade_px": 512,
                 "buildings_per_look": 80, "normal_map": True,
                 "roof_cm": 10, "roof_mpx": 48},
    "high": {"aerial_cm": 12, "grid_m": 1.0, "facade_px": 1024,
             "buildings_per_look": 40, "normal_map": True,
             "roof_cm": 8, "roof_mpx": 128},
}


# What each style changes in the other sections, applied before the file's
# own settings so anything set explicitly still wins. The modellers' ground
# has no street-by-street road objects, and their file has no parked cars.
# Water is cut into the ground and covered by a flat object of its own; see
# `layered` and `harbour`.
STYLE_PRESETS: dict[str, dict] = {
    "layered": {
        "surfaces": {"road_geometry": False},
        "terrain": {"feature_edges": []},
        "vehicles": {"cars": False, "boats": False},
    },
    "survey": {},
}

# What a style cannot do at all, whatever the file says. The layered ground
# makes its own roads, so the survey style's would lie on top of them.
STYLE_LOCKED: dict[str, dict[tuple[str, str], object]] = {
    "layered": {("surfaces", "road_geometry"): False},
    "survey": {},
}


# Settings that no longer do anything, and what took their place. A config
# that still carries one loads, and says so, rather than failing or being
# silently ignored.
RETIRED: dict[str, str] = {
    "terrain.mesh_vertices_per_side": "the terrain is a regular grid; set terrain.grid_m",
    "terrain.simplify_tolerance_m": "the terrain is a regular grid; set terrain.grid_m",
    "terrain.breaklines": "the terrain is a regular grid with the roads laid on top",
    "terrain.breakline_simplify_m": "the terrain is a regular grid with the roads laid on top",
    "terrain.contour_interval_m": "the terrain is a regular grid with the roads laid on top",
    "terrain.min_feature_length_m": "the terrain is a regular grid with the roads laid on top",
    "terrain.max_face_m": "the terrain is a regular grid; set terrain.grid_m",
    "terrain.quads": "the terrain is quads already",
    "terrain.quad_max_fold_deg": "the terrain is quads already",
    "terrain.quad_min_angle_deg": "the terrain is quads already",
    "surfaces.road_drape_tolerance_m": "roads are cut across along their centrelines",
    "surfaces.road_simplify_m": "roads are cut across along their centrelines",
    "surfaces.road_max_edge_m": "roads are cut across along their centrelines",
    "surfaces.road_min_angle_deg": "roads are cut across along their centrelines",
    "surfaces.road_snap_m": "roads are cut across along their centrelines",
    "buildings.merge": "every building is its own object, under the Buildings parent",
    "layered.focus_m": (
        "the ground is one square size everywhere and one object per layer; "
        "divide it as the project needs"
    ),
    "layered.road_lift_m": (
        "the roads, walkways and grass are the ground itself, not lifted onto a terrain"
    ),
    "layered.grass_lift_m": (
        "the roads, walkways and grass are the ground itself, not lifted onto a terrain"
    ),
    "structures.tunnel_depth_m": (
        "a tunnel's mouths are read from the survey and its floor drawn under what is "
        "over it; set structures.tunnel_water_depth_m for the bed of the water it crosses"
    ),
    "structures.tunnel_ramp_m": (
        "a tunnel descends from each measured mouth at the grade a tunnel is built to"
    ),
}


def _retired_keys(raw: dict) -> list[str]:
    """Warnings for each retired setting a config file still sets."""
    out = []
    for path, instead in RETIRED.items():
        section, key = path.split(".", 1)
        if isinstance(raw.get(section), dict) and key in raw[section]:
            out.append(f"{path} no longer does anything: {instead}")
    return out


def detail_settings(detail: str, side_m: float) -> dict:
    """The config sections a detail level stands for, over an area this wide."""
    try:
        preset = DETAIL_PRESETS[str(detail).strip().lower()]
    except KeyError:
        raise ValueError(
            f"detail must be one of {', '.join(DETAIL_PRESETS)}, got {detail!r}"
        ) from None
    # A multiple of 4 px: the mosaic splits the photo into tiles and whole
    # numbers keep every tile boundary on an exact pixel.
    size_px = max(256, int(round(side_m / (preset["aerial_cm"] / 100.0) / 4.0)) * 4)
    return {
        "aerial": {"size_px": size_px},
        "terrain": {"grid_m": float(preset["grid_m"])},
        "facade": {
            "texture_px": int(preset["facade_px"]),
            "buildings_per_look": int(preset["buildings_per_look"]),
            "normal_map": bool(preset["normal_map"]),
            # Drawn walls as sharp as the era tiles: 12 px/m for a draft,
            # 25 standard, 40 high (more fills pages faster than it shows).
            "drawn_px_per_m": min(40.0, 25.0 * int(preset["facade_px"]) / 512.0),
        },
        "buildings": {
            "roof_cm": float(preset["roof_cm"]),
            "roof_max_mpx": float(preset["roof_mpx"]),
        },
    }


def default_prefix(name: str) -> str:
    """Object-name prefix from an area name: "hazeldonk_west" -> "Hazeldonk_West"."""
    import re
    import unicodedata

    # Accents dropped rather than the letters: "Café" -> "Cafe".
    plain = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    words = [w for w in re.split(r"[\s_\-]+", plain) if w]
    cleaned = "_".join(w[:1].upper() + w[1:] for w in words)
    # Blender and Unity both take anything, but a file system path does not.
    cleaned = re.sub(r"[^A-Za-z0-9_]", "", cleaned)
    return cleaned or "Area"


def _check_roof_settings(buildings: dict, aerial: dict, bbox: BBox) -> None:
    """Normalise the roof atlas settings in place, saying what was changed.

    `roof_cm` 0 (or false, or null) is the way back to the roofs on the
    aerial. Finer than the 8 cm ortho is clamped, because the extra pixels
    would be an upsampled JPEG spending the budget. No finer than the
    ground's own photo is the same as off, and is said so.
    """
    raw = buildings.get("roof_cm")
    cm = 0.0 if raw in (None, False) else float(raw)
    if cm < 0:
        raise ValueError(f"buildings.roof_cm must be 0 (off) or positive, got {cm}")
    source_cm = AERIAL_SOURCE_M_PER_PX * 100
    if 0 < cm < source_cm:
        LOG.warning(
            "buildings.roof_cm is %.1f, finer than the %.0f cm source; using %.0f",
            cm, source_cm, source_cm,
        )
        cm = source_cm
    ground_cm = 100.0 * bbox.width / max(int(aerial["size_px"]), 1)
    if cm > 0 and cm >= ground_cm:
        LOG.info(
            "buildings.roof_cm %.1f is no finer than the aerial's %.1f cm; the "
            "roofs stay on the aerial",
            cm, ground_cm,
        )
        cm = 0.0
    buildings["roof_cm"] = cm

    budget = float(buildings.get("roof_max_mpx", 48))
    if not budget > 0:
        raise ValueError(f"buildings.roof_max_mpx must be positive, got {budget}")
    buildings["roof_max_mpx"] = budget

    page = int(buildings.get("roof_atlas_px", 8192))
    if not 256 <= page <= 16384:
        raise ValueError(
            f"buildings.roof_atlas_px must be between 256 and 16384, got {page}"
        )
    if page > 8192:
        LOG.warning(
            "buildings.roof_atlas_px is %d: Unity imports that, but WebGL and "
            "many GPUs stop at 8192, so the browser's 3D view scales it down",
            page,
        )
    buildings["roof_atlas_px"] = page - page % 4

    padding = int(buildings.get("roof_padding_px", 4))
    if padding < 0:
        raise ValueError(f"buildings.roof_padding_px must not be negative, got {padding}")
    buildings["roof_padding_px"] = padding


def _deep_merge(base: dict, override: dict) -> dict:
    """Merge `override` into `base`, recursing into nested dicts."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


@dataclass
class PipelineConfig:
    """Fully resolved configuration plus the derived geo context."""

    name: str
    bbox: BBox
    geo: GeoContext
    style: str
    layered: dict[str, Any]
    aerial: dict[str, Any]
    terrain: dict[str, Any]
    buildings: dict[str, Any]
    facade: dict[str, Any]
    trees: dict[str, Any]
    surfaces: dict[str, Any]
    furniture: dict[str, Any]
    signs: dict[str, Any]
    traffic: dict[str, Any]
    barriers: dict[str, Any]
    vehicles: dict[str, Any]
    rails: dict[str, Any]
    structures: dict[str, Any]
    usage: dict[str, Any]
    export: dict[str, Any]
    photos: dict[str, Any] = field(default_factory=dict)
    source_path: Path | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def size_m(self) -> float:
        """Nominal square side of the area, for metadata."""
        return 0.5 * (self.bbox.width + self.bbox.height)

    def as_dict(self) -> dict[str, Any]:
        """The resolved settings as plain nested dicts.

        The source registry addresses config by key path, so it needs the
        sections back in the shape they had in the file.
        """
        return {
            "name": self.name,
            "style": self.style,
            "layered": self.layered,
            "aerial": self.aerial,
            "terrain": self.terrain,
            "buildings": self.buildings,
            "facade": self.facade,
            "trees": self.trees,
            "surfaces": self.surfaces,
            "furniture": self.furniture,
            "signs": self.signs,
            "traffic": self.traffic,
            "barriers": self.barriers,
            "vehicles": self.vehicles,
            "rails": self.rails,
            "structures": self.structures,
            "usage": self.usage,
            "photos": self.photos,
            "export": self.export,
        }

    def work_dir(self, root: Path) -> Path:
        return root / "work" / self.name

    def out_dir(self, root: Path) -> Path:
        return root / "output" / self.name


def load_config(path: str | Path) -> PipelineConfig:
    """Read a config file, apply defaults, and validate the bbox."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"config file not found: {path}")

    with path.open(encoding="utf-8") as fh:
        try:
            raw = json.load(fh)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path} is not valid JSON: {exc}") from exc

    if "bbox" not in raw:
        raise ValueError(f"{path} has no 'bbox' section")

    bbox = parse_bbox(raw["bbox"])
    retired = _retired_keys(raw)
    for warning in retired:
        LOG.warning("%s", warning)
    base = DEFAULTS
    if raw.get("detail") is not None:
        # The level first, then whatever the file sets explicitly on top.
        base = _deep_merge(
            DEFAULTS, detail_settings(raw["detail"], max(bbox.width, bbox.height))
        )
    style = str(raw.get("style", DEFAULTS["style"]) or "").strip().lower()
    if style not in STYLE_PRESETS:
        raise ValueError(
            f"style must be one of {', '.join(STYLE_PRESETS)}, got {raw.get('style')!r}"
        )
    base = _deep_merge(base, STYLE_PRESETS[style])
    merged = _deep_merge(base, {k: v for k, v in raw.items() if k != "detail"})
    merged["style"] = style
    for (section, key), value in STYLE_LOCKED[style].items():
        if merged.get(section, {}).get(key, value) != value:
            LOG.warning(
                "%s.%s cannot be %r in the %s style; using %r",
                section, key, merged[section][key], style, value,
            )
        merged.setdefault(section, {})[key] = value
    warnings = validate_bbox(bbox)
    for warning in warnings:
        LOG.warning("%s", warning)

    name = str(merged["name"]).strip()
    if not name:
        raise ValueError("config 'name' must not be empty")
    # The name is a folder in work/ and in output/: one folder, inside them.
    if set(name) <= {"."} or any(sep in name for sep in ("/", "\\")):
        raise ValueError(
            f"config 'name' {name!r} must be a plain folder name: no slashes, not only dots"
        )

    ahn_model = str(merged["terrain"]["ahn_model"]).strip().upper()
    if ahn_model not in ("DTM", "DSM"):
        raise ValueError(
            f"terrain.ahn_model must be DTM or DSM, got {ahn_model!r}"
        )
    if ahn_model == "DSM":
        LOG.warning(
            "terrain.ahn_model is DSM: the surface model still contains "
            "buildings and vegetation, so 3DBAG buildings will sit on top of "
            "their own roofs. DTM is what this pipeline expects."
        )
    merged["terrain"]["ahn_model"] = ahn_model

    lod = str(merged["buildings"]["lod"]).strip()
    if lod != "2.2":
        LOG.warning(
            "buildings.lod is %r; only 2.2 carries real roof shapes, lower "
            "LoDs are flat extrusions",
            lod,
        )
    merged["buildings"]["lod"] = lod

    grid_m = float(merged["terrain"].get("grid_m", 2.0))
    if not grid_m > 0:
        raise ValueError(f"terrain.grid_m must be positive, got {grid_m}")
    merged["terrain"]["grid_m"] = grid_m

    edges = merged["terrain"].get("feature_edges")
    if edges is None or edges is False:
        edges = []
    elif edges is True:
        edges = ["water", "roads", "buildings"]
    elif isinstance(edges, str):
        edges = [edges]
    known = ("water", "roads", "buildings")
    cleaned = []
    for source in edges:
        source = str(source).strip().lower()
        if source not in known:
            raise ValueError(
                f"terrain.feature_edges names {source!r}; it can follow "
                f"{', '.join(known)}"
            )
        if source not in cleaned:
            cleaned.append(source)
    merged["terrain"]["feature_edges"] = cleaned

    # Both dials have a ceiling set by the source data. Past it you are
    # interpolating, not resolving, so the run just costs more.
    if grid_m < float(merged["terrain"]["resolution_m"]):
        LOG.warning(
            "terrain.grid_m is %.2f m, finer than the %.2f m AHN source; the "
            "extra vertices are interpolated",
            grid_m,
            float(merged["terrain"]["resolution_m"]),
        )

    size_px = int(merged["aerial"]["size_px"])
    if size_px < 16:
        raise ValueError(f"aerial.size_px must be at least 16, got {size_px}")
    merged["aerial"]["size_px"] = size_px

    native_aerial = int(round(bbox.width / AERIAL_SOURCE_M_PER_PX))
    if size_px > native_aerial:
        LOG.warning(
            "aerial.size_px is %d, finer than the %.0f cm source supports over "
            "this bbox (native is about %d px); the image is upsampled",
            size_px,
            AERIAL_SOURCE_M_PER_PX * 100,
            native_aerial,
        )

    variants = int(merged["facade"]["variants"])
    if variants < 1:
        raise ValueError(f"facade.variants must be at least 1, got {variants}")
    merged["facade"]["variants"] = variants

    looks = int(merged["facade"]["looks_per_era"])
    if looks < 1:
        raise ValueError(
            f"facade.looks_per_era must be at least 1, got {looks}"
        )
    if looks > MAX_LOOKS_PER_ERA:
        # Clamped rather than refused: the extra textures would be duplicates
        # of earlier ones, so the only cost of asking for them is memory.
        LOG.warning(
            "facade.looks_per_era %d is above the %d the palettes can fill; "
            "using %d",
            looks,
            MAX_LOOKS_PER_ERA,
            MAX_LOOKS_PER_ERA,
        )
        looks = MAX_LOOKS_PER_ERA
    merged["facade"]["looks_per_era"] = looks

    clip_mode = str(merged["buildings"]["clip_mode"]).strip().lower()
    if clip_mode not in ("centroid", "intersect"):
        raise ValueError(
            f"buildings.clip_mode must be 'centroid' or 'intersect', got {clip_mode!r}"
        )
    merged["buildings"]["clip_mode"] = clip_mode
    _check_roof_settings(merged["buildings"], merged["aerial"], bbox)

    layered = merged["layered"]
    for key in ("tolerance_m", "square_m"):
        value = float(layered[key])
        if not value > 0:
            raise ValueError(f"layered.{key} must be positive, got {value}")
        layered[key] = value
    mesher = str(layered.get("mesher", "quads")).strip().lower()
    if mesher not in ("quads", "ribcage", "triangles"):
        raise ValueError(
            f"layered.mesher must be 'quads', 'ribcage' or 'triangles', got {mesher!r}"
        )
    layered["mesher"] = mesher
    layered["water_surface"] = bool(layered.get("water_surface", True))
    layered["flush_walkways"] = bool(layered.get("flush_walkways", True))
    layered["paving"] = bool(layered.get("paving", True))
    layered["werven"] = bool(layered.get("werven", True))
    layered["harbour"] = bool(layered.get("harbour", True))
    for key in ("harbour_fittings", "harbour_cranes", "harbour_containers"):
        layered[key] = bool(layered.get(key, True))
    layered["guardrails"] = bool(layered.get("guardrails", True))
    layered["water_level_offset_m"] = float(layered.get("water_level_offset_m", 0.0))
    for key in ("outline_m", "ditch_depth_m"):
        value = float(layered[key])
        if value < 0:
            raise ValueError(f"layered.{key} must not be negative, got {value}")
        layered[key] = value
    prefix = str(layered.get("prefix") or "").strip()
    layered["prefix"] = prefix or default_prefix(name)
    curb = layered["curb"]
    if not 0 < float(curb["height_offset_curb_m"]) < float(curb["height_m"]):
        raise ValueError(
            "layered.curb.height_offset_curb_m must be between 0 and the kerb height"
        )

    photos = merged["photos"]
    for secret in ("mapillary_token", "token", "access_token"):
        if photos.pop(secret, None) is not None:
            LOG.warning(
                "photos.%s is ignored: a token in the config travels with every "
                "copy of it. Set the MAPILLARY_TOKEN environment variable, or put "
                "the token in mapillary_token.txt next to pipeline.py.",
                secret,
            )
    for key in ("max_distance_m", "spacing_m"):
        value = float(photos[key])
        if value < 0:
            raise ValueError(f"photos.{key} must not be negative, got {value}")
        photos[key] = value
    photos["mapillary"] = bool(photos.get("mapillary", False))
    furniture = merged["furniture"]
    for key in ("osm", "terraces", "mapillary_objects"):
        furniture[key] = bool(furniture.get(key, True))
    photos["folder"] = str(photos.get("folder") or "").strip()

    return PipelineConfig(
        name=name,
        bbox=bbox,
        geo=GeoContext.from_bbox(bbox),
        style=style,
        layered=layered,
        aerial=merged["aerial"],
        terrain=merged["terrain"],
        buildings=merged["buildings"],
        facade=merged["facade"],
        trees=merged["trees"],
        surfaces=merged["surfaces"],
        furniture=merged["furniture"],
        signs=merged["signs"],
        traffic=merged["traffic"],
        barriers=merged["barriers"],
        vehicles=merged["vehicles"],
        rails=merged["rails"],
        structures=merged["structures"],
        usage=merged["usage"],
        export=merged["export"],
        photos=merged["photos"],
        source_path=path,
        warnings=warnings + retired,
    )


__all__ = [
    "DEFAULTS",
    "DETAIL_PRESETS",
    "PipelineConfig",
    "RETIRED",
    "STYLE_LOCKED",
    "STYLE_PRESETS",
    "default_prefix",
    "detail_settings",
    "load_config",
]
