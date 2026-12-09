"""The Blender stage. `main.py` is the script Blender runs; see its docstring.

Only what Blender bundles may be imported here: Blender's own Python has
none of the pipeline's dependencies. The one module of the pipeline it reads
is the material table, `src/materials.py`, which needs the standard library
alone. The modules import each other as `scene.<module>`, which main.py makes
importable, and the table as `src.materials`, which this file does.
"""

import sys
from pathlib import Path

_PIPELINE = str(Path(__file__).resolve().parents[2])
if _PIPELINE not in sys.path:
    sys.path.append(_PIPELINE)
