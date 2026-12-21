"""Build kit pieces by name and export them to assets/kit.

    from kit.build import build
    build()                                  # everything
    build(["bench", "terrace_chair"])        # a .glb each
    build(["crane_kit"])                     # every crane part, one .glb
    build(["bench"], export=False)           # into the open file only

Each call reloads the modules first, `lib` before the ones that import from
it, so an edit to a builder shows without restarting Blender.
"""
import importlib

from kit import crane, crane_demo, lib, statue, street, terrace

# lib first: the others hold its names (`from kit.lib import Kit`), and a
# reload only refreshes those for a module reloaded after it.
MODULES = (lib, street, terrace, statue, crane, crane_demo)
CRANE_KIT = "crane_kit"


def reload():
    for module in MODULES:
        importlib.reload(module)


def pieces():
    """Every piece that is a .glb of its own, by name."""
    return {**street.BUILDERS, **terrace.BUILDERS, **statue.BUILDERS}


def names():
    """Every name build() takes: the pieces, and the crane kit."""
    return [*pieces(), CRANE_KIT]


def build(which=None, out_dir=None, export=True, fresh=True):
    """Build the named pieces (all when None) into the kit scene and export
    each. Returns each piece's (or crane part's) triangles against its budget."""
    if fresh:
        reload()
    pieces_ = pieces()
    report = {}
    for name in which or names():
        if name == CRANE_KIT:
            for part, fn in crane.BUILDERS.items():
                report[part] = fn()
            if export:
                lib.export_collection(crane.COLL, CRANE_KIT, out_dir)
        elif name in pieces_:
            report[name] = pieces_[name]()
            if export:
                lib.export([name], out_dir)
        else:
            raise KeyError(f"no kit piece {name!r}; there are {names()}")
    return report


def over_budget(report):
    return {name: r for name, r in report.items() if not r["ok"]}
