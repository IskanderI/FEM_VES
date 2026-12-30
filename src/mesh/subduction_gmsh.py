"""Gmsh quad mesh of the FEM body outside the JustRelax halo.

The halo itself is filled later as a Cartesian 1 km block. This script only
meshes the complement, with 1 km nodes on the halo boundary so the two pieces
conform. Coordinates are kilometres.
"""

from __future__ import annotations

import argparse
import math
import sys

try:
    import gmsh
except ImportError:
    sys.path.insert(0, "/opt/homebrew/lib")
    import gmsh


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--xmin", type=float, default=0.0)
    parser.add_argument("--xmax", type=float, default=1500.0)
    parser.add_argument("--ymin", type=float, default=-400.0)
    parser.add_argument("--ymax", type=float, default=0.0)
    parser.add_argument("--halo", type=float, nargs=4, default=(848.0, 1052.0, -202.0, 0.0))
    parser.add_argument("--h-fine", type=float, default=1.0)
    parser.add_argument("--h-lith", type=float, default=5.0)
    parser.add_argument("--h-asth", type=float, default=50.0)
    parser.add_argument("--lith-base", type=float, default=-100.0)
    return parser.parse_args()


def on_halo_curve(tag, halo, tol=1.0e-6):
    xmin, ymin, _, xmax, ymax, _ = gmsh.model.getBoundingBox(1, tag)
    x0, x1, y0, y1 = halo
    vertical = abs(xmax - xmin) <= tol
    horizontal = abs(ymax - ymin) <= tol
    if vertical and (abs(xmin - x0) <= tol or abs(xmin - x1) <= tol):
        return ymin >= y0 - tol and ymax <= y1 + tol
    if horizontal and abs(ymin - y0) <= tol:
        return xmin >= x0 - tol and xmax <= x1 + tol
    return False


def transfinite_nodes(length, h):
    cells = int(round(length / h))
    if cells < 1 or abs(cells * h - length) > 1.0e-6:
        raise RuntimeError(f"halo edge length {length} is not a multiple of {h}")
    return cells + 1


def split_surfaces(lith_base):
    upper = []
    lower = []
    for _, tag in gmsh.model.getEntities(2):
        ymin = gmsh.model.getBoundingBox(2, tag)[1]
        ymax = gmsh.model.getBoundingBox(2, tag)[4]
        if 0.5 * (ymin + ymax) >= lith_base:
            upper.append(tag)
        else:
            lower.append(tag)
    if not upper or not lower:
        raise RuntimeError("lithosphere/asthenosphere split did not produce both surfaces")
    return upper, lower


def add_size_field(h_fine, h_lith, h_asth, hole_curves, upper, lower):
    distance = gmsh.model.mesh.field.add("Distance")
    gmsh.model.mesh.field.setNumbers(distance, "CurvesList", hole_curves)
    gmsh.model.mesh.field.setNumber(distance, "Sampling", 400)

    lith = gmsh.model.mesh.field.add("Threshold")
    gmsh.model.mesh.field.setNumber(lith, "InField", distance)
    gmsh.model.mesh.field.setNumber(lith, "SizeMin", h_fine)
    gmsh.model.mesh.field.setNumber(lith, "SizeMax", h_lith)
    gmsh.model.mesh.field.setNumber(lith, "DistMin", 2.0 * h_fine)
    gmsh.model.mesh.field.setNumber(lith, "DistMax", 20.0)

    asth = gmsh.model.mesh.field.add("Threshold")
    gmsh.model.mesh.field.setNumber(asth, "InField", distance)
    gmsh.model.mesh.field.setNumber(asth, "SizeMin", h_fine)
    gmsh.model.mesh.field.setNumber(asth, "SizeMax", h_asth)
    gmsh.model.mesh.field.setNumber(asth, "DistMin", 2.0 * h_fine)
    gmsh.model.mesh.field.setNumber(asth, "DistMax", 120.0)

    lith_only = gmsh.model.mesh.field.add("Restrict")
    gmsh.model.mesh.field.setNumber(lith_only, "InField", lith)
    gmsh.model.mesh.field.setNumbers(lith_only, "SurfacesList", upper)

    asth_only = gmsh.model.mesh.field.add("Restrict")
    gmsh.model.mesh.field.setNumber(asth_only, "InField", asth)
    gmsh.model.mesh.field.setNumbers(asth_only, "SurfacesList", lower)

    combined = gmsh.model.mesh.field.add("Min")
    gmsh.model.mesh.field.setNumbers(combined, "FieldsList", [lith_only, asth_only])
    gmsh.model.mesh.field.setAsBackgroundMesh(combined)


def count_elements():
    element_types, element_tags, _ = gmsh.model.mesh.getElements(2)
    n_tri = sum(len(tags) for etype, tags in zip(element_types, element_tags) if int(etype) == 2)
    n_quad = sum(len(tags) for etype, tags in zip(element_types, element_tags) if int(etype) == 3)
    return n_quad, n_tri


def mesh_outer(args):
    halo = tuple(args.halo)
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 1)
    gmsh.option.setNumber("General.Verbosity", 2)
    gmsh.model.add("subduction_outer")
    occ = gmsh.model.occ
    body = occ.addRectangle(args.xmin, args.ymin, 0.0, args.xmax - args.xmin, args.ymax - args.ymin)
    hole = occ.addRectangle(halo[0], halo[2], 0.0, halo[1] - halo[0], halo[3] - halo[2])
    cut, _ = occ.cut([(2, body)], [(2, hole)])
    left = occ.addPoint(args.xmin, args.lith_base, 0.0)
    halo_left = occ.addPoint(halo[0], args.lith_base, 0.0)
    halo_right = occ.addPoint(halo[1], args.lith_base, 0.0)
    right = occ.addPoint(args.xmax, args.lith_base, 0.0)
    occ.fragment(
        cut,
        [
            (1, occ.addLine(left, halo_left)),
            (1, occ.addLine(halo_right, right)),
        ],
    )
    occ.synchronize()

    hole_curves = []
    for _, tag in gmsh.model.getEntities(1):
        if not on_halo_curve(tag, halo):
            continue
        xmin, ymin, _, xmax, ymax, _ = gmsh.model.getBoundingBox(1, tag)
        length = math.hypot(xmax - xmin, ymax - ymin)
        gmsh.model.mesh.setTransfiniteCurve(tag, transfinite_nodes(length, args.h_fine))
        hole_curves.append(tag)
    if len(hole_curves) < 3:
        raise RuntimeError(f"halo boundary curves not found: {hole_curves}")

    upper, lower = split_surfaces(args.lith_base)
    add_size_field(args.h_fine, args.h_lith, args.h_asth, hole_curves, upper, lower)

    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeMin", args.h_fine)
    gmsh.option.setNumber("Mesh.MeshSizeMax", args.h_asth)
    gmsh.option.setNumber("Mesh.Algorithm", 8)
    gmsh.option.setNumber("Mesh.RecombineAll", 1)
    gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 3)
    gmsh.option.setNumber("Mesh.RecombineOptimizeTopology", 5)
    gmsh.option.setNumber("Mesh.Smoothing", 20)
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
    gmsh.option.setNumber("Mesh.Binary", 0)

    gmsh.model.mesh.generate(2)
    gmsh.model.mesh.recombine()
    gmsh.model.mesh.optimize("Relocate2D")

    n_quad, n_tri = count_elements()
    print(f"gmsh outer cells: quads {n_quad}, triangles {n_tri}")
    if n_tri:
        raise RuntimeError("Gmsh could not produce an all-quad outer mesh")

    gmsh.write(args.out)
    gmsh.finalize()


if __name__ == "__main__":
    mesh_outer(parse_args())
