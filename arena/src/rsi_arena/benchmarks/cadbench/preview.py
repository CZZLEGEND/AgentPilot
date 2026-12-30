"""Headless orthographic preview of the final FreeCAD solids, with visible B-rep edges."""

import sys
from pathlib import Path

import FreeCAD as App
import numpy as np
import Part
from PIL import Image, ImageDraw


def unit(vector):
    return vector / np.linalg.norm(vector)


def render(path, output):
    doc = App.openDocument(str(path))
    bodies = [
        o.Shape
        for o in doc.Objects
        if o.TypeId == "PartDesign::Body" and not o.Shape.isNull()
    ]
    if not bodies:
        raise ValueError("No final PartDesign body to preview")
    shape = Part.makeCompound(bodies)
    span = shape.BoundBox.DiagonalLength
    verts, indices = shape.tessellate(max(span / 1400, 0.001))
    if not indices:
        raise ValueError("Empty tessellation")
    front = unit(np.array([1.1, -1.55, 1.45]))
    right = unit(np.cross([0, 0, 1], front))
    up = np.cross(front, right)
    basis = np.stack((right, -up, front), axis=1)
    vertices = np.array([tuple(v) for v in verts]) @ basis
    width, height = 1500, 1200
    low, high = vertices[:, :2].min(axis=0), vertices[:, :2].max(axis=0)
    scale = 0.84 * min(np.array([width, height]) / np.maximum(high - low, 1e-9))
    center = (low + high) / 2

    def pixels(points):
        return (points[:, :2] - center) * scale + [width / 2, height / 2]

    xy = pixels(vertices)
    image = np.full((height, width, 3), [244, 247, 249], dtype=np.uint8)
    depth = np.full((height, width), -np.inf)
    light = unit(np.array([-0.45, -0.65, 1.0]))
    for triangle in indices:
        idx = list(triangle)
        a, b, c = xy[idx]
        x0, y0 = np.floor(np.minimum.reduce([a, b, c])).astype(int)
        x1, y1 = np.ceil(np.maximum.reduce([a, b, c])).astype(int)
        ab, ac = b - a, c - a
        det = ab[0] * ac[1] - ab[1] * ac[0]
        if abs(det) < 1e-7:
            continue
        y, x = np.ogrid[y0 : y1 + 1, x0 : x1 + 1]
        u = ((x - a[0]) * ac[1] - (y - a[1]) * ac[0]) / det
        v = (ab[0] * (y - a[1]) - ab[1] * (x - a[0])) / det
        z0, z1, z2 = vertices[idx, 2]
        z = z0 + u * (z1 - z0) + v * (z2 - z0)
        local = depth[y0 : y1 + 1, x0 : x1 + 1]
        visible = (u >= -1e-8) & (v >= -1e-8) & (u + v <= 1 + 1e-8) & (z > local)
        local[visible] = z[visible]
        normal = unit(
            np.cross(
                vertices[idx[1]] - vertices[idx[0]], vertices[idx[2]] - vertices[idx[0]]
            )
        )
        if normal[2] < 0:
            normal = -normal
        brightness = 0.55 + 0.45 * max(0, normal @ light)
        image[y0 : y1 + 1, x0 : x1 + 1][visible] = (
            np.array([147, 186, 202]) * brightness
        )
    # Sample analytic edges against the same depth buffer to suppress hidden edges.
    canvas = Image.fromarray(image)
    draw = ImageDraw.Draw(canvas)
    for edge in shape.Edges:
        pts = edge.discretize(
            Number=max(2, min(5000, int(edge.Length * scale * 1.4) + 2))
        )
        view = np.array([tuple(p) for p in pts]) @ basis
        coords = np.rint(pixels(view)).astype(int)
        valid = view[:, 2] >= depth[coords[:, 1], coords[:, 0]] - span * 0.002
        for a, b, show in zip(coords[:-1], coords[1:], valid[:-1] & valid[1:]):
            if show:
                draw.line([tuple(a), tuple(b)], fill=(50, 74, 86), width=2)
    canvas.resize((1000, 800), Image.Resampling.LANCZOS).save(output)
    App.closeDocument(doc.Name)


if __name__ == "__main__":
    render(Path(sys.argv[1]), Path(sys.argv[2]))
