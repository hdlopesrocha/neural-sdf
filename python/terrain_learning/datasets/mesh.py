"""Triangle meshes (OBJ/PLY): loading, area-weighted surface sampling,
voxelisation by ray parity and approximate signed distance from occupancy.

Used for volumetric ground truth (caves/tunnels/closed shapes) and for
synthetic unit tests.  Meshes are assumed watertight and outward-oriented for
sign assignment; the voxeliser documents its ray direction and connectivity.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class TriangleMesh:
    vertices: np.ndarray  # (N, 3) float64
    faces: np.ndarray     # (M, 3) int32

    def __post_init__(self) -> None:
        self.vertices = np.asarray(self.vertices, dtype=np.float64).reshape(-1, 3)
        self.faces = np.asarray(self.faces, dtype=np.int32).reshape(-1, 3)

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.vertices.min(axis=0), self.vertices.max(axis=0)

    def surface_area(self) -> float:
        v0 = self.vertices[self.faces[:, 0]]
        v1 = self.vertices[self.faces[:, 1]]
        v2 = self.vertices[self.faces[:, 2]]
        return float(0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1).sum())

    def face_normals(self) -> np.ndarray:
        v0 = self.vertices[self.faces[:, 0]]
        v1 = self.vertices[self.faces[:, 1]]
        v2 = self.vertices[self.faces[:, 2]]
        n = np.cross(v1 - v0, v2 - v0)
        norm = np.linalg.norm(n, axis=1, keepdims=True)
        return n / np.maximum(norm, 1e-15)

    def transformed(self, offset=(0.0, 0.0, 0.0), scale=1.0) -> "TriangleMesh":
        return TriangleMesh(self.vertices * scale + np.asarray(offset, dtype=np.float64), self.faces.copy())


def load_obj(path: str | Path) -> TriangleMesh:
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    with Path(path).open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if parts[0] == "v" and len(parts) >= 4:
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif parts[0] == "f" and len(parts) >= 4:
                idx = []
                for token in parts[1:]:
                    idx.append(int(token.split("/")[0]) - 1)
                for k in range(1, len(idx) - 1):
                    faces.append([idx[0], idx[k], idx[k + 1]])
    return TriangleMesh(np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int32))


def save_obj(path: str | Path, mesh: TriangleMesh) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        f.write("# terrain-sdf-learning mesh export\n")
        for v in mesh.vertices:
            f.write(f"v {v[0]:.9g} {v[1]:.9g} {v[2]:.9g}\n")
        for t in mesh.faces:
            f.write(f"f {int(t[0]) + 1} {int(t[1]) + 1} {int(t[2]) + 1}\n")
    return p


_PLY_DTYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "<i2", "int16": "<i2", "ushort": "<u2", "uint16": "<u2",
    "int": "<i4", "int32": "<i4", "uint": "<u4", "uint32": "<u4",
    "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
}


def load_ply(path: str | Path) -> TriangleMesh:
    p = Path(path)
    with p.open("rb") as f:
        magic = f.readline().strip()
        if magic != b"ply":
            raise ValueError("not a PLY file")
        fmt = None
        elements: list[dict[str, Any]] = []
        current = None
        while True:
            line = f.readline().decode("ascii", errors="replace").strip()
            if not line or line.startswith("comment"):
                continue
            parts = line.split()
            if parts[0] == "format":
                fmt = parts[1]
            elif parts[0] == "element":
                current = {"name": parts[1], "count": int(parts[2]), "props": []}
                elements.append(current)
            elif parts[0] == "property":
                if parts[1] == "list":
                    current["props"].append(("list", parts[2], parts[3], parts[4]))
                else:
                    current["props"].append(("scalar", parts[1], parts[2]))
            elif parts[0] == "end_header":
                break
        data_start = f.tell()
        body = f.read()
    verts = []
    faces = []
    if fmt == "ascii":
        tokens = body.decode("ascii", errors="replace").split()
        pos = 0
        for elem in elements:
            n = elem["count"]
            if elem["name"] == "vertex":
                names = [pr[2] for pr in elem["props"]]
                idx = {nm: i for i, nm in enumerate(names)}
                for _ in range(n):
                    row = tokens[pos:pos + len(names)]
                    pos += len(names)
                    verts.append([float(row[idx["x"]]), float(row[idx["y"]]), float(row[idx["z"]])])
            elif elem["name"] == "face":
                for _ in range(n):
                    cnt = int(tokens[pos]); pos += 1
                    idx = [int(t) for t in tokens[pos:pos + cnt]]
                    pos += cnt
                    for k in range(1, len(idx) - 1):
                        faces.append([idx[0], idx[k], idx[k + 1]])
            else:
                for _ in range(n):
                    for pr in elem["props"]:
                        if pr[0] == "list":
                            cnt = int(tokens[pos]); pos += 1 + cnt
                        else:
                            pos += 1
    elif fmt in ("binary_little_endian", "binary_big_endian"):
        endian = "<" if fmt == "binary_little_endian" else ">"
        pos = 0
        for elem in elements:
            n = elem["count"]
            if elem["name"] == "vertex" and all(pr[0] == "scalar" for pr in elem["props"]):
                dt = np.dtype([(pr[2], endian + _PLY_DTYPES[pr[1]].lstrip("<")) for pr in elem["props"]])
                arr = np.frombuffer(body, dtype=dt, count=n, offset=pos)
                pos += n * dt.itemsize
                verts = np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float64).tolist()
            elif elem["name"] == "face":
                props = elem["props"]
                if len(props) == 1 and props[0][0] == "list":
                    count_dt = np.dtype(endian + _PLY_DTYPES[props[0][1]].lstrip("<"))
                    item_dt = np.dtype(endian + _PLY_DTYPES[props[0][2]].lstrip("<"))
                    for _ in range(n):
                        cnt = int(np.frombuffer(body, dtype=count_dt, count=1, offset=pos)[0])
                        pos += count_dt.itemsize
                        idx = np.frombuffer(body, dtype=item_dt, count=cnt, offset=pos).astype(np.int64)
                        pos += cnt * item_dt.itemsize
                        for k in range(1, len(idx) - 1):
                            faces.append([int(idx[0]), int(idx[k]), int(idx[k + 1])])
                else:
                    dt = np.dtype([(f"p{i}", endian + _PLY_DTYPES[pr[1]].lstrip("<")) for i, pr in enumerate(props)])
                    arr = np.frombuffer(body, dtype=dt, count=n, offset=pos)
                    pos += n * dt.itemsize
                    for row in arr:
                        idx = [int(row[f"p{i}"]) for i in range(len(props))]
                        for k in range(1, len(idx) - 1):
                            faces.append([idx[0], idx[k], idx[k + 1]])
            else:
                for _ in range(n):
                    for pr in elem["props"]:
                        if pr[0] == "list":
                            count_dt = np.dtype(endian + _PLY_DTYPES[pr[1]].lstrip("<"))
                            item_dt = np.dtype(endian + _PLY_DTYPES[pr[2]].lstrip("<"))
                            cnt = int(np.frombuffer(body, dtype=count_dt, count=1, offset=pos)[0])
                            pos += count_dt.itemsize + cnt * item_dt.itemsize
                        else:
                            pos += np.dtype(endian + _PLY_DTYPES[pr[1]].lstrip("<")).itemsize
    else:
        raise ValueError(f"unsupported PLY format: {fmt}")
    return TriangleMesh(np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int32))


def save_ply(path: str | Path, mesh: TriangleMesh) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("wb") as f:
        f.write(b"ply\nformat binary_little_endian 1.0\n")
        f.write(f"element vertex {len(mesh.vertices)}\n".encode())
        for c in "xyz":
            f.write(f"property float {c}\n".encode())
        f.write(f"element face {len(mesh.faces)}\n".encode())
        f.write(b"property list uchar int vertex_indices\nend_header\n")
        f.write(np.asarray(mesh.vertices, dtype="<f4").tobytes())
        for tri in mesh.faces:
            f.write(struct.pack("<B3i", 3, int(tri[0]), int(tri[1]), int(tri[2])))
    return p


def load_mesh(path: str | Path) -> TriangleMesh:
    suffix = Path(path).suffix.lower()
    if suffix == ".obj":
        return load_obj(path)
    if suffix == ".ply":
        return load_ply(path)
    raise ValueError(f"unsupported mesh format: {suffix}")


def sample_surface(mesh: TriangleMesh, n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Area-weighted uniform surface samples with face normals."""
    rng = np.random.default_rng(seed)
    v0 = mesh.vertices[mesh.faces[:, 0]]
    v1 = mesh.vertices[mesh.faces[:, 1]]
    v2 = mesh.vertices[mesh.faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    total = areas.sum()
    if total <= 0:
        raise ValueError("mesh has zero surface area")
    probs = areas / total
    face_idx = rng.choice(len(mesh.faces), size=n, p=probs)
    r1 = np.sqrt(rng.random(n))
    r2 = rng.random(n)
    a = (1 - r1)[:, None]
    b = (r1 * (1 - r2))[:, None]
    c = (r1 * r2)[:, None]
    pts = a * v0[face_idx] + b * v1[face_idx] + c * v2[face_idx]
    normals = mesh.face_normals()[face_idx]
    return pts, normals


def voxelize_mesh(mesh: TriangleMesh, origin: Sequence[float] | np.ndarray,
                  voxel_size: float, dims: tuple[int, int, int]) -> np.ndarray:
    """Occupancy grid by ray parity along +x.  Returns array shape (nx, ny, nz)
    where index i runs along x, j along y (up), k along z.  Voxel (i,j,k) centre
    is origin + (i+0.5, j+0.5, k+0.5) * voxel_size."""
    h = float(voxel_size)
    nx, ny, nz = (int(d) for d in dims)
    o = np.asarray(origin, dtype=np.float64)
    xs = o[0] + (np.arange(nx) + 0.5) * h
    ys = o[1] + (np.arange(ny) + 0.5) * h
    zs = o[2] + (np.arange(nz) + 0.5) * h
    cross = np.zeros((nx, ny, nz), dtype=bool)
    V = mesh.vertices
    for tri in mesh.faces:
        v0, v1, v2 = V[tri[0]], V[tri[1]], V[tri[2]]
        # projection onto (z, y) plane; rays travel along +x
        p0, p1, p2 = v0[2], v1[2], v2[2]
        q0, q1, q2 = v0[1], v1[1], v2[1]
        area = (p1 - p0) * (q2 - q0) - (p2 - p0) * (q1 - q0)
        if abs(area) < 1e-14:
            continue
        kk = np.where((zs >= min(p0, p1, p2)) & (zs <= max(p0, p1, p2)))[0]
        jj = np.where((ys >= min(q0, q1, q2)) & (ys <= max(q0, q1, q2)))[0]
        if kk.size == 0 or jj.size == 0:
            continue
        # tiny deterministic jitter breaks ray/edge and ray/vertex degeneracies
        jz = (1e-4 * h) * (((np.arange(nz) * 7 + 3) % 11) - 5) / 5.0
        jy = (1e-4 * h) * (((np.arange(ny) * 5 + 1) % 13) - 6) / 6.0
        P = (zs[kk] + jz[kk])[:, None]
        Q = (ys[jj] + jy[jj])[None, :]
        w0 = ((p1 - P) * (q2 - Q) - (p2 - P) * (q1 - Q)) / area
        w1 = ((p2 - P) * (q0 - Q) - (p0 - P) * (q2 - Q)) / area
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
        if not inside.any():
            continue
        xint = w0 * v0[0] + w1 * v1[0] + w2 * v2[0]  # (Kz, Ky)
        k0, k1 = int(kk[0]), int(kk[-1])
        j0, j1 = int(jj[0]), int(jj[-1])
        toggle = inside[:, :, None] & (xs[None, None, :] < xint[:, :, None])  # (Kz, Ky, nx)
        cross[k0:k1 + 1, j0:j1 + 1, :] ^= toggle
    return cross


def signed_distance_from_occupancy(occ: np.ndarray, voxel_size: float,
                                   max_distance_cells: float = 6.0,
                                   chunk: int = 2048) -> np.ndarray:
    """Approximate signed distance to the occupancy boundary (negative inside)
    measured to boundary voxel centres, clamped to max_distance_cells*voxel."""
    occ = np.asarray(occ, dtype=bool)
    nx, ny, nz = occ.shape
    # boundary voxels: occupied with at least one empty 6-neighbour (inside layer)
    pad = np.pad(occ, 1, constant_values=False)
    interior = occ & pad[1:-1, 1:-1, 1:-1] & pad[:-2, 1:-1, 1:-1] & pad[2:, 1:-1, 1:-1] \
        & pad[1:-1, :-2, 1:-1] & pad[1:-1, 2:, 1:-1] & pad[1:-1, 1:-1, :-2] & pad[1:-1, 1:-1, 2:]
    boundary_in = occ & ~interior
    empty_out = ~occ
    pad_e = np.pad(empty_out, 1, constant_values=True)
    interior_e = empty_out & pad_e[:-2, 1:-1, 1:-1] & pad_e[2:, 1:-1, 1:-1] \
        & pad_e[1:-1, :-2, 1:-1] & pad_e[1:-1, 2:, 1:-1] & pad_e[1:-1, 1:-1, :-2] & pad_e[1:-1, 1:-1, 2:]
    boundary_out = empty_out & ~interior_e
    boundary_pts = np.argwhere(boundary_in | boundary_out).astype(np.float64)
    if boundary_pts.size == 0:
        return np.where(occ, -max_distance_cells * voxel_size, max_distance_cells * voxel_size).astype(np.float32)
    coords = np.argwhere(np.ones_like(occ, dtype=bool)).astype(np.float64)
    sdf = np.empty(coords.shape[0], dtype=np.float64)
    max_d = max_distance_cells * voxel_size
    for start in range(0, coords.shape[0], chunk):
        c = coords[start:start + chunk]
        # squared distances chunk x boundary
        d2 = ((c[:, None, :] - boundary_pts[None, :, :]) ** 2).sum(axis=2)
        dmin = np.sqrt(d2.min(axis=1)) * voxel_size
        sdf[start:start + chunk] = dmin
    sdf = np.minimum(sdf, max_d).reshape(occ.shape)
    sdf[occ] = -sdf[occ]
    return sdf.astype(np.float32)
