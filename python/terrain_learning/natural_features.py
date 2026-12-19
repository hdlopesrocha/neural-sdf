"""Natural Feature Discovery Engine.

Self-supervised terrain-patch representation and prototype discovery:

* multi-scale geomorphometric + spectral/anisotropy + hydrological patch
  descriptors;
* optional InfoNCE contrastive projection trained on rotation/flip
  augmentations (self-supervised; no labels);
* deterministic k-means clustering into prototypes labelled only
  ``cluster_NN`` (never authoritative geological names);
* similarity search, provenance links back to source samples, exportable
  conditioning tokens and prototype visualization helpers.

Clusters are hypotheses/discovered motifs, not validated geological classes.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .autodiff import tensor as T
from .autodiff.nn import Adam
from .datasets.raster import Heightfield
from .spectral import directional_power_spectrum, radial_power_spectrum, wavelet_energies


def extract_heightfield_patches(hf: Heightfield, patch_size: int = 16, stride: int | None = None,
                                *, provenance: str | None = None, region: str | None = None) -> list[dict[str, Any]]:
    """Extract patches with provenance links to the source heightfield."""
    n = int(patch_size)
    if n < 4 or n > min(hf.height, hf.width):
        raise ValueError("invalid patch_size for heightfield")
    stride = int(stride or max(1, n // 2))
    if provenance is not None:
        src_prov = str(provenance)
    elif hf.metadata.get("synthetic") is True or str(hf.metadata.get("provenance", "")).lower() in ("synthetic", "simulated"):
        src_prov = str(hf.metadata.get("provenance", "synthetic")) or "synthetic"
    elif hf.metadata.get("data_type") or hf.metadata.get("source_id"):
        src_prov = "measured" if str(hf.metadata.get("data_type", "")).lower() in ("dtm", "dem", "dsm", "lidar") else str(hf.metadata.get("provenance", "derived"))
    else:
        src_prov = "unspecified"
    out = []
    for j in range(0, hf.height - n + 1, stride):
        for i in range(0, hf.width - n + 1, stride):
            patch = np.asarray(hf.data[j:j + n, i:i + n], dtype=np.float64)
            if not np.isfinite(patch).all():
                continue
            out.append({"patch": patch, "row": int(j), "col": int(i),
                        "provenance": src_prov, "region": region or hf.metadata.get("region_id", "unknown"),
                        "source_id": hf.metadata.get("source_id", "local_heightfield"),
                        "vertical_reference": hf.metadata.get("vertical_reference", "unknown")})
    return out


def _safe(v: float, default: float = 0.0) -> float:
    return float(v) if np.isfinite(v) else default


def patch_descriptor(patch: np.ndarray, pixel_size_m: float) -> np.ndarray:
    """Interpretable self-supervised patch descriptor (fixed-length vector)."""
    p = np.asarray(patch, dtype=np.float64)
    if p.ndim != 2 or min(p.shape) < 4:
        raise ValueError("patch must be 2D and at least 4x4")
    if not np.isfinite(p).all():
        raise ValueError("patch contains non-finite values")
    from .datasets.geomorphology import extract_hydrology
    H, W = p.shape
    hf = Heightfield(W, H, 0.0, H * float(pixel_size_m), float(pixel_size_m), 0, p.astype(np.float32), {})
    gz, gx = np.gradient(p, float(pixel_size_m))
    slope = np.degrees(np.arctan(np.hypot(gx, gz)))
    lap = np.gradient(gx, float(pixel_size_m), axis=1) + np.gradient(gz, float(pixel_size_m), axis=0)
    # multi-scale roughness via downsampled std
    feats: list[float] = []
    feats += [_safe(np.mean(p)), _safe(np.std(p)), _safe(np.percentile(p, 90) - np.percentile(p, 10)),
              _safe(np.mean(slope)), _safe(np.std(slope)), _safe(np.percentile(slope, 95)),
              _safe(np.mean(np.abs(lap))), _safe(np.std(lap))]
    for factor in (1, 2, 4):
        if factor == 1:
            sub = p
        elif factor < min(H, W) // 2:
            sub = p[:H // factor * factor, :W // factor * factor].reshape(H // factor, factor, W // factor, factor).mean(axis=(1, 3))
        else:
            continue
        dz, dx = np.gradient(sub, float(pixel_size_m) * factor)
        feats += [_safe(np.std(sub)), _safe(np.mean(np.hypot(dx, dz))), _safe(np.mean(np.abs(np.gradient(dx, float(pixel_size_m) * factor, axis=1) + np.gradient(dz, float(pixel_size_m) * factor, axis=0))))]
    # spectral radial slope + directional anisotropy (resolved only)
    rs = radial_power_spectrum(p, float(pixel_size_m), bins=8)
    f = np.asarray(rs["frequencies_cycles_per_m"]); pw = np.asarray(rs["power"])
    m = np.asarray(rs["resolved_mask"]) & (f > 0) & np.isfinite(pw) & (pw > 0)
    beta = float(-np.polyfit(np.log(f[m]), np.log(pw[m]), 1)[0]) if m.sum() >= 3 else 0.0
    dirs = directional_power_spectrum(p, float(pixel_size_m), n_directions=6)
    feats += [_safe(beta), _safe(dirs["anisotropy"]), _safe(dirs["dominant_direction_rad"] / math.pi)]
    # rotation-invariant directional energy histogram (sorted energies)
    en = np.sort(np.asarray(dirs["energy"], dtype=np.float64))
    en = en / max(float(en.sum()), 1e-30)
    feats += [float(x) for x in en]
    # wavelet energies (three levels, log1p)
    wv = wavelet_energies(p, levels=3)
    for lv in range(3):
        if lv < len(wv["levels"]):
            l = wv["levels"][lv]
            feats += [math.log1p(_safe(l["detail_energy"])), math.log1p(_safe(l["lh_energy"])),
                      math.log1p(_safe(l["hl_energy"])), math.log1p(_safe(l["hh_energy"]))]
        else:
            feats += [0.0, 0.0, 0.0, 0.0]
    # hydrological structure: channel/lake fractions and log accumulation distribution
    hyd = extract_hydrology(hf, channel_threshold_cells=max(4.0, 0.08 * H * W))
    acc = np.log1p(np.asarray(hyd["accumulation_cells"], dtype=np.float64))
    feats += [_safe(np.mean(hyd["channel_mask"])), _safe(np.mean(hyd["lake_candidate_mask"])),
              _safe(np.mean(acc)), _safe(np.std(acc)), _safe(np.max(acc))]
    # local extrema / curvature sign fractions
    feats += [_safe(np.mean(lap > 1e-9)), _safe(np.mean(lap < -1e-9)),
              _safe(np.mean(p == p.max())), _safe(np.mean(p == p.min()))]
    return np.asarray(feats, dtype=np.float64)


def augment_patch(patch: np.ndarray, kind: int) -> np.ndarray:
    """Deterministic dihedral/transpose augmentation."""
    k = int(kind) % 8
    p = np.asarray(patch, dtype=np.float64)
    if k >= 4:
        p = p.T
    rot = k % 4
    return np.rot90(p, rot).copy()


def build_embedding_matrix(patches: Sequence[np.ndarray] | np.ndarray, pixel_size_m: float) -> np.ndarray:
    descs = [patch_descriptor(np.asarray(p, dtype=np.float64), pixel_size_m) for p in patches]
    return np.stack(descs, axis=0) if descs else np.zeros((0, 0))


def _standardize_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = X.mean(axis=0) if X.shape[0] else np.zeros(X.shape[1])
    std = X.std(axis=0) if X.shape[0] else np.ones(X.shape[1])
    std = np.where(std < 1e-9, 1.0, std)
    return mean, std


def _standardize_apply(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (X - mean) / std


class ContrastiveProjection:
    """Small MLP projection trained with InfoNCE on augmented views."""

    def __init__(self, input_dim: int, embed_dim: int = 16, hidden_dim: int = 32, seed: int = 0):
        gen = np.random.default_rng(int(seed) + 43)
        self.config = {"input_dim": int(input_dim), "embed_dim": int(embed_dim), "hidden_dim": int(hidden_dim), "seed": int(seed)}
        self.W1 = T.tensor(gen.standard_normal((input_dim, hidden_dim)) * math.sqrt(2.0 / (input_dim + hidden_dim)), requires_grad=True)
        self.b1 = T.tensor(np.zeros(hidden_dim), requires_grad=True)
        self.W2 = T.tensor(gen.standard_normal((hidden_dim, embed_dim)) * math.sqrt(2.0 / (hidden_dim + embed_dim)), requires_grad=True)
        self.b2 = T.tensor(np.zeros(embed_dim), requires_grad=True)

    def parameters(self):
        return [self.W1, self.b1, self.W2, self.b2]

    def forward(self, x: np.ndarray) -> T.Tensor:
        h = T.tanh(T.tensor(x, requires_grad=False) @ self.W1 + self.b1)
        return T.tanh(h @ self.W2 + self.b2)

    def forward_numpy(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        h = np.tanh(x @ self.W1.data + self.b1.data)
        return np.tanh(h @ self.W2.data + self.b2.data)

    def param_state(self) -> dict[str, np.ndarray]:
        return {"W1": self.W1.data.copy(), "b1": self.b1.data.copy(),
                "W2": self.W2.data.copy(), "b2": self.b2.data.copy()}

    def load_param_state(self, state: dict[str, Any]) -> None:
        for k, v in state.items():
            if k in ("W1", "b1", "W2", "b2"):
                getattr(self, k).data = np.asarray(v, dtype=np.float64).copy()


def info_nce_loss(z1: T.Tensor, z2: T.Tensor, temperature: float = 0.1) -> T.Tensor:
    """Symmetric InfoNCE on L2-normalised embeddings z1,z2 (N, D)."""
    tau = float(temperature)
    n1 = T.sqrt((z1 * z1).sum(axis=1, keepdims=True) + 1e-12)
    n2 = T.sqrt((z2 * z2).sum(axis=1, keepdims=True) + 1e-12)
    a = z1 / n1; b = z2 / n2
    logits = (a @ T.transpose(b, 1, 0)) / tau            # (N, N)
    mx = T.tensor(np.max(logits.data, axis=1, keepdims=True), requires_grad=False)
    lse = mx + T.log(T.exp(logits - mx).sum(axis=1, keepdims=True))
    diag = (logits * T.tensor(np.eye(logits.data.shape[0]), requires_grad=False)).sum(axis=1) / 1.0
    # average diagonal of logits
    labels = T.tensor(np.eye(logits.data.shape[0]), requires_grad=False)
    diag = (logits * labels).sum() / float(logits.data.shape[0])
    lse_mean = lse.mean()
    loss_ab = lse_mean - diag
    # symmetric term: transpose logits
    lt = T.transpose(logits, 1, 0)
    mx2 = T.tensor(np.max(lt.data, axis=1, keepdims=True), requires_grad=False)
    lse2 = mx2 + T.log(T.exp(lt - mx2).sum(axis=1, keepdims=True))
    loss_ba = lse2.mean() - diag
    return (loss_ab + loss_ba) * 0.5


class FeatureDiscoveryIndex:
    """Patch embeddings, self-supervised projection, clusters and prototypes."""

    def __init__(self, pixel_size_m: float, projection: ContrastiveProjection | None = None,
                 descriptor_mean: np.ndarray | None = None, descriptor_std: np.ndarray | None = None):
        self.pixel_size_m = float(pixel_size_m)
        self.projection = projection
        self.descriptor_mean = descriptor_mean
        self.descriptor_std = descriptor_std
        self.records: list[dict[str, Any]] = []
        self.descriptors = np.zeros((0, 0))
        self.embeddings = np.zeros((0, 0))
        self.assignments = np.zeros(0, dtype=np.int64)
        self.centroids = np.zeros((0, 0))
        self.cluster_metadata: dict[str, Any] = {}

    def fit(self, patches: Sequence[dict[str, Any]] | Sequence[np.ndarray] | np.ndarray, *,
            n_clusters: int | None = None, contrastive_steps: int = 60, contrastive_batch: int = 24,
            embed_dim: int = 16, hidden_dim: int = 32, seed: int = 0,
            augmentations: int = 4, temperature: float = 0.15, use_contrastive: bool = True,
            extra_metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        """Extract descriptors/embeddings, train InfoNCE projection and cluster.

        ``patches`` may be a list of patch dicts from
        :func:`extract_heightfield_patches`, a list/array of raw 2D patches.
        Provenance metadata from dicts is retained per patch.
        """
        items: list[dict[str, Any]] = []
        for i, item in enumerate(patches):
            if isinstance(item, dict) and "patch" in item:
                rec = {k: copy.deepcopy(v) for k, v in item.items() if k != "patch"}
                rec["patch"] = np.asarray(item["patch"], dtype=np.float64)
            else:
                rec = {"patch": np.asarray(item, dtype=np.float64), "provenance": "unspecified",
                       "source_id": f"patch_{i}", "region": "unspecified"}
            items.append(rec)
        if len(items) < 2:
            raise ValueError("feature discovery requires at least 2 patches")
        raw_desc = np.stack([patch_descriptor(rec["patch"], self.pixel_size_m) for rec in items], axis=0)
        self.descriptor_mean, self.descriptor_std = _standardize_fit(raw_desc)
        X = _standardize_apply(raw_desc, self.descriptor_mean, self.descriptor_std)
        contrastive_info: dict[str, Any] = {"enabled": bool(use_contrastive)}
        if use_contrastive:
            # augmentations per patch; InfoNCE between two randomly augmented views
            aug_desc = []
            for rec in items:
                aug_desc.append(np.stack([patch_descriptor(augment_patch(rec["patch"], k), self.pixel_size_m)
                                          for k in range(max(2, int(augmentations)))], axis=0))
            proj = ContrastiveProjection(X.shape[1], embed_dim, hidden_dim, seed=seed)
            rng = np.random.default_rng(int(seed) + 101)
            opt = Adam(proj.parameters(), lr=0.02, weight_decay=1e-4, clip_norm=10.0)
            hist = []
            for step in range(int(contrastive_steps)):
                n = len(items)
                bs = min(int(contrastive_batch), n)
                idx = rng.choice(n, size=bs, replace=False)
                a_idx = rng.integers(0, aug_desc[0].shape[0], size=bs)
                b_idx = rng.integers(0, aug_desc[0].shape[0], size=bs)
                # avoid trivially identical augmentation if possible
                for ii in range(bs):
                    if aug_desc[idx[ii]].shape[0] > 1 and a_idx[ii] == b_idx[ii]:
                        b_idx[ii] = (a_idx[ii] + 1) % aug_desc[idx[ii]].shape[0]
                xa = np.stack([_standardize_apply(aug_desc[idx[ii]][a_idx[ii]][None, :], self.descriptor_mean, self.descriptor_std)[0] for ii in range(bs)])
                xb = np.stack([_standardize_apply(aug_desc[idx[ii]][b_idx[ii]][None, :], self.descriptor_mean, self.descriptor_std)[0] for ii in range(bs)])
                loss = info_nce_loss(proj.forward(xa), proj.forward(xb), temperature)
                loss.backward()
                opt.step()
                opt.zero_grad()
                if step == 0 or step == int(contrastive_steps) - 1 or (step + 1) % max(1, int(contrastive_steps) // 8) == 0:
                    hist.append({"step": step, "loss": float(loss.data)})
            self.projection = proj
            emb = proj.forward_numpy(X)
            contrastive_info.update({"steps": int(contrastive_steps), "final_loss": hist[-1]["loss"] if hist else None,
                                     "history": hist, "temperature": float(temperature),
                                     "objective": "symmetric InfoNCE on deterministic dihedral augmentation views",
                                     "note": "self-supervised projection; no geological labels used"})
        else:
            self.projection = None
            # deterministic PCA-like random-free embeddings: standardised descriptors truncated/padded
            emb = X.copy()
            if emb.shape[1] > embed_dim:
                emb = emb[:, :embed_dim]
            elif emb.shape[1] < embed_dim:
                emb = np.concatenate([emb, np.zeros((emb.shape[0], embed_dim - emb.shape[1]))], axis=1)
            contrastive_info.update({"steps": 0, "objective": "standardised descriptor embedding (no contrastive training)"})
        # L2 normalise embeddings for cosine/cosine-distance clustering and search
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        emb_norm = emb / np.maximum(norms, 1e-12)
        self.descriptors = raw_desc
        self.embeddings = emb_norm
        k = int(n_clusters) if n_clusters is not None else max(2, min(8, int(round(math.sqrt(len(items))))))
        k = max(1, min(k, len(items)))
        assignments, centroids, inertia = _kmeans(emb_norm, k, seed=seed)
        self.assignments = assignments
        self.centroids = centroids
        # build records
        self.records = []
        for i, rec in enumerate(items):
            self.records.append({
                "index": int(i), "patch_shape": list(rec["patch"].shape),
                "source_id": rec.get("source_id", "unknown"),
                "region": rec.get("region", "unknown"),
                "provenance": rec.get("provenance", "unspecified"),
                "row": rec.get("row"), "col": rec.get("col"),
                "extra": {k: v for k, v in rec.items() if k not in ("patch", "source_id", "region", "provenance", "row", "col")},
                "cluster": int(assignments[i]),
                "cluster_label": f"cluster_{int(assignments[i]):02d}",
            })
        # cluster summaries with nearest/farthest members and diversity
        from collections import Counter
        self.cluster_metadata = {}
        for c in range(k):
            members = np.flatnonzero(assignments == c)
            if members.size == 0:
                continue
            dist_to_centroid = 1.0 - (emb_norm[members] @ centroids[c])
            representative = int(members[int(np.argmin(dist_to_centroid))])
            provs = Counter(str(self.records[int(i)]["provenance"]) for i in members)
            regions = Counter(str(self.records[int(i)]["region"]) for i in members)
            self.cluster_metadata[f"cluster_{c:02d}"] = {
                "cluster_id": int(c), "label": f"cluster_{c:02d}",
                "label_status": "unsupervised motif id only; NOT an authoritative geological classification",
                "size": int(members.size), "member_indices": [int(i) for i in members],
                "representative_index": representative,
                "representative_source_id": self.records[representative]["source_id"],
                "representative_region": self.records[representative]["region"],
                "mean_intra_distance": float(np.mean(dist_to_centroid)),
                "provenance_counts": dict(provs), "region_counts": dict(regions),
                "mean_descriptor": {f"d{j}": float(v) for j, v in enumerate(raw_desc[members].mean(axis=0))},
            }
        return {
            "patches": len(items), "descriptor_dim": int(raw_desc.shape[1]),
            "embedding_dim": int(emb_norm.shape[1]), "n_clusters": k, "inertia": float(inertia),
            "contrastive": contrastive_info, "cluster_metadata": self.cluster_metadata,
            "provenance": "self-supervised unsupervised prototype discovery; cluster labels are hypotheses",
            "extra_metadata": copy.deepcopy(extra_metadata or {}),
        }

    def encode(self, patches: Sequence[np.ndarray] | np.ndarray) -> np.ndarray:
        if self.descriptor_mean is None or self.descriptor_std is None:
            raise RuntimeError("index not fitted")
        p_list = [np.asarray(p, dtype=np.float64) for p in patches]
        desc = np.stack([patch_descriptor(p, self.pixel_size_m) for p in p_list], axis=0)
        X = _standardize_apply(desc, self.descriptor_mean, self.descriptor_std)
        emb = self.projection.forward_numpy(X) if self.projection is not None else X[:, :self.embeddings.shape[1]]
        if emb.shape[1] < self.embeddings.shape[1]:
            emb = np.concatenate([emb, np.zeros((emb.shape[0], self.embeddings.shape[1] - emb.shape[1]))], axis=1)
        emb = emb[:, :self.embeddings.shape[1]]
        return emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)

    def query(self, patch: np.ndarray | None = None, *, embedding: np.ndarray | None = None,
              top_k: int = 5) -> dict[str, Any]:
        if embedding is None:
            if patch is None:
                raise ValueError("query needs patch or embedding")
            q = self.encode([patch])[0]
        else:
            q = np.asarray(embedding, dtype=np.float64).reshape(-1)
            q = q / max(float(np.linalg.norm(q)), 1e-12)
        sim = self.embeddings @ q
        order = np.argsort(-sim, kind="stable")[:max(1, int(top_k))]
        matches = []
        for idx in order:
            rec = self.records[int(idx)]
            matches.append({"index": int(idx), "cosine_similarity": float(sim[idx]),
                            "cluster_label": rec["cluster_label"], "source_id": rec["source_id"],
                            "region": rec["region"], "provenance": rec["provenance"],
                            "row": rec["row"], "col": rec["col"]})
        nearest_cluster = int(np.argmax(self.centroids @ q))
        return {"query_matches": matches, "nearest_prototype": f"cluster_{nearest_cluster:02d}",
                "prototype_similarity": float((self.centroids @ q)[nearest_cluster]),
                "note": "similarity search returns source-linked examples; prototype label is an unsupervised motif id"}

    def prototype_tokens(self, patches: Sequence[np.ndarray] | np.ndarray, *, temperature: float = 0.1) -> np.ndarray:
        """Soft prototype-response conditioning tokens (N, n_clusters) in [0, 1]."""
        if self.centroids.shape[0] == 0:
            raise RuntimeError("index has no prototypes")
        q = self.encode(patches)
        logits = (q @ self.centroids.T) / max(float(temperature), 1e-9)
        logits -= logits.max(axis=1, keepdims=True)
        ex = np.exp(logits)
        return ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)

    def prototype_patch(self, cluster_id: int, patches: Sequence[np.ndarray]) -> np.ndarray:
        label = f"cluster_{int(cluster_id):02d}"
        rep = self.cluster_metadata[label]["representative_index"]
        return np.asarray(patches[rep], dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": "NaturalFeatureDiscoveryIndex", "version": 1,
            "pixel_size_m": self.pixel_size_m,
            "descriptor_mean": None if self.descriptor_mean is None else self.descriptor_mean.tolist(),
            "descriptor_std": None if self.descriptor_std is None else self.descriptor_std.tolist(),
            "projection": None if self.projection is None else {**self.projection.config,
                                                                 "state": {k: v.tolist() for k, v in self.projection.param_state().items()}},
            "records": self.records, "assignments": self.assignments.tolist(),
            "centroids": self.centroids.tolist(),
            "cluster_metadata": self.cluster_metadata,
            "note": "unsupervised discovered motifs with source-linked provenance; labels are not authoritative geological classes",
        }

    def save(self, path: str | Path) -> Path:
        import json
        from pathlib import Path as _P
        p = _P(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        np.savez_compressed(p.with_suffix(".npz"), descriptors=self.descriptors, embeddings=self.embeddings)
        return p

    @classmethod
    def load(cls, path: str | Path) -> "FeatureDiscoveryIndex":
        import json
        from pathlib import Path as _P
        p = _P(path)
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("format") != "NaturalFeatureDiscoveryIndex":
            raise ValueError("not a NaturalFeatureDiscoveryIndex file")
        proj = None
        if d.get("projection"):
            pc = d["projection"]
            proj = ContrastiveProjection(int(pc["input_dim"]), int(pc["embed_dim"]), int(pc["hidden_dim"]), int(pc["seed"]))
            proj.load_param_state(pc["state"])
        idx = cls(float(d["pixel_size_m"]), projection=proj,
                  descriptor_mean=np.asarray(d["descriptor_mean"], dtype=np.float64) if d.get("descriptor_mean") is not None else None,
                  descriptor_std=np.asarray(d["descriptor_std"], dtype=np.float64) if d.get("descriptor_std") is not None else None)
        idx.records = d["records"]; idx.assignments = np.asarray(d["assignments"], dtype=np.int64)
        idx.centroids = np.asarray(d["centroids"], dtype=np.float64)
        idx.cluster_metadata = d.get("cluster_metadata", {})
        z = p.with_suffix(".npz")
        if z.exists():
            zz = np.load(z, allow_pickle=False)
            idx.descriptors = zz["descriptors"]; idx.embeddings = zz["embeddings"]
        return idx

    def save_prototype_sheet(self, path: str | Path, patches: Sequence[np.ndarray], *, max_per_row: int = 4) -> Path | None:
        """Save a visual inspection sheet without auto-assigning geological names."""
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception:
            return None
        labels = sorted(self.cluster_metadata.keys(), key=lambda s: int(s.split("_")[-1]))
        n = len(labels)
        if n == 0:
            return None
        cols = max(1, int(max_per_row)); rows = int(math.ceil(n / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(3.0 * cols, 2.8 * rows), squeeze=False)
        for ax in axes.ravel():
            ax.axis("off")
        for k, label in enumerate(labels):
            ax = axes[k // cols][k % cols]
            meta = self.cluster_metadata[label]
            rep = int(meta["representative_index"])
            ax.imshow(np.asarray(patches[rep], dtype=np.float64), cmap="terrain", origin="upper")
            ax.set_title(f"{label} (n={meta['size']}, id only)", fontsize=8)
            ax.axis("off")
        fig.tight_layout()
        p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=120); plt.close(fig)
        return p


def _kmeans(X: np.ndarray, k: int, *, seed: int = 0, max_iter: int = 80, restarts: int = 4) -> tuple[np.ndarray, np.ndarray, float]:
    """Deterministic k-means++ with fixed-seed restarts on embeddings."""
    n = X.shape[0]
    rng = np.random.default_rng(int(seed) + 7919)
    best_assign = None; best_cent = None; best_inertia = float("inf")
    for _ in range(max(1, int(restarts))):
        # k-means++ initialisation
        centers = [int(rng.integers(0, n))]
        for _c in range(1, k):
            d2 = np.min(((X[:, None, :] - X[centers][None, :, :]) ** 2).sum(axis=2), axis=1)
            if d2.sum() <= 1e-30:
                centers.append(int(rng.integers(0, n)))
            else:
                centers.append(int(rng.choice(n, p=d2 / d2.sum())))
        C = X[centers].copy()
        assign = np.zeros(n, dtype=np.int64)
        for _it in range(int(max_iter)):
            dist2 = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
            new_assign = np.argmin(dist2, axis=1)
            new_C = C.copy()
            for c in range(k):
                m = new_assign == c
                if m.any():
                    new_C[c] = X[m].mean(axis=0)
                else:
                    # re-seed empty cluster to furthest point
                    far = int(np.argmax(np.min(dist2, axis=1)))
                    new_C[c] = X[far]
            if np.array_equal(new_assign, assign) and np.allclose(new_C, C):
                assign = new_assign; C = new_C
                break
            assign = new_assign; C = new_C
        dist2 = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
        inertia = float(np.min(dist2, axis=1).sum())
        if inertia < best_inertia:
            best_inertia = inertia; best_assign = assign; best_cent = C
    # sort clusters deterministically by size then centroid norm for stable ids
    order = np.lexsort((np.linalg.norm(best_cent, axis=1), -np.bincount(best_assign, minlength=k)))
    remap = np.zeros(k, dtype=np.int64); remap[order] = np.arange(k)
    best_assign = remap[best_assign]
    best_cent = best_cent[order]
    return best_assign, best_cent, best_inertia
