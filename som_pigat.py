"""
SOM-PIGAT core implementation
=============================
"""

from __future__ import annotations

import argparse
import json
import os
import random
import warnings
from dataclasses import asdict, dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F
from minisom import MiniSom
from scipy.ndimage import gaussian_filter
from scipy.stats import gaussian_kde
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors, kneighbors_graph
from sklearn.preprocessing import MinMaxScaler, RobustScaler
from torch_geometric.data import Data
from torch_geometric.nn import GATConv

warnings.filterwarnings("ignore", category=UserWarning)


@dataclass
class SOMPIGATConfig:

    # SOM branch
    som_grid_size: int = 10
    som_iterations: int = 50_000
    som_learning_rate: float = 0.5
    som_sigma: float = 1.0
    som_kde_bw: float = 0.5
    train_ratio: float = 0.6
    random_seed: int = 42

    # Friction attenuation
    friction_lambda: float = 0.25
    friction_neighbors: int = 20

    # GAT branch
    hidden_channels: int = 32
    gat_heads: int = 4
    knn_neighbors: int = 8
    dropout: float = 0.30
    epochs: int = 150
    lr: float = 5e-3
    weight_decay: float = 1e-3
    positive_weight: float = 5.0
    negative_ratio: int = 8
    negative_som_threshold: float = 10.0

    # Multi-objective loss weights
    omega_bce: float = 0.5
    omega_kd: float = 1.0
    omega_phys: float = 0.05
    omega_cl: float = 0.05
    contrastive_margin: float = 1.0

    # Output post-processing
    smooth_regular_grid: bool = True
    smooth_sigma: float = 1.0


class SOMGuidedPIGAT(nn.Module):
    """SOM-guided physics-guided Graph Attention Network.

    The model returns both suitability scores and latent embeddings. The
    embeddings are used by the triplet contrastive loss.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 32,
        gat_heads: int = 4,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        self.dropout = dropout
        self.conv1 = GATConv(in_channels, hidden_channels, heads=gat_heads, concat=True)
        self.conv2 = GATConv(hidden_channels * gat_heads, hidden_channels, heads=1, concat=False)

        self.proj_head = nn.Sequential(
            nn.Linear(hidden_channels, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 16),
        )
        self.score_head = nn.Sequential(
            nn.Linear(hidden_channels, 16),
            nn.ReLU(inplace=True),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = F.elu(self.conv1(x, edge_index))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = self.conv2(h, edge_index)
        score = self.score_head(h).squeeze(-1)
        embedding = self.proj_head(h)
        return score, embedding


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_mask_classes(value: str) -> Tuple[int, ...]:
    if not value:
        return tuple()
    return tuple(int(v.strip()) for v in value.split(",") if v.strip())


def require_columns(gdf: gpd.GeoDataFrame, cols: Sequence[str], name: str = "GeoDataFrame") -> None:
    missing = [c for c in cols if c not in gdf.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def centroid_xy(gdf: gpd.GeoDataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Return x/y coordinates for point or polygon grid layers."""
    geom_type = gdf.geometry.geom_type.iloc[0]
    if geom_type == "Point":
        return gdf.geometry.x.to_numpy(), gdf.geometry.y.to_numpy()
    cent = gdf.geometry.centroid
    return cent.x.to_numpy(), cent.y.to_numpy()


def load_inputs(grid_path: str, turbine_path: str) -> Tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    grid = gpd.read_file(grid_path).copy()
    turbines = gpd.read_file(turbine_path).copy()
    if grid.empty:
        raise ValueError(f"Empty grid file: {grid_path}")
    if turbines.empty:
        raise ValueError(f"Empty turbine file: {turbine_path}")
    if grid.crs is not None and turbines.crs is not None and grid.crs != turbines.crs:
        turbines = turbines.to_crs(grid.crs)
    return grid, turbines


def prepare_som_features(
    grid: gpd.GeoDataFrame,
    feature_cols: Sequence[str],
) -> Tuple[gpd.GeoDataFrame, np.ndarray, MinMaxScaler]:
    """Normalize SOM features and convert adverse variables into favorable directions."""
    require_columns(grid, feature_cols, "grid")
    clean = grid.dropna(subset=feature_cols).copy().reset_index(drop=True)
    scaler = MinMaxScaler(feature_range=(0, 1))
    x_norm = scaler.fit_transform(clean[list(feature_cols)].to_numpy(dtype=float))

    # Expected order: V_micro, Z0_eff, Slope, Dist_Road, DEM.
    # Wind and roughness are kept as normalized magnitudes; slope, distance,
    # and elevation are inverted to represent flatness/accessibility/low elevation.
    if len(feature_cols) >= 3:
        x_norm[:, 2] = 1.0 - x_norm[:, 2]  # flatter terrain is better
    if len(feature_cols) >= 4:
        x_norm[:, 3] = 1.0 - x_norm[:, 3]  # shorter road distance is better
    if len(feature_cols) >= 5:
        x_norm[:, 4] = 1.0 - x_norm[:, 4]  # lower elevation proxy
    return clean, x_norm, scaler


def join_turbines_to_grid(
    turbines_train: gpd.GeoDataFrame,
    grid_clean: gpd.GeoDataFrame,
    max_distance: float = 250.0,
) -> np.ndarray:
    """Map training turbine points to nearest grid-cell indices."""
    grid_tmp = grid_clean.drop(columns=["index_left", "index_right"], errors="ignore")
    turb_tmp = turbines_train.drop(columns=["index_left", "index_right"], errors="ignore")

    try:
        joined = gpd.sjoin_nearest(turb_tmp, grid_tmp, how="inner", max_distance=max_distance)
        idx = joined["index_right"].to_numpy(dtype=int)
    except Exception:
        buffered = grid_tmp.copy()
        buffered["geometry"] = buffered.geometry.buffer(max_distance / 2.0)
        joined = gpd.sjoin(turb_tmp, buffered, how="inner", predicate="intersects")
        idx = joined["index_right"].to_numpy(dtype=int)

    idx = np.unique(idx)
    if len(idx) == 0:
        raise RuntimeError("No training turbine could be matched to the assessment grid.")
    return idx


def derive_som_feature_weights(x_train_turbines: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Feature dispersion based weighting used for BMU assignment."""
    std_dev = np.std(x_train_turbines, axis=0) + eps
    weights = 1.0 / std_dev
    return weights / weights.sum()


def build_som_prior(
    x_norm: np.ndarray,
    train_indices: np.ndarray,
    cfg: SOMPIGATConfig,
) -> Tuple[MiniSom, np.ndarray, np.ndarray, np.ndarray]:
    """Train SOM and compute turbine-distribution topological prior on SOM lattice."""
    x_train = x_norm[train_indices]
    feature_weights = derive_som_feature_weights(x_train)

    som = MiniSom(
        x=cfg.som_grid_size,
        y=cfg.som_grid_size,
        input_len=x_norm.shape[1],
        sigma=cfg.som_sigma,
        learning_rate=cfg.som_learning_rate,
        topology="hexagonal",
        random_seed=cfg.random_seed,
    )
    som.random_weights_init(x_norm)
    som.train_random(x_norm, cfg.som_iterations, verbose=False)

    train_bmu = np.array([som.winner(v) for v in x_train])
    if len(np.unique(train_bmu, axis=0)) < 2:
        # Fallback for very small or degenerate turbine samples.
        topo = np.zeros((cfg.som_grid_size, cfg.som_grid_size), dtype=float)
        for row, col in train_bmu:
            topo[row, col] += 1.0
        topo = gaussian_filter(topo, sigma=max(cfg.som_kde_bw, 0.5))
    else:
        kde = gaussian_kde(train_bmu.T, bw_method=cfg.som_kde_bw)
        grid_x, grid_y = np.mgrid[0 : cfg.som_grid_size, 0 : cfg.som_grid_size]
        grid_coords = np.vstack([grid_x.ravel(), grid_y.ravel()])
        topo = kde(grid_coords).reshape(cfg.som_grid_size, cfg.som_grid_size)

    topology_prob = (topo - topo.min()) / (topo.max() - topo.min() + 1e-8)
    return som, topology_prob, feature_weights, train_bmu


def map_grid_to_som_prior(
    x_norm: np.ndarray,
    som: MiniSom,
    topology_prob: np.ndarray,
    feature_weights: np.ndarray,
) -> np.ndarray:
    """Assign each grid cell to its weighted BMU and obtain its SOM prior score."""
    som_weights = som.get_weights().reshape(-1, x_norm.shape[1])
    dist = np.sum(((x_norm[:, None, :] - som_weights[None, :, :]) ** 2) * feature_weights, axis=2)
    bmu_flat = np.argmin(dist, axis=1)
    return topology_prob.flatten()[bmu_flat]


def apply_friction_attenuation(
    grid_clean: gpd.GeoDataFrame,
    x_norm: np.ndarray,
    som_prior: np.ndarray,
    feature_weights: np.ndarray,
    cfg: SOMPIGATConfig,
) -> np.ndarray:
    """Attenuate SOM prior using roughness/flatness-related local friction."""
    x_coord, y_coord = centroid_xy(grid_clean)
    coords = np.column_stack([x_coord, y_coord])
    n_neighbors = min(cfg.friction_neighbors, len(grid_clean))
    nbrs = NearestNeighbors(n_neighbors=n_neighbors, algorithm="ball_tree").fit(coords)
    _, idx = nbrs.kneighbors(coords)

    # Use roughness and flatness channels following the original script.
    w_rough = feature_weights[1] if len(feature_weights) > 1 else 0.5
    w_flat = feature_weights[2] if len(feature_weights) > 2 else 0.5
    denom = w_rough + w_flat + 1e-8
    resistance = 1.0 - (x_norm[:, 1] * (w_rough / denom) + x_norm[:, 2] * (w_flat / denom))
    local_friction = np.mean(resistance[idx], axis=1)
    return som_prior * (1.0 - cfg.friction_lambda * local_friction)


def apply_landcover_mask(
    grid_clean: gpd.GeoDataFrame,
    score: np.ndarray,
    raster_path: Optional[str],
    mask_classes: Sequence[int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Set suitability score to zero for excluded land-cover raster classes."""
    if raster_path is None or not raster_path or not os.path.exists(raster_path) or not mask_classes:
        return score, np.array([], dtype=int)

    x_coord, y_coord = centroid_xy(grid_clean)
    coords = [(float(x), float(y)) for x, y in zip(x_coord, y_coord)]
    with rasterio.open(raster_path) as src:
        values = np.array([v[0] for v in src.sample(coords)])
    mask_idx = np.where(np.isin(values, np.asarray(mask_classes)))[0]
    score = score.copy()
    score[mask_idx] = 0.0
    return score, mask_idx


def scale_to_0_100(score: np.ndarray, mask_idx: Optional[np.ndarray] = None) -> np.ndarray:
    """Robustly scale positive scores to 0--100 using the 2nd--98th percentiles."""
    scaled = np.asarray(score, dtype=float).copy()
    valid = scaled[scaled > 0]
    if len(valid) == 0:
        return scaled
    p_min, p_max = np.percentile(valid, [2, 98])
    if p_max <= p_min:
        return np.zeros_like(scaled)
    scaled = np.clip(scaled, p_min, p_max)
    scaled = (scaled - p_min) / (p_max - p_min) * 100.0
    if mask_idx is not None and len(mask_idx) > 0:
        scaled[mask_idx] = 0.0
    return scaled


def compute_triplet_loss(
    embeddings: torch.Tensor,
    pos_idx: torch.Tensor,
    neg_idx: torch.Tensor,
    margin: float = 1.0,
) -> torch.Tensor:
    """Triplet contrastive loss for positive turbine and reliable negative samples."""
    if len(pos_idx) < 2 or len(neg_idx) < 1:
        return embeddings.new_tensor(0.0)
    n = min(len(pos_idx), len(neg_idx))
    perm_pos = pos_idx[torch.randperm(len(pos_idx), device=pos_idx.device)[:n]]
    perm_neg = neg_idx[torch.randperm(len(neg_idx), device=neg_idx.device)[:n]]
    anchors = embeddings[pos_idx[:n]]
    positives = embeddings[perm_pos]
    negatives = embeddings[perm_neg]
    return nn.TripletMarginLoss(margin=margin, p=2)(anchors, positives, negatives)


def build_graph_data(
    grid_clean: gpd.GeoDataFrame,
    som_score_0_100: np.ndarray,
    train_indices: np.ndarray,
    cfg: SOMPIGATConfig,
    gcn_feature_cols: Sequence[str],
    device: torch.device,
) -> Data:
    """Construct PyG Data object for SOM-PIGAT."""
    require_columns(grid_clean, gcn_feature_cols, "grid")
    x_coord, y_coord = centroid_xy(grid_clean)
    work = grid_clean.copy()
    work["coord_x"] = x_coord
    work["coord_y"] = y_coord

    feature_cols = list(gcn_feature_cols) + ["coord_x", "coord_y"]
    scaler = RobustScaler()
    x_scaled = scaler.fit_transform(work[feature_cols].to_numpy(dtype=float))
    x_tensor = torch.as_tensor(x_scaled, dtype=torch.float32)

    coords = np.column_stack([x_coord, y_coord])
    knn = min(cfg.knn_neighbors, max(1, len(work) - 1))
    adj = kneighbors_graph(coords, n_neighbors=knn, mode="connectivity", include_self=False)
    edge_index = torch.as_tensor(np.vstack(adj.nonzero()), dtype=torch.long)

    neg_pool = np.where(som_score_0_100 < cfg.negative_som_threshold)[0]
    neg_pool = np.setdiff1d(neg_pool, train_indices)
    np.random.shuffle(neg_pool)
    neg_idx = neg_pool[: max(1, len(train_indices) * cfg.negative_ratio)]

    y = torch.zeros(len(work), dtype=torch.float32)
    y[train_indices] = 1.0
    train_mask = torch.zeros(len(work), dtype=torch.bool)
    train_mask[train_indices] = True
    train_mask[neg_idx] = True

    v_micro = torch.as_tensor(work["V_micro"].to_numpy(dtype=float), dtype=torch.float32)
    som_soft = torch.as_tensor(som_score_0_100 / 100.0, dtype=torch.float32)

    data = Data(
        x=x_tensor,
        edge_index=edge_index,
        y=y,
        train_mask=train_mask,
        v_micro=v_micro,
        som_score=som_soft,
    )
    data.pos_idx = torch.as_tensor(train_indices, dtype=torch.long)
    data.neg_idx = torch.as_tensor(neg_idx, dtype=torch.long)
    return data.to(device)


def train_model(
    data: Data,
    in_channels: int,
    cfg: SOMPIGATConfig,
    device: torch.device,
) -> SOMGuidedPIGAT:
    model = SOMGuidedPIGAT(
        in_channels=in_channels,
        hidden_channels=cfg.hidden_channels,
        gat_heads=cfg.gat_heads,
        dropout=cfg.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    model.train()
    for epoch in range(1, cfg.epochs + 1):
        optimizer.zero_grad()
        scores, embeddings = model(data.x, data.edge_index)

        mask = data.train_mask
        sample_weight = torch.where(data.y[mask] == 1, cfg.positive_weight, 1.0)
        loss_bce = F.binary_cross_entropy(scores[mask], data.y[mask], weight=sample_weight)
        loss_kd = torch.mean((scores - data.som_score) ** 2)
        v_norm = data.v_micro / (data.v_micro.max() + 1e-8)
        loss_phys = torch.mean((scores - v_norm) ** 2)
        loss_cl = compute_triplet_loss(embeddings, data.pos_idx, data.neg_idx, cfg.contrastive_margin)

        loss = (
            cfg.omega_bce * loss_bce
            + cfg.omega_kd * loss_kd
            + cfg.omega_phys * loss_phys
            + cfg.omega_cl * loss_cl
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if epoch == 1 or epoch % 30 == 0 or epoch == cfg.epochs:
            print(
                f"Epoch {epoch:03d}/{cfg.epochs} | "
                f"loss={loss.item():.4f} | "
                f"BCE={loss_bce.item():.4f}, KD={loss_kd.item():.4f}, "
                f"Phys={loss_phys.item():.4f}, CL={loss_cl.item():.4f}"
            )
    return model


def smooth_scores_on_regular_grid(grid_clean: gpd.GeoDataFrame, scores: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Apply Gaussian smoothing if the assessment grid is regular."""
    try:
        x_coord, y_coord = centroid_xy(grid_clean)
        x_unique = np.sort(np.unique(x_coord))
        y_unique = np.sort(np.unique(y_coord))[::-1]
        rows, cols = len(y_unique), len(x_unique)
        matrix = np.zeros((rows, cols), dtype=float)
        x_idx = np.searchsorted(x_unique, x_coord)
        y_idx = np.searchsorted(y_unique, y_coord)
        matrix[y_idx, x_idx] = scores
        matrix_smooth = gaussian_filter(matrix, sigma=sigma)
        return matrix_smooth[y_idx, x_idx]
    except Exception:
        return scores


def run_pipeline(
    grid_path: str,
    turbine_path: str,
    out_dir: str,
    land_cover_path: Optional[str] = None,
    mask_classes: Sequence[int] = (5, 6),
    cfg: Optional[SOMPIGATConfig] = None,
    som_feature_cols: Sequence[str] = ("V_micro", "Z0_eff", "Slope", "Dist_Road", "DEM"),
    gcn_feature_cols: Sequence[str] = ("V_micro", "Slope", "Dist_Road", "DEM"),
    device_name: str = "cpu",
) -> gpd.GeoDataFrame:
    cfg = cfg or SOMPIGATConfig()
    set_seed(cfg.random_seed)
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device(device_name if torch.cuda.is_available() or device_name == "cpu" else "cpu")

    print("Loading grid and turbine data...")
    grid, turbines = load_inputs(grid_path, turbine_path)
    grid_clean, x_som, _ = prepare_som_features(grid, som_feature_cols)

    print("Splitting turbine samples and matching training turbines to grid cells...")
    turbines_train, turbines_test = train_test_split(
        turbines,
        test_size=1.0 - cfg.train_ratio,
        random_state=cfg.random_seed,
    )
    train_indices = join_turbines_to_grid(turbines_train, grid_clean)
    turbines_test.to_file(os.path.join(out_dir, "test_turbines.gpkg"), driver="GPKG")

    print("Training SOM and constructing topological prior...")
    som, topology_prob, feature_weights, train_bmu = build_som_prior(x_som, train_indices, cfg)
    som_prior = map_grid_to_som_prior(x_som, som, topology_prob, feature_weights)

    print("Applying friction attenuation and optional hard mask...")
    som_raw = apply_friction_attenuation(grid_clean, x_som, som_prior, feature_weights, cfg)
    som_raw, mask_idx = apply_landcover_mask(grid_clean, som_raw, land_cover_path, mask_classes)
    som_score = scale_to_0_100(som_raw, mask_idx)
    grid_clean["SOM_Score"] = som_score

    print("Building KNN graph and training SOM-PIGAT...")
    data = build_graph_data(grid_clean, som_score, train_indices, cfg, gcn_feature_cols, device)
    model = train_model(data, in_channels=len(gcn_feature_cols) + 2, cfg=cfg, device=device)

    print("Predicting suitability scores...")
    model.eval()
    with torch.no_grad():
        scores, _ = model(data.x, data.edge_index)
    final_score = scores.detach().cpu().numpy() * 100.0

    if cfg.smooth_regular_grid:
        final_score = smooth_scores_on_regular_grid(grid_clean, final_score, cfg.smooth_sigma)
    if len(mask_idx) > 0:
        final_score[mask_idx] = 0.0

    grid_clean["SOMPIGAT_Score"] = final_score

    out_gpkg = os.path.join(out_dir, "som_pigat_suitability.gpkg")
    out_model = os.path.join(out_dir, "som_pigat_model.pth")
    out_meta = os.path.join(out_dir, "som_pigat_metadata.json")

    grid_clean.to_file(out_gpkg, driver="GPKG")
    torch.save(model.state_dict(), out_model)
    with open(out_meta, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": asdict(cfg),
                "som_feature_cols": list(som_feature_cols),
                "gcn_feature_cols": list(gcn_feature_cols),
                "feature_weights": feature_weights.tolist(),
                "num_train_turbine_grid_cells": int(len(train_indices)),
                "outputs": {"gpkg": out_gpkg, "model": out_model},
            },
            f,
            indent=2,
        )

    print("Done.")
    print(f"Suitability map: {out_gpkg}")
    print(f"Model weights:    {out_model}")
    print(f"Metadata:         {out_meta}")
    return grid_clean


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run SOM-PIGAT core suitability mapping.")
    parser.add_argument("--grid", required=True, help="Assessment-grid GeoPackage/Shapefile path.")
    parser.add_argument("--turbines", required=True, help="Existing wind-turbine point layer path.")
    parser.add_argument("--out-dir", default="outputs_som_pigat", help="Output directory.")
    parser.add_argument("--land-cover", default=None, help="Optional land-cover raster used for hard masking.")
    parser.add_argument("--mask-classes", default="5,6", help="Comma-separated land-cover classes to mask, e.g., '5,6'.")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="Training device.")
    parser.add_argument("--epochs", type=int, default=150, help="Number of GAT training epochs.")
    parser.add_argument("--som-iterations", type=int, default=50_000, help="Number of SOM iterations.")
    parser.add_argument("--som-grid-size", type=int, default=10, help="SOM lattice size.")
    parser.add_argument("--knn", type=int, default=8, help="KNN neighbors for graph construction.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    cfg = SOMPIGATConfig(
        epochs=args.epochs,
        som_iterations=args.som_iterations,
        som_grid_size=args.som_grid_size,
        knn_neighbors=args.knn,
        random_seed=args.seed,
    )
    run_pipeline(
        grid_path=args.grid,
        turbine_path=args.turbines,
        out_dir=args.out_dir,
        land_cover_path=args.land_cover,
        mask_classes=parse_mask_classes(args.mask_classes),
        cfg=cfg,
        device_name=args.device,
    )


if __name__ == "__main__":
    main()
