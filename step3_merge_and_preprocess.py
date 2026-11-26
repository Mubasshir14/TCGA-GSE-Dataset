"""Step 3: Multi-Omics Cohort Merging, Zero-Leakage Splitting & Harmonization.

This module merges ingested GEO, TCGA, and Companion CGH matrices across all 12 CRC cohorts,
executes stratified zero-leakage 3-way discovery partitioning BEFORE any statistics are fit,
and applies domain-specific multi-omics preprocessing:
  1. Multi-Cohort Assembly (assemble_multi_omics_cohorts):
     - Concatenates TCGA-COAD/READ and GEO transcriptomics via outer HGNC join.
     - Merges TCGA DNAcopy CNV with paired GSE40966 CIT-CGH log2 ratios.
     - Tracks unobserved modalities via explicit boolean availability masks.
  2. Zero-Leakage Stratified Partitioning (create_zero_leakage_splits):
     - Splits Discovery cohorts into Training-Fit (64%), Inner Validation (16%),
       and Held-Out Outer Test (20%), keeping all External Validation cohorts isolated.
     - Stratifies exclusively on cohort & modality pattern (never clinical outcomes).
  3. Fit-Only Harmonization & Feature Selection (MultiOmicsPreprocessor):
     - mRNA (3,000 genes): within-sample Rank(x)/G_i normalization + Fit MAD + Fit IQR scaling.
     - Methylation (3,000 promoter CpGs): beta clipped to [1e-6, 1-1e-6] -> logit M-values.
     - mature-miRNA (300 MIMATs) & CNV (up to quota): Fit MAD feature selection + Fit IQR scaling.
     - Saves tensors.npz, preprocessors.pkl, splits.tsv, coverage.json, and QC summaries.

Usage example:
    python step3_merge_and_preprocess.py --root "F:/Multi-Omics  Research/CRC-SSL"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

from step1_collect_datasets_and_priors import (
    atomic_write_json,
    load_config,
    load_parquet_frame,
    require_file,
    save_parquet_matrix,
    seed_all,
)


# ---------------------------------------------------------------------------
# Section 1: Multi-Cohort Merging & Availability Indicator Assembly
# ---------------------------------------------------------------------------

def assemble_multi_omics_cohorts(
    cfg: dict,
    geo_dir: Path,
    tcga_dir: Path,
    companion_dir: Path,
    out_dir: Path,
) -> Path:
    """Align metadata across all 12 cohorts and assemble unified 4-omics parquet matrices."""
    out_dir.mkdir(parents=True, exist_ok=True)
    gm = pd.read_csv(require_file(geo_dir / "metadata.tsv", "GEO metadata"), sep="\t", index_col=0)
    tm = pd.read_csv(require_file(tcga_dir / "metadata.tsv", "TCGA metadata"), sep="\t", index_col=0)
    metadata = pd.concat([gm, tm], sort=False)
    if not metadata.index.is_unique:
        raise ValueError("Duplicate patient_id across GEO and TCGA cohorts")

    rna_frames = [load_parquet_frame(geo_dir / f"{c}.mrna.parquet") for c in cfg["discovery_geo"] + cfg["validation_geo"]]
    rna_frames.append(load_parquet_frame(tcga_dir / "mrna.parquet"))
    rna_pids = pd.concat([f.iloc[:, :0] for f in rna_frames], axis=0).index
    metadata = metadata.loc[metadata.index.intersection(rna_pids)]

    for modality in cfg["modalities"]:
        if modality == "mrna":
            values = pd.concat(rna_frames, axis=0, join="outer")
        elif modality == "cnv":
            cgh = load_parquet_frame(companion_dir / "cnv.parquet")
            allowed_gse39582 = set(gm.index[gm.cohort.eq("GSE39582")])
            if not set(cgh.index) <= allowed_gse39582 or cgh.empty:
                raise ValueError("GSE40966 companion CNV patients must belong strictly to GSE39582")
            values = pd.concat([load_parquet_frame(tcga_dir / "cnv.parquet"), cgh], join="outer")
        else:
            values = load_parquet_frame(tcga_dir / f"{modality}.parquet")

        if not values.index.is_unique:
            raise ValueError(f"Duplicate patient rows detected while merging {modality}")
        values = values.reindex(metadata.index)
        save_parquet_matrix(out_dir / f"{modality}.parquet", values)

    metadata.to_csv(out_dir / "metadata.tsv", sep="\t")
    availability = pd.DataFrame(
        {m: load_parquet_frame(out_dir / f"{m}.parquet").notna().any(axis=1) for m in cfg["modalities"]}
    )
    if not availability["mrna"].all():
        raise ValueError("Every patient requires measured mRNA for cross-platform RNA KNN transfer")
    availability.to_csv(out_dir / "availability.tsv", sep="\t")
    return out_dir


# ---------------------------------------------------------------------------
# Section 2: Zero-Leakage 3-Way Discovery Partitioning & External Isolation
# ---------------------------------------------------------------------------

def create_zero_leakage_splits(metadata: pd.DataFrame, availability: pd.DataFrame, cfg: dict) -> pd.Series:
    """Stratify Discovery cohorts into fit / validation / test; keep external isolated."""
    if not metadata.index.is_unique or not metadata.index.equals(availability.index):
        raise ValueError("Metadata and availability indices must match identically")
    splits = pd.Series("external", index=metadata.index, name="split")
    seed = int(cfg["seed"])

    for _, rows in metadata.loc[metadata.role.eq("discovery")].groupby("cohort"):
        pids = rows.index.to_numpy()
        # Preserve paired 4-omics/2-omics representation ratios per split without outcome peeking.
        patterns = availability.loc[pids].astype(int).astype(str).agg("".join, axis=1)
        use_strat = patterns.value_counts().min() >= 3 and len(pids) * cfg["outer_test_fraction"] >= patterns.nunique()
        train_ids, outer_test = train_test_split(
            pids,
            test_size=cfg["outer_test_fraction"],
            random_state=seed,
            stratify=patterns if use_strat else None,
        )
        inner_pat = patterns.loc[train_ids]
        use_inner = inner_pat.value_counts().min() >= 3 and len(train_ids) * cfg["inner_validation_fraction"] >= inner_pat.nunique()
        fit_ids, val_ids = train_test_split(
            train_ids,
            test_size=cfg["inner_validation_fraction"],
            random_state=seed + 1,
            stratify=inner_pat if use_inner else None,
        )
        splits.loc[fit_ids] = "fit"
        splits.loc[val_ids] = "validation"
        splits.loc[outer_test] = "test"

    return splits


# ---------------------------------------------------------------------------
# Section 3: Fit-Only Modality Transform, Feature Selection & Harmonization
# ---------------------------------------------------------------------------

class MultiOmicsPreprocessor:
    """Outcome-free, discovery-fit-isolated feature selector and robust scaler.

    - mRNA undergoes within-sample Rank(x)/G_i normalization over the discovery-eligible
      universe to erase Affymetrix/Agilent/RNA-seq dynamic scale differences cleanly.
    - Methylation converts bounded promoter betas into logit M-values: log2(beta / (1 - beta)).
    - Top variable features are chosen solely by Fit-set MAD and scaled by Fit IQR.
    - Missing modalities stay un-imputed (zeros paired with binary availability=False masks).
    """

    def __init__(self, modality: str, cfg: dict):
        self.modality = modality
        self.cfg = cfg
        self.universe: list[str] = []
        self.features: list[str] = []
        self.median: pd.Series | None = None
        self.scale: pd.Series | None = None

    def _source_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        if self.modality == "mrna":
            arr = data.to_numpy(dtype=float)
            valid = np.isfinite(arr)
            ranks = rankdata(arr, axis=1, nan_policy="omit")
            denom = np.maximum(valid.sum(axis=1, keepdims=True), 1)
            return pd.DataFrame(ranks / denom, index=data.index, columns=data.columns)
        if self.modality == "methylation":
            finite = data.to_numpy()[np.isfinite(data.to_numpy())]
            if not np.all((finite >= 0.0) & (finite <= 1.0)):
                raise ValueError("Methylation beta values must fall within [0, 1]")
            clipped = data.clip(1e-6, 1.0 - 1e-6)
            return np.log2(clipped / (1.0 - clipped))
        return data

    def fit(self, fit_data: pd.DataFrame, fit_cohorts: pd.Series | None = None) -> MultiOmicsPreprocessor:
        """Estimate eligible universe, top-MAD panel, medians, and IQRs solely on fit patients."""
        measured = fit_data.notna().any(axis=1)
        fit_data = fit_data.loc[measured]
        max_miss = float(self.cfg["max_feature_missing_fraction"])

        eligible = fit_data.isna().mean().le(max_miss)
        if fit_cohorts is not None:
            for _, idx_grp in fit_cohorts.loc[fit_data.index].groupby(fit_cohorts.loc[fit_data.index]):
                eligible &= fit_data.loc[idx_grp.index].isna().mean().le(max_miss)
        if self.modality in ("mrna", "mirna"):
            eligible &= fit_data.gt(0).mean().ge(0.10)

        self.universe = fit_data.columns[eligible].tolist()
        transformed = self._source_transform(fit_data.reindex(columns=self.universe))
        med = transformed.median()
        mad = (transformed - med).abs().median()
        variable = mad[mad.gt(0)].sort_values(ascending=False, kind="stable")

        quota = int(self.cfg["features"][self.modality])
        self.features = variable.head(quota).index.tolist()
        if len(self.features) < 2:
            raise ValueError(f"Insufficient variable features after fit QC for {self.modality}")

        self.median = transformed[self.features].median()
        iqr = transformed[self.features].quantile(0.75) - transformed[self.features].quantile(0.25)
        self.scale = iqr.where(iqr.gt(1e-8), 1.0)
        return self

    def transform(self, data: pd.DataFrame, external: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Apply frozen preprocessing parameters without re-estimation."""
        coverage = float(np.mean([c in data.columns and data[c].notna().any() for c in self.features]))
        min_ext = float(self.cfg["min_external_feature_coverage"])
        if external and self.modality == "mrna" and coverage < min_ext:
            raise ValueError(f"External RNA panel coverage {coverage:.1%} below gate {min_ext:.1%}")

        transformed = self._source_transform(data.reindex(columns=self.universe)).reindex(columns=self.features)
        observed = transformed.notna().to_numpy()
        measured = observed.any(axis=1)
        if external and self.modality == "mrna" and (observed.mean(axis=1) < min_ext).any():
            raise ValueError("External patient falls below minimum measured mRNA feature threshold")

        values = ((transformed.fillna(self.median) - self.median) / self.scale).to_numpy(dtype=np.float32)
        values[~measured] = 0.0
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite values remaining after scaling {self.modality}")
        return values, observed, measured, coverage


def run_merge_and_harmonize(root: Path, assembled_dir: Path, out_dir: Path, cfg: dict) -> Path:
    """Execute zero-leakage splitting, fit-only harmonization, batch PCA summary, and npz bundle export."""
    out_dir.mkdir(parents=True, exist_ok=True)
    metadata = pd.read_csv(require_file(assembled_dir / "metadata.tsv", "assembled metadata"), sep="\t", index_col=0)
    availability = pd.read_csv(require_file(assembled_dir / "availability.tsv", "availability"), sep="\t", index_col=0)

    splits = create_zero_leakage_splits(metadata, availability, cfg)
    if splits.loc[metadata.role.eq("external")].ne("external").any():
        raise ValueError("Zero-leakage violation: external patients assigned to discovery split")
    splits.to_csv(out_dir / "splits.tsv", sep="\t")
    metadata.to_csv(out_dir / "metadata.tsv", sep="\t")

    fit_ids = splits.index[splits.eq("fit")]
    tensors, preprocessors, coverage_report = {}, {}, []

    for mod in cfg["modalities"]:
        values = load_parquet_frame(assembled_dir / f"{mod}.parquet").reindex(metadata.index)
        proc = MultiOmicsPreprocessor(mod, cfg).fit(values.loc[fit_ids], metadata.loc[fit_ids, "cohort"])
        preprocessors[mod] = proc

        x_mat, obs_mask, avail_vec, _ = proc.transform(values)
        tensors[f"{mod}_x"] = x_mat
        tensors[f"{mod}_observed"] = obs_mask
        tensors[f"{mod}_available"] = avail_vec

        for ext_cohort, grp in metadata.loc[metadata.role.eq("external")].groupby("cohort"):
            _, _, _, cov = proc.transform(values.loc[grp.index], external=True)
            coverage_report.append({"modality": mod, "cohort": ext_cohort, "frozen_feature_coverage": cov})

        pd.Series(proc.features, name="feature").to_csv(out_dir / f"{mod}.features.tsv", sep="\t", index=False)

    # Record unsupervised PCA embedding on harmonized mRNA to verify cross-platform convergence.
    pca = PCA(n_components=2, random_state=int(cfg["seed"]))
    mrna_pcs = pca.fit_transform(tensors["mrna_x"])
    pd.DataFrame({
        "patient_id": metadata.index,
        "cohort": metadata["cohort"].values,
        "split": splits.values,
        "PC1": mrna_pcs[:, 0],
        "PC2": mrna_pcs[:, 1],
    }).to_csv(out_dir / "mrna_batch_pca_qc.tsv", sep="\t", index=False)

    np.savez_compressed(out_dir / "tensors.npz", **tensors)
    with (out_dir / "preprocessors.pkl").open("wb") as stream:
        pickle.dump(preprocessors, stream)
    atomic_write_json(out_dir / "coverage.json", coverage_report)
    print(f"Saved harmonized tensors & frozen preprocessors to {out_dir}", flush=True)
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()

    cfg = load_config(args.root)
    seed_all(int(cfg.get("seed", 20261104)))

    assembled_dir = assemble_multi_omics_cohorts(
        cfg=cfg,
        geo_dir=args.root / "data/processed/step2_geo",
        tcga_dir=args.root / "data/processed/step2_tcga",
        companion_dir=args.root / "data/processed/step2_companion",
        out_dir=args.root / "data/processed/step3_assembled",
    )
    run_merge_and_harmonize(
        root=args.root,
        assembled_dir=assembled_dir,
        out_dir=args.root / "data/processed/step3_prepared",
        cfg=cfg,
    )


if __name__ == "__main__":
    main()
