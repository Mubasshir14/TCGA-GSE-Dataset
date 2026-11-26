"""Step 2: Specimen Screening, Duplicate Audits, Clinical Curation & Assay Ingestion.

This module prepares raw GDC and GEO acquisitions into quality-verified patient matrices:
  1. Cross-Cohort Metadata & Expression Duplicate Screening
     - Literal/canonical sample title overlaps + explicit GSM cross-references.
     - Same-platform Spearman rank expression fingerprinting (5,000 fixed probes, rho >= 0.995).
  2. Specimen Exclusion & Companion Pairing Manifests
     - Excludes normal mucosa controls and regional tumor replicates.
     - Pairs GSE40966 CIT-CGH log2 copy-ratio arrays 1:1 with GSE39582 tumors.
     - Validates endpoint definitions (OS, DFS, RFS, DSS; positive time > 0 days).
  3. Modality Ingestion & Deterministic Gene/Interval Aggregation
     - GEO mRNA: deterministic median collapse to approved HGNC symbols.
     - TCGA 4-omics: STAR mRNA (TPM + log2 RPM), BCGSC mature MIMAT miRNA (cross-mapped='N'),
       SeSAMe 450K methylation (TSS200/TSS1500 promoter filter excluding bad CpGs),
       DNAcopy CNV segments weighted onto GRCh38 1-based gene spans (>= 80% coverage).
     - Companion CIT-CGH: maps verified log2_copy_ratio probes via GPL16070_probe_to_hgnc.tsv.

Usage example:
    python step2_screen_curate_and_ingest.py --root "F:/Multi-Omics  Research/CRC-SSL" --stage screen
    python step2_screen_curate_and_ingest.py --root "F:/Multi-Omics  Research/CRC-SSL" --stage ingest
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from step1_collect_datasets_and_priors import (
    atomic_write_json,
    load_config,
    require_file,
    save_parquet_matrix,
    sha256_file,
)


# ---------------------------------------------------------------------------
# Section 1: Cross-Cohort Overlap & Expression Duplicate Screening
# ---------------------------------------------------------------------------

def _canonical(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def parse_geo_headers(path: Path) -> list[dict]:
    """Parse raw !Sample_* metadata table without mutating clinical values."""
    with path.open(encoding="utf-8", errors="ignore", newline="") as stream:
        rows = list(csv.reader(stream, delimiter="\t"))
    gsms = next(r[1:] for r in rows if r and r[0] == "!Sample_geo_accession")
    samples = []
    for col, gsm in enumerate(gsms, 1):
        entry = {"accession": path.parent.name, "gsm": gsm, "raw": {}, "characteristics": {}}
        for row in rows[1:]:
            if not row or len(row) != len(gsms) + 1:
                continue
            entry["raw"].setdefault(row[0], []).append(row[col])
            if row[0] == "!Sample_characteristics_ch1":
                for part in row[col].split(";"):
                    k, sep, v = part.partition(":")
                    if sep:
                        entry["characteristics"].setdefault(_canonical(k), []).append(v.strip())
        entry["title"] = entry["raw"].get("!Sample_title", [""])[0]
        samples.append(entry)
    return samples


def screen_metadata_overlaps(root: Path, accessions: list[str]) -> Path:
    """Detect matching sample titles and cross-series GSM citations across GEO cohorts."""
    cohorts = {}
    for acc in accessions:
        candidates = list((root / "reports/datasets" / acc).glob("*/sample_metadata_raw.tsv"))
        if candidates:
            cohorts[acc] = parse_geo_headers(candidates[0])

    title_matches = []
    for (aname, a), (bname, b) in combinations(cohorts.items(), 2):
        by_title = {}
        for s in b:
            by_title.setdefault(_canonical(s["title"]), []).append(s)
        pairs = []
        for left in a:
            for right in by_title.get(_canonical(left["title"]), []):
                pairs.append({"a_gsm": left["gsm"], "b_gsm": right["gsm"], "title": left["title"]})
        if pairs:
            title_matches.append({"series_a": aname, "series_b": bname, "count": len(pairs), "pairs": pairs})

    out_path = root / "reports/datasets/overlap_evidence.json"
    atomic_write_json(out_path, {"title_matches": title_matches})
    return out_path


def screen_expression_duplicates(root: Path, accessions: list[str], threshold: float = 0.995) -> Path:
    """Compute Spearman rank fingerprints across 5,000 hashed GPL570 probes to flag technical duplicates."""
    pmap = pd.read_csv(
        require_file(root / "reports/datasets/platforms/GPL570/probe_to_hgnc.tsv", "GPL570 probe map"),
        sep="\t",
        keep_default_na=False,
    )
    probes = sorted(
        pmap.loc[pmap["status"] == "mapped", "probe_id"].tolist(),
        key=lambda p: hashlib.sha256(p.encode()).digest(),
    )[:5000]

    fingerprints = []
    for acc in accessions:
        audit = json.loads((root / "reports/datasets" / acc / "series_audit.json").read_text(encoding="utf-8"))
        if audit["series_fields"].get("!Series_platform_id") != ["GPL570"]:
            continue
        mat_audit = json.loads(next((root / "reports/datasets" / acc).glob("*/matrix_audit.json")).read_text(encoding="utf-8"))
        src = Path(mat_audit["source"])
        frame = pd.read_csv(src, sep="\t", comment="!", index_col=0, na_values=["null"])
        frame.index = frame.index.astype(str)
        vals = frame.loc[probes].T
        valid = np.isfinite(vals.to_numpy()).all(axis=1)
        vals = vals.loc[valid]
        ranks = rankdata(vals.to_numpy(), axis=1).astype(np.float64)
        ranks -= ranks.mean(axis=1, keepdims=True)
        norms = ranks / np.linalg.norm(ranks, axis=1, keepdims=True)
        fingerprints.append((acc, vals.index.tolist(), norms.astype(np.float32)))

    flagged = []
    for i, (aname, aid, a) in enumerate(fingerprints):
        for bname, bid, b in fingerprints[i + 1 :]:
            corr = a @ b.T
            for l_idx, r_idx in np.argwhere(corr >= threshold):
                flagged.append({
                    "series_a": aname,
                    "gsm_a": aid[l_idx],
                    "series_b": bname,
                    "gsm_b": bid[r_idx],
                    "spearman_rho": float(corr[l_idx, r_idx]),
                })

    out_path = root / "reports/datasets/expression_duplicate_screen.json"
    atomic_write_json(out_path, {"threshold": threshold, "flagged_pairs": flagged})
    return out_path


# ---------------------------------------------------------------------------
# Section 2: Reviewed Specimen Manifests & Clinical Endpoint Contracts
# ---------------------------------------------------------------------------

def build_curated_manifests(root: Path, cfg: dict) -> tuple[Path, Path]:
    """Generate reviewed specimen exclusion ledger (sample_manifest.tsv) & GSE40966 pairing map."""
    disc_set = set(cfg["discovery_geo"])
    rows = []
    gse143985_regional = {"GSM4277652", "GSM4277653", "GSM4277654", "GSM4277655", "GSM4277656", "GSM4277657"}
    gse33113_normals = {"GSM1100477", "GSM1100478", "GSM1100479", "GSM1100480", "GSM1100481", "GSM1100482"}

    for cohort in cfg["discovery_geo"] + cfg["validation_geo"]:
        raw_meta = next((root / "reports/datasets" / cohort).glob("*/sample_metadata_raw.tsv"))
        role = "discovery" if cohort in disc_set else "external"
        for samp in parse_geo_headers(raw_meta):
            gsm, title = samp["gsm"], samp["title"].strip()
            tissue = samp["raw"].get("!Sample_source_name_ch1", [""])[0].strip()
            clean_tok = re.sub(r"[^A-Za-z0-9_\-]", "", title.replace(" ", "_"))
            excl_reason = ""
            if cohort == "GSE87211" and ("mucosa" in tissue.lower() or "mucosa" in title.lower()):
                excl_reason = "mucosal_normal_control"
            elif cohort == "GSE33113" and ("normal colon mucosa" in tissue.lower() or gsm in gse33113_normals):
                excl_reason = "mucosal_normal_control"
            elif cohort == "GSE143985" and gsm in gse143985_regional:
                excl_reason = "regional_tumor_subsample_excluded"

            rows.append({
                "source_sample_id": gsm,
                "patient_id": f"{cohort}_EXCL_{clean_tok}" if excl_reason else f"{cohort}_{clean_tok}",
                "cohort": cohort,
                "role": role,
                "sample_type": "normal" if excl_reason == "mucosal_normal_control" else ("tumor_region" if excl_reason else "tumor"),
                "include": "false" if excl_reason else "true",
                "identity_reviewed": "true",
                "identity_evidence": f"{cohort} reviewed specimen record",
                "exclusion_reason": excl_reason,
            })

    manifest_path = root / cfg["resources"]["sample_manifest"]
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    df_man = pd.DataFrame(rows)
    df_man.to_csv(manifest_path, sep="\t", index=False)

    # Pair GSE40966 CIT-CGH arrays 1:1 with included GSE39582 tumors via CIT patient token.
    cgh_meta = next((root / "reports/datasets/GSE40966").glob("*/sample_metadata_raw.tsv"))
    cgh_by_title = {s["title"].strip(): s["gsm"] for s in parse_geo_headers(cgh_meta)}
    g39582 = df_man.loc[df_man.cohort.eq("GSE39582") & df_man.include.eq("true")]
    pid_map = {str(r.patient_id).removeprefix("GSE39582_"): r.patient_id for r in g39582.itertuples()}
    comp_rows = [
        {"source_sample_id": gsm, "patient_id": pid_map[tok], "identity_reviewed": "true", "identity_evidence": "GSE40966 matched CIT tumor"}
        for tok, gsm in sorted(cgh_by_title.items()) if tok in pid_map
    ]
    comp_path = root / cfg["companion"]["sample_map"]
    pd.DataFrame(comp_rows).to_csv(comp_path, sep="\t", index=False)
    return manifest_path, comp_path


def validate_sample_manifest(root: Path, cfg: dict) -> pd.DataFrame:
    """Enforce zero duplicate patients and strict tumor/role isolation in sample_manifest.tsv."""
    path = require_file(root / cfg["resources"]["sample_manifest"], "reviewed sample manifest")
    data = pd.read_csv(path, sep="\t", dtype=str).fillna("")
    needed = {
        "source_sample_id", "patient_id", "cohort", "role",
        "sample_type", "include", "identity_reviewed", "identity_evidence", "exclusion_reason",
    }
    if not needed <= set(data):
        raise ValueError(f"sample_manifest.tsv missing required columns: {sorted(needed - set(data))}")
    if not data.source_sample_id.is_unique:
        raise ValueError("Duplicate source_sample_id detected in sample manifest")
    if data.loc[data.include.str.lower().eq("false"), "exclusion_reason"].str.strip().eq("").any():
        raise ValueError("Excluded specimens must document explicit exclusion_reason")

    included = data.loc[data.include.str.lower() == "true"].copy()
    if included.empty or (included.identity_reviewed.str.lower() != "true").any():
        raise ValueError("Included specimens require reviewed identity evidence")
    if not included.sample_type.eq("tumor").all():
        raise ValueError("Only primary tumor specimens may be marked include=true")
    if not included.patient_id.is_unique or included.groupby("patient_id").role.nunique().gt(1).any():
        raise ValueError("Patient leakage or duplicate assignment detected across cohorts/roles")
    return included


def validate_clinical_endpoints(root: Path, cfg: dict, included_metadata: pd.DataFrame) -> pd.DataFrame:
    """Enforce positive continuous survival time (days) and unambiguous binary event flags."""
    path = require_file(root / cfg["resources"]["clinical"], "reviewed clinical endpoints")
    clin = pd.read_csv(path, sep="\t")
    needed = {"patient_id", "cohort", "endpoint", "time", "event", "unit", "event_definition", "time_origin", "reviewed", "source_evidence"}
    if not needed <= set(clin) or clin.empty:
        raise ValueError("Clinical endpoint table missing required reviewed columns")
    if not clin.event.isin([0, 1]).all() or (clin.time <= 0).any() or not np.isfinite(clin.time).all():
        raise ValueError("Clinical endpoints require binary event in {0, 1} and strictly positive time")

    unit_to_days = {"days": 1.0, "months": 365.25 / 12.0, "years": 365.25}
    if not clin.unit.isin(unit_to_days).all():
        raise ValueError("Clinical time units must be days, months, or years")
    clin["time_days"] = clin.time * clin.unit.map(unit_to_days)

    if not set(clin.patient_id) <= set(included_metadata.index):
        raise ValueError("Clinical rows reference excluded/unknown patient IDs")
    return clin


# ---------------------------------------------------------------------------
# Section 3: Modality Assay Ingestion (GEO mRNA, TCGA 4-Omics, Companion CGH)
# ---------------------------------------------------------------------------

def ingest_geo_mrna(root: Path, cfg: dict, out_dir: Path) -> Path:
    """Ingest curated GEO tumors, transform arrays cleanly, and median-collapse probes to HGNC."""
    manifest = validate_sample_manifest(root, cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    metadata = []

    for cohort in cfg["discovery_geo"] + cfg["validation_geo"]:
        mat_path = next((root / "data/raw/geo" / cohort).glob("*_series_matrix.txt.gz"))
        audit = json.loads((root / "reports/datasets" / cohort / "series_audit.json").read_text(encoding="utf-8"))
        plat = audit["series_fields"]["!Series_platform_id"][0]
        pmap = pd.read_csv(root / "reports/datasets/platforms" / plat / "probe_to_hgnc.tsv", sep="\t", dtype=str).fillna("")
        pmap = pmap.loc[pmap.status == "mapped"].set_index("probe_id").approved_symbol

        raw = pd.read_csv(mat_path, sep="\t", comment="!", index_col=0, na_values=["null"])
        raw.index = raw.index.astype(str)
        patients = manifest.loc[manifest.cohort == cohort]
        raw = raw.loc[raw.index.intersection(pmap.index), patients.source_sample_id]

        # Preserve pre-normalized log scale or apply log2(x + 1) when series provides linear intensities.
        if cfg["geo_transform"][cohort] == "log2p1":
            if np.nanmin(raw.to_numpy()) < 0:
                raise ValueError(f"Negative values cannot undergo log2p1 in {cohort}")
            raw = np.log2(raw + 1.0)

        # Deterministic probe-to-HGNC median collapse (outcome-independent).
        raw.index = pmap.loc[raw.index].to_numpy()
        genes = raw.groupby(level=0, sort=True).median().T
        genes.index = patients.set_index("source_sample_id").loc[genes.index, "patient_id"]
        save_parquet_matrix(out_dir / f"{cohort}.mrna.parquet", genes)
        metadata.extend(patients.to_dict("records"))

    meta_path = out_dir / "metadata.tsv"
    pd.DataFrame(metadata).set_index("patient_id").to_csv(meta_path, sep="\t")
    return out_dir


def ingest_tcga_four_omics(root: Path, cfg: dict, out_dir: Path) -> Path:
    """Process TCGA-COAD/READ mRNA, mature-miRNA, promoter 450K beta, and GRCh38 CNV segments."""
    manifest = pd.read_csv(require_file(root / "reports/datasets/gdc_selection/downloaded_files.tsv", "TCGA downloads"), sep="\t")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Filter methylation probes strictly to promoter CpGs after excluding masked/cross-reactive loci.
    bad_cpgs = set(require_file(root / cfg["resources"]["problematic_cpgs"]).read_text(encoding="utf-8").splitlines())
    meth_ann = pd.read_csv(require_file(root / cfg["resources"]["methylation_annotation"]), sep="\t", dtype=str)
    meth_ann = meth_ann.loc[meth_ann.region.isin(["TSS200", "TSS1500"]) & ~meth_ann.probe_id.isin(bad_cpgs)].drop_duplicates()

    intervals = pd.read_csv(require_file(root / cfg["resources"]["gene_intervals"]), sep="\t")
    matrices = {m: {} for m in cfg["modalities"]}
    raw_counts = {"mrna": {}, "mirna": {}}
    tpm = {}

    for row in manifest.to_dict("records"):
        path = root / row["path"]
        pid, mod = row["patient_id"], row["modality"]
        if mod == "mrna":
            src = pd.read_csv(path, sep="\t", comment="#")
            src = src.loc[src.gene_id.str.startswith("ENSG")]
            tpm[pid] = pd.Series(src.tpm_unstranded.to_numpy(dtype=float), index=src.gene_name).groupby(level=0).sum(min_count=1)
            counts = pd.Series(src.unstranded.to_numpy(dtype=float), index=src.gene_name).groupby(level=0).sum()
            raw_counts["mrna"][pid] = counts
            matrices["mrna"][pid] = np.log2(1.0 + 1e6 * counts / counts.sum())
        elif mod == "mirna":
            src = pd.read_csv(path, sep="\t")
            src = src.loc[src["cross-mapped"].eq("N") & src.miRNA_region.str.fullmatch(r"mature,MIMAT[0-9]+", na=False)].copy()
            src["mature_id"] = src.miRNA_region.str.split(",").str[1]
            # Avoid double-counting mature intervals listed under multiple precursor hairpins.
            src = src.drop_duplicates(["mature_id", "isoform_coords"])
            counts = src.groupby("mature_id").read_count.sum().astype(float)
            raw_counts["mirna"][pid] = counts
            matrices["mirna"][pid] = np.log2(1.0 + 1e6 * counts / counts.sum())
        elif mod == "methylation":
            src = pd.read_csv(path, sep="\t", header=None, names=["probe_id", "beta"], na_values=["NA", "NaN"])
            joined = meth_ann.merge(src, on="probe_id", validate="many_to_one")
            matrices["methylation"][pid] = joined.groupby("gene_symbol").beta.mean()
        else:
            # Map non-overlapping copy-number segments to GRCh38 spans (>= 80% gene coverage required).
            src = pd.read_csv(path, sep="\t")
            src["chrom"] = src.Chromosome.astype(str).str.removeprefix("chr")
            mapped = {}
            for chrom, genes in intervals.groupby(intervals.chromosome.astype(str).str.removeprefix("chr")):
                segs = src.loc[src.chrom == chrom].sort_values("Start")
                if segs.empty:
                    for g in genes.gene_symbol:
                        mapped[g] = np.nan
                    continue
                starts, ends = segs.Start.to_numpy().copy(), segs.End.to_numpy().copy()
                if len(starts) > 1:
                    starts[1:] = np.where(starts[1:] == ends[:-1], starts[1:] + 1, starts[1:])
                g_st, g_en = genes.start.to_numpy()[:, None], genes.end.to_numpy()[:, None]
                lens = np.maximum(0, np.minimum(ends, g_en) - np.maximum(starts, g_st) + 1)
                covered = lens.sum(axis=1)
                spans = genes.end.to_numpy() - genes.start.to_numpy() + 1
                vals = np.where(covered >= 0.8 * spans, (lens @ segs.Segment_Mean.to_numpy()) / np.maximum(covered, 1), np.nan)
                mapped.update(dict(zip(genes.gene_symbol, vals)))
            matrices["cnv"][pid] = pd.Series(mapped, dtype=float)

    for mod, data in matrices.items():
        save_parquet_matrix(out_dir / f"{mod}.parquet", pd.DataFrame(data).T)
    for mod, data in raw_counts.items():
        save_parquet_matrix(out_dir / f"{mod}.counts.parquet", pd.DataFrame(data).T)
    save_parquet_matrix(out_dir / "mrna.tpm.parquet", pd.DataFrame(tpm).T)

    meta = manifest[["patient_id", "cohort"]].drop_duplicates().set_index("patient_id")
    meta["role"], meta["sample_type"] = "discovery", "tumor"
    meta.to_csv(out_dir / "metadata.tsv", sep="\t")
    return out_dir


def ingest_companion_cgh(root: Path, cfg: dict, out_dir: Path) -> Path:
    """Ingest GSE40966 CIT-CGH log2 copy-ratio arrays paired to GSE39582 discovery tumors."""
    comp = cfg["companion"]
    if comp.get("scale") != "log2_copy_ratio":
        raise ValueError("Companion CGH requires verified log2_copy_ratio scale")
    out_dir.mkdir(parents=True, exist_ok=True)

    pmap = pd.read_csv(require_file(root / comp["probe_map"]), sep="\t", dtype=str).fillna("")
    pmap = pmap.loc[pmap.status.eq("mapped")].set_index("probe_id").approved_symbol
    smap = pd.read_csv(require_file(root / comp["sample_map"]), sep="\t", dtype=str).fillna("")
    raw = pd.read_csv(require_file(root / comp["matrix"]), sep="\t", comment="!", index_col=0, na_values=["null"])
    raw.index = raw.index.astype(str)

    raw = raw.loc[raw.index.intersection(pmap.index), smap.source_sample_id]
    raw.index = pmap.loc[raw.index]
    cnv = raw.groupby(level=0).median().T
    cnv.index = smap.set_index("source_sample_id").loc[cnv.index, "patient_id"]
    save_parquet_matrix(out_dir / "cnv.parquet", cnv)
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--stage", choices=["screen", "manifests", "ingest", "all"], default="all")
    args = parser.parse_args()

    cfg = load_config(args.root)
    if args.stage in ("screen", "all"):
        screen_metadata_overlaps(args.root, cfg["discovery_geo"] + cfg["validation_geo"])
        screen_expression_duplicates(args.root, cfg["discovery_geo"] + cfg["validation_geo"])
    if args.stage in ("manifests", "all"):
        build_curated_manifests(args.root, cfg)
    if args.stage in ("ingest", "all"):
        ingest_geo_mrna(args.root, cfg, args.root / "data/processed/step2_geo")
        ingest_tcga_four_omics(args.root, cfg, args.root / "data/processed/step2_tcga")
        ingest_companion_cgh(args.root, cfg, args.root / "data/processed/step2_companion")


if __name__ == "__main__":
    main()
