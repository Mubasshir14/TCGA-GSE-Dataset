# Colorectal Cancer (CRC) Multi-Omics Dataset Collection, Curation & Harmonization Pipeline

This directory consolidates the complete data engineering workflow for our Colorectal Cancer (CRC) multi-omics study—spanning remote dataset and prior acquisition, duplicate/clinical auditing, specimen exclusion, multi-cohort merging, zero-leakage splitting, and four-omics preprocessing—into three modular, reproducible Python scripts.

---

## Pipeline Overview

| Order | Script | Lines | Size | Core Responsibility |
|---:|:---|---:|---:|:---|
| **1** | [`step1_collect_datasets_and_priors.py`](step1_collect_datasets_and_priors.py) | `948` | `45,242` bytes | Remote GDC/GEO acquisition, SHA-256/MD5 receipts, biological priors |
| **2** | [`step2_screen_curate_and_ingest.py`](step2_screen_curate_and_ingest.py) | `402` | `21,397` bytes | Overlap/duplicate screening, specimen curation, probe collapse & assay ingestion |
| **3** | [`step3_merge_and_preprocess.py`](step3_merge_and_preprocess.py) | `295` | `14,414` bytes | 12-cohort assembly, zero-leakage 3-way splits, Fit-only MAD/IQR harmonization |

---

## 1. [`step1_collect_datasets_and_priors.py`](step1_collect_datasets_and_priors.py)
**Remote Dataset Collection, Checksum Verification & Biological Prior Builder (`948` lines | `45,242` bytes):**

* **Integrity & Atomic Transfer Utilities:**
  * `sha256_file()`, `atomic_write_json()`, and `seed_all()` enforce deterministic seeding and crash-safe `.part` atomic file writes.
  * `download_with_receipt()` and `_download_geo_ranges()` implement resumable `8 MB` HTTP byte-range transfers (`If-Range` guarded), MD5/byte-length checks, complete gzip CRC/trailer verification, and provenance tracking via `.receipt.json` files.
* **NCI Genomic Data Commons (`TCGA-COAD` & `TCGA-READ`):**
  * `acquire_gdc_inventory()`: executes paginated queries against `https://api.gdc.cancer.gov/files` and `/cases` across open-access assays and clinical follow-ups.
  * `select_primary_tumor_aliquots()`: filters strictly to unambiguous primary tumor barcodes (`TCGA-XX-XXXX-01[A-Z]*`) using deterministic aliquot tie-breaking, emitting `selection_ledger.tsv` and `selected_files.tsv`.
  * `batch_download_gdc_payloads()`: streams compressed payloads via `https://api.gdc.cancer.gov/data` and validates every extracted file against GDC manifest MD5 checksums and byte sizes.
* **NCBI GEO & Microarray Platforms:**
  * `acquire_geo_series()`: retrieves brief SOFT metadata (`acc.cgi`), scrapes `/matrix/` and `/suppl/` indexes on `ftp.ncbi.nlm.nih.gov`, downloads gzipped `series_matrix` files, and audits matrix alignment and finite ranges via `inspect_geo_matrix()`.
  * `acquire_geo_platforms()`: downloads full GPL annotation tables for `GPL570`, `GPL16070`, `GPL23985`, and `GPL13497` (`platform_annotation.tsv`).
* **Biological Priors (`build_all_biological_priors()`):**
  * `resolve_hgnc_symbols_and_probes()`: resolves microarray probes strictly against the frozen HGNC complete symbol table (`probe_to_hgnc.tsv`) and audits Discovery-GEO common approved genes without touching External cohorts.
  * Freezes Zhou et al. (2017) (`HM450.hg38.mask.tsv.gz`) + Chen et al. (2013) cross-reactive/polymorphic 450K CpG masks (`problematic_cpgs.txt`) and the `GPL13534` promoter map (`methylation_annotation.tsv`).
  * Builds UCSC GoldenPath `GRCh38` 1-based closed gene intervals (`gene_intervals_grch38.tsv`) and `hg19` CIT-CGH BAC clone mappings (`GPL16070_probe_to_hgnc.tsv`).
  * Compiles `miRBase` mature MIMATs + `miRTarBase` targets (`mirna_targets.tsv`), `Enrichr` pathway libraries (`go.gmt`, `kegg.gmt`, `reactome.gmt`), high-confidence `STRING v12` interactions (`combined_score >= 0.70`, `ppi.tsv`), the `LM22` leukocyte matrix (`immune_signature.tsv`), and `DepMap` CRC CRISPR cell-line dependencies (`cell_models.tsv`, `dependency.csv`).
  * Cryptographically locks all reference artifacts with SHA-256 digests in `config/resources.tsv`.

**CLI Usage:**
```bash
python step1_collect_datasets_and_priors.py --root "F:/Multi-Omics  Research/CRC-SSL" --stage all
# Individual stages: --stage {geo, gdc, gdc-download, platforms, priors, all}
```

---

## 2. [`step2_screen_curate_and_ingest.py`](step2_screen_curate_and_ingest.py)
**Specimen Screening, Duplicate Audits, Clinical Curation & Assay Ingestion (`402` lines | `21,397` bytes):**

* **Cross-Cohort Overlap & Technical Duplicate Screening:**
  * `screen_metadata_overlaps()`: flags shared canonical sample titles across GEO cohorts (`overlap_evidence.json`).
  * `screen_expression_duplicates()`: computes L2-normalized Spearman rank expression fingerprints across `5,000` deterministically hashed `GPL570` probes, flagging candidate technical duplicate array pairs at $\rho \ge 0.995$ (`expression_duplicate_screen.json`).
* **Specimen Curation & Clinical Validation:**
  * `build_curated_manifests()`: generates `sample_manifest.tsv` (explicitly excluding normal mucosa controls in `GSE87211`/`GSE33113` and regional tumor subsamples in `GSE143985`) and pairs `GSE40966` CIT-CGH arrays 1:1 with matched `GSE39582` primary tumors (`companion_samples.tsv`).
  * `validate_sample_manifest()`: enforces unique `patient_id` assignments, `sample_type == "tumor"` eligibility, and zero patient leakage across discovery and external cohorts.
  * `validate_clinical_endpoints()`: standardizes survival follow-up strictly to positive days ($t > 0$) and binary event indicators (`0` = censored, `1` = event).
* **Assay Ingestion & Deterministic Aggregation:**
  * `ingest_geo_mrna()`: applies cohort-specific `identity` or $\log_2(x + 1)$ intensity scaling followed by outcome-independent **probe-to-HGNC median collapse** (`<cohort>.mrna.parquet`).
  * `ingest_tcga_four_omics()`: ingests `STAR - Counts` mRNA (`tpm_unstranded` + $\log_2(1 + 10^6 \cdot c / \sum c)$), `BCGSC` non-cross-mapped mature `MIMAT` miRNAs (`cross-mapped == 'N'`, deduplicated over isoform coordinates), promoter 450K beta values (`TSS200`/`TSS1500` after removing masked CpGs), and `DNAcopy` segments mapped onto `GRCh38` gene spans requiring $\ge 80\%$ segment overlap weighting.
  * `ingest_companion_cgh()`: ingests `GSE40966` CIT-CGH arrays under verified `log2_copy_ratio` scale contracts (`cnv.parquet`).

**CLI Usage:**
```bash
python step2_screen_curate_and_ingest.py --root "F:/Multi-Omics  Research/CRC-SSL" --stage all
# Individual stages: --stage {screen, manifests, ingest, all}
```

---

## 3. [`step3_merge_and_preprocess.py`](step3_merge_and_preprocess.py)
**Multi-Cohort Merging, Zero-Leakage Splitting & Four-Omics Harmonization (`295` lines | `14,414` bytes):**

* **Multi-Cohort Assembly (`assemble_multi_omics_cohorts()`):**
  * Merges curated clinical metadata and `mRNA` matrices across all Discovery and External cohorts (enforcing strict `patient_id` uniqueness), joins TCGA `DNAcopy` CNV with matched `GSE40966` CIT-CGH profiles, preserves TCGA `miRNA` and promoter `methylation`, and writes boolean modality-availability indicators (`availability.tsv`) guaranteeing `100%` observed RNA coverage.
* **Zero-Leakage 3-Way Stratified Splitting (`create_zero_leakage_splits()`):**
  * Partitions Discovery cohorts *prior to* feature filtering or scaling into **Training-Fit (`64%`)**, **Inner Validation (`16%`)**, and **Held-Out Outer Test (`20%`)** subsets stratified exclusively by source cohort and modality-availability pattern (never peeking at survival outcomes), while keeping all External Validation cohorts isolated (`splits.tsv`).
* **Fit-Only Harmonization (`MultiOmicsPreprocessor` & `run_merge_and_harmonize()`):**
  * **mRNA Normalization:** applies within-sample rank normalization across the fit-eligible gene universe:
    $$\widetilde{x}_{ig} = \frac{\operatorname{rank}(x_{ig})}{G_i}$$
  * **DNA Methylation Logit Transform:** clips $\beta \in [10^{-6}, 1 - 10^{-6}]$ and computes M-values:
    $$M_{ij} = \log_2\left[\frac{\beta_{ij}}{1 - \beta_{ij}}\right]$$
  * **Fit-Only Feature Selection & Robust Scaling:** selects top-variable features strictly on **Training-Fit (`split == "fit"`)** samples via Median Absolute Deviation (MAD) and computes Fit medians and interquartile ranges (`IQR = Q75 - Q25`) to scale `fit`, `validation`, `test`, and `external` cohorts without re-estimation (enforcing the `min_external_feature_coverage >= 90%` gate).
  * **Outputs:** persists normalized matrices and observation masks in `tensors.npz`, frozen transformers in `preprocessors.pkl`, selected feature lists (`*.features.tsv`), external feature coverage audits (`coverage.json`), and post-harmonization PCA coordinates (`mrna_batch_pca_qc.tsv`).

**CLI Usage:**
```bash
python step3_merge_and_preprocess.py --root "F:/Multi-Omics  Research/CRC-SSL"
```
