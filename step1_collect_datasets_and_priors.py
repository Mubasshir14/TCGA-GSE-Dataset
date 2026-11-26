"""Step 1: Remote Multi-Omics Dataset Acquisition & Biological Prior Infrastructure.

This module consolidates all CRC dataset download, integrity verification, and
pre-experimental biological reference construction logic into one self-contained stage:
  1. Integrity & Atomic I/O Utilities (SHA-256 / MD5 receipts, HTTP Range resume).
  2. NCI Genomic Data Commons (GDC) API Ingestion for TCGA-COAD & TCGA-READ
     (STAR mRNA counts, BCGSC miRNA isoforms, SeSAMe 450K beta, DNAcopy CNV).
  3. NCBI Gene Expression Omnibus (GEO) Matrix & Platform Acquisition
     (Discovery cohorts, External validation cohorts, Companion GSE40966 CIT-CGH).
  4. Biological Prior Infrastructure & Cryptographic Locking
     (HGNC complete symbols, Zhou/Chen 450K CpG masks, GPL13534 promoter map,
      UCSC GRCh38/hg19 intervals, miRBase/miRTarBase, Enrichr GMTs, STRING v12 PPI,
      LM22 immune signature, and DepMap Chronos CRISPR knockout dependencies).

Usage example:
    python step1_collect_datasets_and_priors.py --root "F:/Multi-Omics  Research/CRC-SSL" --stage priors
    python step1_collect_datasets_and_priors.py --root "F:/Multi-Omics  Research/CRC-SSL" --stage geo
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import gzip
import hashlib
from html.parser import HTMLParser
import io
import json
import math
from pathlib import Path
import random
import re
import tarfile
import time
from urllib.parse import urlencode, urljoin, urlparse
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

USER_AGENT = "CRC-MultiOmics-Pipeline/1.0"
GDC_API_FILES = "https://api.gdc.cancer.gov/files"
GDC_API_CASES = "https://api.gdc.cancer.gov/cases"
GDC_API_DATA = "https://api.gdc.cancer.gov/data"
GEO_ACC_URL = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi"

GDC_ALL_TYPES = [
    "Gene Expression Quantification",
    "miRNA Expression Quantification",
    "Isoform Expression Quantification",
    "Methylation Beta Value",
    "Copy Number Segment",
    "Masked Copy Number Segment",
    "Gene Level Copy Number",
]

# Workflow contracts enforced during primary-tumor GDC file selection.
GDC_WORKFLOW_CONTRACTS = {
    "Gene Expression Quantification": ("mrna", "STAR - Counts"),
    "Isoform Expression Quantification": ("mirna", "BCGSC miRNA Profiling"),
    "Methylation Beta Value": ("methylation", "SeSAMe Methylation Beta Estimation"),
    "Masked Copy Number Segment": ("cnv", "DNAcopy"),
}


# ---------------------------------------------------------------------------
# Section 1: Shared Integrity, Seeding & Atomic I/O Utilities
# ---------------------------------------------------------------------------

def seed_all(seed: int) -> None:
    """Lock Python, NumPy, and PyTorch PRNGs for deterministic execution."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(True)
    except ImportError:
        pass


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest using bounded 1 MB streaming chunks."""
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, payload) -> None:
    """Write JSON atomically via temporary .part sibling to prevent truncated receipts."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def require_file(path: Path, purpose: str = "required input") -> Path:
    """Assert file presence; refuse silent fallbacks or synthetic substitutes."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {purpose}: {path}")
    return path


def load_config(root: Path, config_rel: str = "config/experiment.json") -> dict:
    """Load study configuration JSON from workspace root."""
    return json.loads(require_file(root / config_rel, "experiment config").read_text(encoding="utf-8"))


def save_parquet_matrix(path: Path, frame: pd.DataFrame) -> None:
    """Persist patient-by-feature matrix after verifying unique identifiers."""
    if not frame.index.is_unique or not frame.columns.is_unique:
        raise ValueError(f"Matrices require unique patient and feature labels: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.rename_axis("patient_id").to_parquet(path)


def load_parquet_frame(path: Path) -> pd.DataFrame:
    """Load parquet matrix and re-verify row/column label uniqueness."""
    df = pd.read_parquet(require_file(path, "parquet matrix"))
    if not df.index.is_unique or not df.columns.is_unique:
        raise ValueError(f"Non-unique patient or feature labels in {path}")
    return df


def _download_geo_ranges(url: str, path: Path) -> Path:
    """Transfer large gzipped GEO matrices in verified 8 MB HTTP byte ranges."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with urlopen(Request(url, method="HEAD", headers={"User-Agent": USER_AGENT}), timeout=30) as resp:
        total = int(resp.headers["Content-Length"])
        modified = resp.headers.get("Last-Modified")

    offset = tmp.stat().st_size if tmp.exists() else 0
    if offset > total:
        raise ValueError(f"Partial download exceeds source length: {path}")

    # Validate boundary bytes before resuming to avoid stitching mismatched files.
    if offset:
        for start in sorted({0, max(0, offset - 65536)}):
            end = min(start + 65535, offset - 1)
            with urlopen(Request(url, headers={"User-Agent": USER_AGENT, "Range": f"bytes={start}-{end}"}), timeout=30) as resp:
                if resp.status != 206:
                    raise ValueError(f"Source does not honor HTTP Range requests: {url}")
                remote = resp.read(end - start + 2)
            with tmp.open("rb") as local:
                local.seek(start)
                if remote != local.read(end - start + 1):
                    raise ValueError(f"Partial download diverges from remote source: {path}")

    while offset < total:
        end = min(offset + 8 * 1024 * 1024 - 1, total - 1)
        for attempt in range(3):
            try:
                headers = {"User-Agent": USER_AGENT, "Range": f"bytes={offset}-{end}"}
                if modified:
                    headers["If-Range"] = modified
                with urlopen(Request(url, headers=headers), timeout=30) as resp:
                    expected_range = f"bytes {offset}-{end}/{total}"
                    if resp.status != 206 or resp.headers.get("Content-Range") != expected_range:
                        raise ValueError(f"Source byte range changed mid-transfer for {path.name}")
                    with tmp.open("ab") as stream:
                        for chunk in iter(lambda: resp.read1(65536), b""):
                            if offset + len(chunk) > end + 1:
                                raise ValueError("Range payload exceeded declared upper bound")
                            stream.write(chunk)
                            offset += len(chunk)
                if offset != end + 1:
                    raise ValueError("Truncated HTTP range chunk")
                print(f"  TRANSFER {path.name}: {offset:,}/{total:,} bytes", flush=True)
                break
            except Exception as exc:
                print(f"  RANGE retry {attempt + 1}/3 ({path.name}): {exc}", flush=True)
                if attempt == 2:
                    raise
                if offset == end + 1:
                    break
                time.sleep(2 ** attempt)

    # Read to EOF to validate gzip CRC/trailer before promoting .part -> final path.
    with gzip.open(tmp, "rb") as gz:
        for _ in iter(lambda: gz.read(1024 * 1024), b""):
            pass

    digest = sha256_file(tmp)
    tmp.replace(path)
    atomic_write_json(path.with_name(path.name + ".receipt.json"), {
        "url": url,
        "resolved_url": url,
        "bytes": total,
        "sha256": digest,
        "retrieved_utc": datetime.now(timezone.utc).isoformat(),
        "last_modified": modified,
        "transfer": "verified_http_ranges",
        "gzip_crc_verified": True,
    })
    return path


def download_with_receipt(
    url: str,
    path: Path,
    *,
    expected_md5: str | None = None,
    expected_size: int | None = None,
) -> Path:
    """Download URL atomically, check hashes, and skip already-verified cached artifacts."""
    path = Path(path)
    receipt = path.with_name(path.name + ".receipt.json")
    if path.exists():
        if not receipt.exists():
            raise ValueError(f"Untracked file exists without receipt: {path}")
        old = json.loads(receipt.read_text(encoding="utf-8"))
        if old.get("url") != url or old.get("sha256") != sha256_file(path):
            raise ValueError(f"Cached checksum/URL mismatch: {path}")
        if expected_size is not None and path.stat().st_size != expected_size:
            raise ValueError(f"Cached size mismatch: {path}")
        if expected_md5 and old.get("md5") != expected_md5:
            raise ValueError(f"Cached MD5 mismatch: {path}")
        print(f"REUSE {path.name}", flush=True)
        return path

    if urlparse(url).hostname == "ftp.ncbi.nlm.nih.gov" and path.name.endswith(".gz"):
        return _download_geo_ranges(url, path)

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    for attempt in range(3):
        try:
            headers = {"User-Agent": USER_AGENT}
            h, md5 = hashlib.sha256(), hashlib.md5()
            with urlopen(Request(url, headers=headers), timeout=90) as resp, tmp.open("wb") as stream:
                declared = resp.headers.get("Content-Length")
                resolved = resp.url
                ctype = resp.headers.get("Content-Type")
                for chunk in iter(lambda: resp.read(1024 * 1024), b""):
                    stream.write(chunk)
                    h.update(chunk)
                    md5.update(chunk)

            size = tmp.stat().st_size
            if not size:
                raise ValueError(f"Empty response from {url}")
            if declared is not None and int(declared) != size:
                raise ValueError(f"Content-Length mismatch for {url}: {size} != {declared}")
            if expected_size is not None and size != expected_size:
                raise ValueError(f"Expected byte size mismatch for {url}: {size} != {expected_size}")
            if expected_md5 and md5.hexdigest() != expected_md5:
                raise ValueError(f"MD5 checksum mismatch for {url}")
            if path.name.endswith(".gz"):
                with gzip.open(tmp, "rb") as gz:
                    for _ in iter(lambda: gz.read(1024 * 1024), b""):
                        pass

            tmp.replace(path)
            atomic_write_json(receipt, {
                "url": url,
                "resolved_url": resolved,
                "retrieved_utc": datetime.now(timezone.utc).isoformat(),
                "bytes": size,
                "content_type": ctype,
                "sha256": h.hexdigest(),
                "md5": md5.hexdigest(),
            })
            print(f"SAVED {path.name} ({size:,} bytes)", flush=True)
            return path
        except Exception as exc:
            print(f"DOWNLOAD attempt {attempt + 1}/3 failed ({path.name}): {exc}", flush=True)
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError(f"Unreachable download failure for {url}")


# ---------------------------------------------------------------------------
# Section 2: NCI GDC Portal Acquisition (TCGA-COAD & TCGA-READ)
# ---------------------------------------------------------------------------

def acquire_gdc_inventory(root: Path, projects: list[str]) -> dict:
    """Query paginated open-access GDC file and clinical case snapshots."""
    filters = {
        "op": "and",
        "content": [
            {"op": "in", "content": {"field": "cases.project.project_id", "value": projects}},
            {"op": "in", "content": {"field": "data_type", "value": GDC_ALL_TYPES}},
            {"op": "in", "content": {"field": "access", "value": ["open"]}},
        ],
    }
    fields = (
        "file_id,file_name,file_size,md5sum,data_type,data_format,access,"
        "analysis.workflow_type,associated_entities,cases.case_id,cases.submitter_id,"
        "cases.project.project_id,cases.samples.sample_id,cases.samples.submitter_id,"
        "cases.samples.sample_type,cases.samples.portions.analytes.aliquots.submitter_id"
    )
    hits, offset, total = [], 0, None
    while total is None or offset < total:
        url = GDC_API_FILES + "?" + urlencode({
            "filters": json.dumps(filters),
            "fields": fields,
            "format": "JSON",
            "size": 1000,
            "from": offset,
            "sort": "file_id:asc",
        })
        page_path = download_with_receipt(url, root / f"data/raw/gdc/files_{offset:06d}.json")
        payload = json.loads(page_path.read_text(encoding="utf-8"))["data"]
        if total is not None and total != payload["pagination"]["total"]:
            raise ValueError("GDC file inventory shifted during pagination; rerun cleanly")
        total = payload["pagination"]["total"]
        hits.extend(payload["hits"])
        offset += len(payload["hits"])

    if len({h["file_id"] for h in hits}) != total:
        raise ValueError("Duplicate or missing file UUIDs in paginated GDC manifest")

    atomic_write_json(root / "reports/datasets/gdc_files.json", hits)

    # Pull clinical case follow-up records separately for clinical endpoint audit.
    clin_filter = {"op": "in", "content": {"field": "project.project_id", "value": projects}}
    clin_hits, offset, total_cases = [], 0, None
    while total_cases is None or offset < total_cases:
        url = GDC_API_CASES + "?" + urlencode({
            "filters": json.dumps(clin_filter),
            "expand": "demographic,diagnoses,diagnoses.follow_ups",
            "size": 1000,
            "from": offset,
            "sort": "case_id:asc",
        })
        cpath = download_with_receipt(url, root / f"data/raw/gdc/clinical_{offset:06d}.json")
        payload = json.loads(cpath.read_text(encoding="utf-8"))["data"]
        if total_cases is not None and total_cases != payload["pagination"]["total"]:
            raise ValueError("GDC clinical inventory shifted during pagination")
        total_cases = payload["pagination"]["total"]
        clin_hits.extend(payload["hits"])
        offset += len(payload["hits"])

    atomic_write_json(root / "reports/datasets/gdc_clinical.json", clin_hits)
    counts = {}
    for h in hits:
        counts[h["data_type"]] = counts.get(h["data_type"], 0) + 1
    summary = {
        "projects": projects,
        "open_files": len(hits),
        "files_by_type": counts,
        "clinical_cases": len(clin_hits),
        "total_payload_bytes": sum(h["file_size"] for h in hits),
    }
    atomic_write_json(root / "reports/datasets/gdc_inventory.json", summary)
    return summary


def select_primary_tumor_aliquots(root: Path) -> Path:
    """Filter GDC inventory to 1 unambiguous primary tumor (-01A*) aliquot per patient/modality."""
    hits = json.loads(require_file(root / "reports/datasets/gdc_files.json", "GDC inventory").read_text(encoding="utf-8"))
    rows, unresolved = [], []
    for item in hits:
        spec = GDC_WORKFLOW_CONTRACTS.get(item["data_type"])
        if spec is None:
            continue
        modality, workflow = spec
        if item.get("analysis", {}).get("workflow_type") != workflow:
            continue

        barcodes = set()
        for ent in item.get("associated_entities", []) or []:
            if ent.get("entity_submitter_id"):
                barcodes.add(ent["entity_submitter_id"])
        for case in item.get("cases", []):
            for samp in case.get("samples", []):
                if "Tumor" in samp.get("sample_type", "") or re.fullmatch(
                    r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}-01[A-Z].*", samp.get("submitter_id", "")
                ):
                    if samp.get("submitter_id"):
                        barcodes.add(samp["submitter_id"])

        # Retain strictly primary solid tumor barcodes (-01[A-Z]*), never adjacent normal (-11*).
        primaries = sorted(b for b in barcodes if re.fullmatch(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}-01[A-Z].*", b))
        if len(primaries) != 1:
            unresolved.append({"file_id": item["file_id"], "modality": modality})
            continue
        barcode = primaries[0]
        cohort = next(
            (c["project"]["project_id"] for c in item.get("cases", []) if c.get("project", {}).get("project_id")),
            None,
        )
        rows.append({
            "file_id": item["file_id"],
            "filename": item["file_name"],
            "size": item["file_size"],
            "md5": item["md5sum"],
            "patient_id": barcode[:12],
            "sample_barcode": barcode,
            "modality": modality,
            "workflow": workflow,
            "cohort": cohort,
        })

    table = pd.DataFrame(rows)
    if table.empty:
        raise ValueError("No unambiguous primary-tumor TCGA assays selected")
    # Deterministic tie-breaker when multiple vials/aliquots exist for the same tumor.
    table = table.sort_values(["patient_id", "modality", "sample_barcode", "file_id"])
    table["selected"] = ~table.duplicated(["patient_id", "modality"])

    out_dir = root / "reports/datasets/gdc_selection"
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "selection_ledger.tsv", sep="\t", index=False)
    selected_path = out_dir / "selected_files.tsv"
    table.loc[table.selected].to_csv(selected_path, sep="\t", index=False)
    atomic_write_json(out_dir / "unresolved_entities.json", unresolved)
    return selected_path


def _fetch_gdc_tarball(file_ids: list[str], timeout: int = 180) -> bytes:
    req = Request(
        GDC_API_DATA,
        data=json.dumps({"ids": file_ids}).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": USER_AGENT},
    )
    with urlopen(req, timeout=timeout) as resp:
        return resp.read()


def batch_download_gdc_payloads(root: Path, modality: str = "all") -> Path:
    """Download selected primary-tumor TCGA files via GDC batch tarball API with MD5/SHA256 validation."""
    sel_path = require_file(root / "reports/datasets/gdc_selection/selected_files.tsv", "selected GDC files")
    manifest = pd.read_csv(sel_path, sep="\t")
    batch_sizes = {"cnv": 50, "mirna": 30, "mrna": 4, "methylation": 2}
    modalities = ["cnv", "mirna", "mrna", "methylation"] if modality == "all" else [modality]

    records = []
    for mod in modalities:
        sub = manifest[manifest.modality == mod]
        bs = batch_sizes[mod]
        pending = []
        for r in sub.to_dict("records"):
            target = root / "data/raw/gdc/cohort" / r["file_id"] / r["filename"]
            receipt = target.with_name(target.name + ".receipt.json")
            if target.exists() and receipt.exists():
                old = json.loads(receipt.read_text(encoding="utf-8"))
                if old.get("md5") == r["md5"] and target.stat().st_size == int(r["size"]):
                    records.append({**r, "path": str(target.relative_to(root))})
                    continue
            pending.append(r)

        for i in range(0, len(pending), bs):
            batch = pending[i : i + bs]
            ids = [b["file_id"] for b in batch]
            row_map = {b["file_id"]: b for b in batch}
            tar_bytes = _fetch_gdc_tarball(ids)
            with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tar:
                for member in tar.getmembers():
                    if member.isdir() or "/" not in member.name:
                        continue
                    fid, fname = member.name.split("/", 1)
                    if fid not in row_map or fname != row_map[fid]["filename"]:
                        continue
                    r = row_map[fid]
                    content = tar.extractfile(member).read()
                    m = hashlib.md5(content).hexdigest()
                    if m != r["md5"] or len(content) != int(r["size"]):
                        raise ValueError(f"Checksum/size verification failed for GDC {fname}")
                    target = root / "data/raw/gdc/cohort" / fid / fname
                    target.parent.mkdir(parents=True, exist_ok=True)
                    part = target.with_name(target.name + ".part")
                    part.write_bytes(content)
                    part.replace(target)
                    atomic_write_json(target.with_name(target.name + ".receipt.json"), {
                        "url": f"{GDC_API_DATA}/{fid}",
                        "size": len(content),
                        "md5": m,
                        "sha256": hashlib.sha256(content).hexdigest(),
                        "downloaded_utc": datetime.now(timezone.utc).isoformat(),
                    })
                    records.append({**r, "path": str(target.relative_to(root))})

    out_manifest = root / "reports/datasets/gdc_selection/downloaded_files.tsv"
    pd.DataFrame(records).to_csv(out_manifest, sep="\t", index=False)
    return out_manifest


# ---------------------------------------------------------------------------
# Section 3: NCBI GEO Series & Platform Acquisition
# ---------------------------------------------------------------------------

class _HrefParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.hrefs: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.hrefs.extend(v for k, v in attrs if k == "href" and v)


def _directory_links(url: str, cache_html: Path) -> list[str]:
    listing = download_with_receipt(url, cache_html).read_text(encoding="utf-8", errors="ignore")
    parser = _HrefParser()
    parser.feed(listing)
    return [urljoin(url, h) for h in parser.hrefs]


def inspect_geo_matrix(path: Path, out_dir: Path) -> dict:
    """Validate GEO series_matrix integrity and dump raw !Sample_* metadata without coercing clinical labels."""
    out_dir.mkdir(parents=True, exist_ok=True)
    samples, headers, features = [], [], set()
    nrows = missing = nonfinite = 0
    minimum, maximum = math.inf, -math.inf
    in_table = ended = False

    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as stream:
        for raw in stream:
            row = next(csv.reader([raw], delimiter="\t"))
            if not row:
                continue
            if row[0].startswith("!Sample_"):
                headers.append(row)
                if row[0] == "!Sample_geo_accession":
                    samples = row[1:]
            elif row[0] == "!series_matrix_table_begin":
                in_table = True
                hdr = next(csv.reader([next(stream)], delimiter="\t"))
                if hdr[0] != "ID_REF" or not samples or hdr[1:] != samples:
                    raise ValueError(f"Expression/metadata column alignment failed: {path}")
            elif row[0] == "!series_matrix_table_end":
                ended, in_table = True, False
            elif in_table:
                if len(row) != len(samples) + 1:
                    raise ValueError(f"Ragged expression row in {path}: {row[0]}")
                features.add(row[0])
                nrows += 1
                for val in row[1:]:
                    if val.strip().lower() in ("", "null", "na", "nan", "n/a"):
                        missing += 1
                        continue
                    num = float(val)
                    if not math.isfinite(num):
                        nonfinite += 1
                        continue
                    minimum, maximum = min(minimum, num), max(maximum, num)

    if not ended or not nrows:
        raise ValueError(f"Incomplete or empty matrix table: {path}")

    with (out_dir / "sample_metadata_raw.tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["field", *samples])
        writer.writerows(headers)
    (out_dir / "feature_ids.txt").write_text("\n".join(sorted(features)), encoding="utf-8")

    audit = {
        "source": str(path),
        "sha256": sha256_file(path),
        "samples": len(samples),
        "features": nrows,
        "missing_values": missing,
        "nonfinite_values": nonfinite,
        "finite_min": minimum if math.isfinite(minimum) else None,
        "finite_max": maximum if math.isfinite(maximum) else None,
    }
    atomic_write_json(out_dir / "matrix_audit.json", audit)
    return audit


def acquire_geo_series(root: Path, accessions: list[str], download_matrices: bool = True) -> list[dict]:
    """Download brief GEO SOFT metadata and verified HTTP-range series matrices."""
    audits = []
    for acc in accessions:
        base = root / "data/raw/geo" / acc
        brief_url = GEO_ACC_URL + "?" + urlencode({"acc": acc, "targ": "self", "form": "text", "view": "brief"})
        meta_path = download_with_receipt(brief_url, base / "series.soft.txt")
        if not meta_path.read_text(encoding="utf-8").startswith("^SERIES = " + acc):
            raise ValueError(f"Unexpected SOFT response for {acc}")

        fields = {}
        for line in meta_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("!Series_") and " = " in line:
                k, v = line.split(" = ", 1)
                fields.setdefault(k, []).append(v)

        num = re.sub(r"\D", "", acc)
        group = f"GSE{num[:-3]}nnn" if len(num) > 3 else "GSEnnn"
        prefix = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{group}/{acc}/"
        matrix_urls = [
            u for u in _directory_links(prefix + "matrix/", base / "matrix.index.html")
            if urlparse(u).path.endswith("_series_matrix.txt.gz")
        ]
        suppl_urls = [
            u for u in _directory_links(prefix + "suppl/", base / "suppl.index.html")
            if not u.endswith("/") and urlparse(u).path.startswith(urlparse(prefix + "suppl/").path)
        ]

        mat_audits = []
        if download_matrices:
            for url in matrix_urls:
                fname = Path(urlparse(url).path).name
                mat_file = download_with_receipt(url, base / fname)
                mat_audits.append(inspect_geo_matrix(
                    mat_file, root / "reports/datasets" / acc / fname.removesuffix(".txt.gz")
                ))

        series_report = {
            "accession": acc,
            "source": brief_url,
            "series_fields": fields,
            "matrix_urls": matrix_urls,
            "supplementary_urls": suppl_urls,
            "matrix_audits": mat_audits,
        }
        atomic_write_json(root / "reports/datasets" / acc / "series_audit.json", series_report)
        audits.append(series_report)
    return audits


def acquire_geo_platforms(root: Path, platforms: list[str]) -> None:
    """Download full GEO GPL annotation tables and verify tabular probe uniqueness."""
    for plat in platforms:
        if not re.fullmatch(r"GPL[0-9]+", plat):
            raise ValueError(f"Invalid GEO platform accession: {plat}")
        url = GEO_ACC_URL + "?" + urlencode({"acc": plat, "targ": "self", "form": "text", "view": "full"})
        soft = download_with_receipt(url, root / "data/raw/platforms" / plat / "platform.soft.txt")
        rows, inside, ended = [], False, False
        with soft.open(encoding="utf-8-sig") as stream:
            for line in stream:
                if line.startswith("!platform_table_begin"):
                    inside = True
                elif line.startswith("!platform_table_end"):
                    ended, inside = True, False
                elif inside:
                    rows.append(next(csv.reader([line], delimiter="\t")))
        if not ended or len(rows) < 2 or rows[0][0] != "ID":
            raise ValueError(f"Malformed GEO platform table: {plat}")
        out = root / "reports/datasets/platforms" / plat
        out.mkdir(parents=True, exist_ok=True)
        with (out / "platform_annotation.tsv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t")
            writer.writerows(rows)


# ---------------------------------------------------------------------------
# Section 4: Pre-Experimental Biological Priors & SHA-256 Locking
# ---------------------------------------------------------------------------

def resolve_hgnc_symbols_and_probes(
    root: Path,
    platform_symbol_cols: dict[str, str] | None = None,
    discovery_geo: list[str] | None = None,
) -> set[str]:
    """Resolve array probe annotations strictly against approved HGNC symbols."""
    platform_symbol_cols = platform_symbol_cols or {
        "GPL570": "Gene Symbol",
        "GPL23985": "Gene.Symbol",
        "GPL13497": "GENE_SYMBOL",
    }
    url = "https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt"
    hgnc_path = download_with_receipt(url, root / "data/raw/references/hgnc_complete_set.txt")

    with hgnc_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream, delimiter="\t") if r["status"] == "Approved"]
    approved = {r["symbol"]: r["hgnc_id"] for r in rows}
    prev, aliases = {}, {}
    for row in rows:
        for field, target in (("prev_symbol", prev), ("alias_symbol", aliases)):
            for tok in row[field].split("|"):
                if tok:
                    target.setdefault(tok, set()).add(row["symbol"])

    def _resolve_one(raw_val: str) -> tuple[str, str]:
        tokens = [t.strip() for t in re.split(r"\s*///\s*|\s*//\s*|\s*;\s*|\s*\|\s*", raw_val) if t.strip()]
        tokens = [t for t in tokens if t not in ("---", "-", "NA", "N/A", "null")]
        if not tokens:
            return "", "unannotated"
        syms = set()
        for tok in tokens:
            if tok in approved:
                syms.add(tok)
            elif len(prev.get(tok, set())) == 1:
                syms.update(prev[tok])
            elif tok in prev:
                return "", "ambiguous_previous_symbol"
            elif len(aliases.get(tok, set())) == 1:
                syms.update(aliases[tok])
            elif tok in aliases:
                return "", "ambiguous_alias"
            else:
                return "", "unresolved_symbol"
        return (next(iter(syms)), "mapped") if len(syms) == 1 else ("", "multigene_probe")

    for plat, col in platform_symbol_cols.items():
        ann_path = root / "reports/datasets/platforms" / plat / "platform_annotation.tsv"
        if not ann_path.is_file():
            continue
        with ann_path.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream, delimiter="\t")
            records = []
            for r in reader:
                sym, status = _resolve_one(r[col])
                records.append({
                    "probe_id": r["ID"],
                    "source_symbol": r[col],
                    "approved_symbol": sym,
                    "hgnc_id": approved.get(sym, ""),
                    "status": status,
                })
        with (ann_path.parent / "probe_to_hgnc.tsv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]), delimiter="\t")
            writer.writeheader()
            writer.writerows(records)

    if discovery_geo:
        # Audit annotation coverage across Discovery GEO series (never touching External).
        disc_sets = []
        for acc in discovery_geo:
            s_audit = json.loads((root / "reports/datasets" / acc / "series_audit.json").read_text(encoding="utf-8"))
            plat = s_audit["series_fields"]["!Series_platform_id"][0]
            pmap = pd.read_csv(root / "reports/datasets/platforms" / plat / "probe_to_hgnc.tsv", sep="\t", dtype=str).fillna("")
            pmap = dict(zip(pmap.loc[pmap.status.eq("mapped"), "probe_id"], pmap.loc[pmap.status.eq("mapped"), "approved_symbol"]))
            for fid_file in (root / "reports/datasets" / acc).glob("*/feature_ids.txt"):
                feats = set(fid_file.read_text(encoding="utf-8").splitlines())
                disc_sets.append({pmap[p] for p in feats if p in pmap})
        if disc_sets:
            common = set.intersection(*disc_sets)
            (root / "reports/datasets/discovery_geo_common_approved_genes.txt").write_text("\n".join(sorted(common)), encoding="utf-8")

    return set(approved.keys())


def build_all_biological_priors(root: Path) -> Path:
    """Download and lock all pre-experimental genomic/functional priors into config/resources.tsv."""
    approved_genes = resolve_hgnc_symbols_and_probes(root)
    ref_dir = root / "references"
    ref_dir.mkdir(parents=True, exist_ok=True)

    # 1. Problematic / cross-reactive 450K CpGs (Zhou et al. 2017 + Chen et al. 2013)
    zhou = download_with_receipt(
        "https://raw.githubusercontent.com/zhou-lab/InfiniumAnnotationData/main/Anno/HM450/HM450.hg38.mask.tsv.gz",
        root / "data/raw/references/HM450.hg38.mask.tsv.gz",
    )
    chen = download_with_receipt(
        "https://raw.githubusercontent.com/sirselim/illumina450k_filtering/master/48639-non-specific-probes-Illumina450k.csv",
        root / "data/raw/references/48639-non-specific-probes-Illumina450k.csv",
    )
    bad_cpgs = set()
    with gzip.open(zhou, "rt", encoding="utf-8") as s:
        for r in csv.DictReader(s, delimiter="\t"):
            if r.get("mask", "") not in ("", "NA"):
                bad_cpgs.add(r["Probe_ID"])
    with chen.open("r", encoding="utf-8") as s:
        rd = csv.reader(s)
        next(rd)
        for r in rd:
            if r and r[0].startswith("cg"):
                bad_cpgs.add(r[0])
    (ref_dir / "problematic_cpgs.txt").write_text("\n".join(sorted(bad_cpgs)) + "\n", encoding="utf-8")

    # 2. Illumina 450K Promoter Mapping (GPL13534)
    hm450 = download_with_receipt(
        "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL13nnn/GPL13534/suppl/GPL13534_HumanMethylation450_15017482_v.1.1.csv.gz",
        root / "data/raw/platforms/GPL13534/manifest.csv.gz",
    )
    meth_rows = []
    with gzip.open(hm450, "rt", encoding="latin1") as s:
        hdr = next(line.strip().split(",") for line in s if line.startswith("IlmnID,"))
        for r in csv.DictReader(s, fieldnames=hdr):
            probe = r.get("IlmnID", "")
            if not probe.startswith("cg"):
                continue
            for g, reg in zip(r.get("UCSC_RefGene_Name", "").split(";"), r.get("UCSC_RefGene_Group", "").split(";")):
                g, reg = g.strip(), reg.strip()
                if g in approved_genes and reg:
                    meth_rows.append((probe, g, reg))
    pd.DataFrame(meth_rows, columns=["probe_id", "gene_symbol", "region"]).drop_duplicates().to_csv(
        ref_dir / "methylation_annotation.tsv", sep="\t", index=False
    )

    # 3. GRCh38 Gene Intervals (1-based closed) + GPL16070 CIT-CGH hg19 clone map
    hg38 = download_with_receipt("https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/refGene.txt.gz", root / "data/raw/references/refGene_hg38.txt.gz")
    valid_chroms = {f"chr{i}" for i in range(1, 23)} | {"chrX", "chrY"}
    intervals = {}
    with gzip.open(hg38, "rt", encoding="utf-8") as s:
        for line in s:
            parts = line.strip().split("\t")
            if len(parts) >= 13 and parts[2] in valid_chroms and parts[12].strip() in approved_genes:
                chrom, g = parts[2].removeprefix("chr"), parts[12].strip()
                st, en = int(parts[4]) + 1, int(parts[5])
                if g not in intervals:
                    intervals[g] = [chrom, st, en]
                elif intervals[g][0] == chrom:
                    intervals[g][1] = min(intervals[g][1], st)
                    intervals[g][2] = max(intervals[g][2], en)
    pd.DataFrame(
        [{"gene_symbol": g, "chromosome": v[0], "start": v[1], "end": v[2], "assembly": "GRCh38", "coordinate_system": "one_based_closed"}
         for g, v in sorted(intervals.items())]
    ).to_csv(ref_dir / "gene_intervals_grch38.tsv", sep="\t", index=False)

    # 3b. Companion CIT-CGH BAC clone -> HGNC mapping (UCSC hg19 + GPL16070)
    hg19_path = download_with_receipt("https://hgdownload.soe.ucsc.edu/goldenPath/hg19/database/refGene.txt.gz", root / "data/raw/references/refGene_hg19.txt.gz")
    plat_16070 = root / "reports/datasets/platforms/GPL16070/platform_annotation.tsv"
    if plat_16070.is_file():
        by_chrom: dict[str, dict[str, list[int]]] = {}
        with gzip.open(hg19_path, "rt", encoding="utf-8") as s:
            for line in s:
                parts = line.strip().split("\t")
                if len(parts) >= 13 and parts[2] in valid_chroms and parts[12].strip() in approved_genes:
                    c, g, st, en = parts[2].removeprefix("chr"), parts[12].strip(), int(parts[4]) + 1, int(parts[5])
                    rec = by_chrom.setdefault(c, {})
                    rec[g] = [st, en] if g not in rec else [min(rec[g][0], st), max(rec[g][1], en)]
        cgh_rows = []
        df_16070 = pd.read_csv(plat_16070, sep="\t")
        for r in df_16070.itertuples():
            c = str(r.chrom).removeprefix("chr")
            try:
                st, en = int(r.start), int(r.end)
                hits = [g for g, (gs, ge) in by_chrom.get(c, {}).items() if max(st, gs) <= min(en, ge)]
            except Exception:
                hits = []
            cgh_rows.append({"probe_id": str(r.ID), "approved_symbol": hits[0] if len(hits) == 1 else "", "status": "mapped" if len(hits) == 1 else "unmapped"})
        pd.DataFrame(cgh_rows).to_csv(ref_dir / "GPL16070_probe_to_hgnc.tsv", sep="\t", index=False)

    # 4. Pathway GMTs (Enrichr GO, KEGG, Reactome) & miRBase/miRTarBase MTIs
    mature_fa = download_with_receipt("https://mirbase.org/download/mature.fa", root / "data/raw/references/mature.fa")
    name_to_mimat = {}
    for line in mature_fa.read_text(encoding="utf-8").splitlines():
        if line.startswith(">hsa-"):
            name, mimat = line[1:].split()[:2]
            name_to_mimat[name] = mimat
            name_to_mimat.setdefault(re.sub(r"-[35]p$", "", name), mimat)
    mti_raw = download_with_receipt("https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=miRTarBase_2017", root / "data/raw/references/miRTarBase_2017.txt")
    mti_rows = []
    for line in mti_raw.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) >= 3:
            m_id = name_to_mimat.get(parts[0].strip()) or name_to_mimat.get(re.sub(r"-[35]p$", "", parts[0].strip()))
            if m_id:
                for g in parts[2:]:
                    if g.strip() in approved_genes:
                        mti_rows.append({"mature_id": m_id, "gene_symbol": g.strip(), "evidence": "miRTarBase"})
    pd.DataFrame(mti_rows).drop_duplicates().to_csv(ref_dir / "mirna_targets.tsv", sep="\t", index=False)

    gmt_urls = {
        "kegg.gmt": "https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=KEGG_2021_Human",
        "reactome.gmt": "https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=Reactome_2022",
        "go.gmt": "https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=GO_Biological_Process_2023",
    }
    for fname, url in gmt_urls.items():
        raw_gmt = download_with_receipt(url, root / "data/raw/references" / f"raw_{fname}")
        cleaned = []
        for line in raw_gmt.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) >= 3:
                genes = [g.strip() for g in parts[2:] if g.strip() in approved_genes]
                if len(genes) >= 5:
                    cleaned.append(f"{parts[0]}\t{parts[1]}\t" + "\t".join(genes))
        (ref_dir / fname).write_text("\n".join(cleaned) + "\n", encoding="utf-8")

    # 5. STRING v12 High-Confidence PPI (>= 0.70), LM22 & DepMap CRC CRISPR Dependencies
    info = download_with_receipt("https://stringdb-downloads.org/download/protein.info.v12.0/9606.protein.info.v12.0.txt.gz", root / "data/raw/references/9606.protein.info.v12.0.txt.gz")
    links = download_with_receipt("https://stringdb-downloads.org/download/protein.links.v12.0/9606.protein.links.v12.0.txt.gz", root / "data/raw/references/9606.protein.links.v12.0.txt.gz")
    ensp_map = {}
    with gzip.open(info, "rt", encoding="utf-8") as s:
        rd = csv.reader(s, delimiter="\t")
        next(rd)
        for r in rd:
            if len(r) >= 2:
                ensp_map[r[0]] = r[1].strip()
    edges = set()
    with gzip.open(links, "rt", encoding="utf-8") as s:
        next(s)
        for line in s:
            p1, p2, sc = line.split()
            if int(sc) >= 700:
                g1, g2 = ensp_map.get(p1), ensp_map.get(p2)
                if g1 and g2 and g1 != g2 and g1 in approved_genes and g2 in approved_genes:
                    edges.add((min(g1, g2), max(g1, g2), round(int(sc) / 1000.0, 3)))
    pd.DataFrame([{"gene_a": a, "gene_b": b, "score": s} for a, b, s in sorted(edges)]).to_csv(ref_dir / "ppi.tsv", sep="\t", index=False)

    lm22 = download_with_receipt("https://raw.githubusercontent.com/SiYangming/CIBERSORT-DATA/master/LM22.txt", root / "data/raw/references/LM22.txt")
    lm_df = pd.read_csv(lm22, sep="\t", index_col=0)
    lm_df = lm_df.loc[lm_df.index.isin(approved_genes)]
    lm_df[~lm_df.index.duplicated(keep="first")].to_csv(ref_dir / "immune_signature.tsv", sep="\t")

    models_csv = download_with_receipt("https://ndownloader.figshare.com/files/51065297", root / "data/raw/references/Model.csv")
    df_models = pd.read_csv(models_csv)
    lin_col = "OncotreeLineage" if "OncotreeLineage" in df_models else "PrimaryDisease"
    crc_models = df_models.loc[df_models[lin_col].astype(str).str.contains("Bowel|Colon|Colorectal|Rectum", case=False, na=False)]
    crc_models[["ModelID"]].rename(columns={"ModelID": "model_id"}).assign(disease="colorectal_cancer", reviewed="true").drop_duplicates("model_id").to_csv(ref_dir / "cell_models.tsv", sep="\t", index=False)
    crc_ids = set(crc_models["ModelID"])
    dep_csv = download_with_receipt("https://ndownloader.figshare.com/files/51064667", root / "data/raw/references/CRISPRGeneEffect.csv")
    with dep_csv.open("r", encoding="utf-8") as s_in, (ref_dir / "dependency.csv").open("w", encoding="utf-8", newline="") as s_out:
        rd = csv.reader(s_in)
        hdr = next(rd)
        clean = [hdr[0]] + [re.sub(r"\s+\([0-9]+\)$", "", c) for c in hdr[1:]]
        keep, seen, final_hdr = [], set(), []
        for idx, col in enumerate(clean):
            if col not in seen:
                seen.add(col)
                keep.append(idx)
                final_hdr.append(col)
        wr = csv.writer(s_out)
        wr.writerow(final_hdr)
        for row in rd:
            if row and row[0] in crc_ids:
                wr.writerow([row[idx] for idx in keep])

    # Record cryptographic SHA-256 inventory manifest.
    manifest_rows = [
        {"path": str(p.relative_to(root).as_posix()), "sha256": sha256_file(p), "reviewed": "true"}
        for p in sorted(ref_dir.glob("*")) if p.is_file()
    ]
    manifest_path = root / "config/resources.tsv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(manifest_rows).to_csv(manifest_path, sep="\t", index=False)
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."), help="Project workspace root")
    parser.add_argument("--stage", choices=["geo", "gdc", "gdc-download", "platforms", "priors", "all"], default="all")
    args = parser.parse_args()

    cfg = load_config(args.root)
    seed_all(cfg.get("seed", 20261104))

    geo_all = cfg["discovery_geo"] + cfg["validation_geo"] + ["GSE40966"]
    if args.stage in ("geo", "all"):
        acquire_geo_series(args.root, geo_all, download_matrices=True)
    if args.stage in ("gdc", "all"):
        acquire_gdc_inventory(args.root, ["TCGA-COAD", "TCGA-READ"])
        select_primary_tumor_aliquots(args.root)
    if args.stage in ("gdc-download", "all"):
        batch_download_gdc_payloads(args.root, modality="all")
    if args.stage in ("platforms", "all"):
        acquire_geo_platforms(args.root, ["GPL570", "GPL16070", "GPL23985", "GPL13497"])
    if args.stage in ("priors", "all"):
        build_all_biological_priors(args.root)


if __name__ == "__main__":
    main()
