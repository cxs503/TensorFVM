#!/usr/bin/env python3
"""Read and validate split hull Cp table reference fields.

This module provides utilities to load the split hull_cp_table reference
fields (hull_cp_table.part*.csv.gz + hull_cp_table.manifest.json) and
verify their integrity.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


def load_hull_cp_table(root: Path) -> np.ndarray:
    """Load the split hull Cp table and return a single numpy array.
    
    Reads the manifest, verifies each part's SHA-256 and row count,
    then concatenates all parts (dropping headers of parts 2..N)
    and returns the combined data as a numpy array.
    
    Args:
        root: Path to the ref_fields directory containing the manifest and parts.
        
    Returns:
        numpy.ndarray: Combined hull Cp table data (n_rows, 6 columns).
        
    Raises:
        FileNotFoundError: If manifest or any part file is missing.
        ValueError: If SHA-256 or row count verification fails.
    """
    manifest_path = root / "hull_cp_table.manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    
    with manifest_path.open("r") as f:
        manifest = json.load(f)
    
    expected_columns = manifest["columns"]
    expected_total_rows = manifest["total_data_rows"]
    
    all_rows = []
    for part_info in manifest["parts"]:
        part_path = root / part_info["file"]
        if not part_path.is_file():
            raise FileNotFoundError(f"Part file not found: {part_path}")
        
        # Verify SHA-256
        sha256_gz = hashlib.sha256()
        with part_path.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                sha256_gz.update(block)
        
        if sha256_gz.hexdigest() != part_info["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {part_info['file']}: "
                           f"expected {part_info['sha256']}, got {sha256_gz.hexdigest()}")
        
        # Read and verify rows
        with gzip.open(part_path, "rt", encoding="ascii") as f:
            reader = csv.reader(f)
            header = next(reader)
            if header != expected_columns:
                raise ValueError(f"Column mismatch in {part_info['file']}: "
                               f"expected {expected_columns}, got {header}")
            
            rows = list(reader)
            if len(rows) != part_info["rows"]:
                raise ValueError(f"Row count mismatch in {part_info['file']}: "
                               f"expected {part_info['rows']}, got {len(rows)}")
            
            all_rows.extend(rows)
    
    # Verify total row count
    if len(all_rows) != expected_total_rows:
        raise ValueError(f"Total row count mismatch: expected {expected_total_rows}, got {len(all_rows)}")
    
    # Convert to numpy array
    data = np.array(all_rows, dtype=float)
    if data.shape[1] != len(expected_columns):
        raise ValueError(f"Column count mismatch in data: expected {len(expected_columns)}, got {data.shape[1]}")
    
    return data


def verify_concatenation_sha256(root: Path) -> str:
    """Verify that concatenating all parts (dropping headers) matches the original CSV SHA-256.
    
    Args:
        root: Path to the ref_fields directory.
        
    Returns:
        str: The SHA-256 hash of the concatenated CSV data.
    """
    manifest_path = root / "hull_cp_table.manifest.json"
    with manifest_path.open("r") as f:
        manifest = json.load(f)
    
    concat_sha256 = hashlib.sha256()
    for i, part_info in enumerate(manifest["parts"]):
        part_path = root / part_info["file"]
        with gzip.open(part_path, "rt", encoding="ascii") as f:
            for line_idx, line in enumerate(f):
                if i > 0 and line_idx == 0:
                    continue  # Skip header of subsequent parts
                concat_sha256.update(line.encode("utf-8"))
    
    return concat_sha256.hexdigest()
