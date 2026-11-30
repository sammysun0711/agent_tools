#!/usr/bin/env python3
"""Summarize matched per-GEMM GPU timings from a CSV. Write summary CSV to stdout."""

import argparse
import csv
import sys
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from statistics import median


DIMENSIONS = ("M", "N", "K")
CASE = (*DIMENSIONS, "weight_mode")
SAMPLE = ("seed", "pair", "base_us", "tuned_us")
METRICS = (
    "pairs", "seeds", "base_median_us", "tuned_median_us", "paired_gain_pct",
    "min_seed_gain_pct", "max_seed_gain_pct",
)


def finite_decimal(value):
    try:
        number = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError(f"invalid decimal number: {value!r}") from exc
    if not number.is_finite():
        raise ValueError(f"expected a finite number, got {value!r}")
    return number


def summarize(source, floor):
    reader = csv.DictReader(source, strict=True)
    fields = reader.fieldnames or []
    required = set(CASE + SAMPLE)
    missing = required.difference(fields)
    if missing:
        raise ValueError(f"missing columns: {', '.join(sorted(missing))}")
    if len(set(fields)) != len(fields) or any(not name.strip() for name in fields):
        raise ValueError("column names must be present and unique")
    labels = [name for name in fields if name not in required]
    if set(labels).intersection((*METRICS, "passes_min_gain")):
        raise ValueError("a grouping column conflicts with an output metric")
    groups = defaultdict(lambda: defaultdict(dict))
    for row in reader:
        try:
            if None in row or None in row.values():
                raise ValueError("number of values differs from the header")
            if any(not row[name].strip() for name in required):
                raise ValueError("missing required value")
            shape = tuple(int(row[name]) for name in DIMENSIONS)
            if min(shape) <= 0:
                raise ValueError("dimensions must be positive")
            key = (*shape, row["weight_mode"], *(row[name] for name in labels))
            seed_pairs = groups[key][row["seed"]]
            pair = row["pair"]
            if pair in seed_pairs:
                raise ValueError(f"duplicate pair {pair!r} in seed {row['seed']!r} for {key}")
            base, tuned = finite_decimal(row["base_us"]), finite_decimal(row["tuned_us"])
            if min(base, tuned) <= 0:
                raise ValueError("timings must be positive microseconds")
            gain = 100 * (base - tuned) / base
            seed_pairs[pair] = (base, tuned, gain)
        except (ValueError, ArithmeticError) as exc:
            raise ValueError(f"line {reader.line_num}: {exc}") from exc
    if not groups:
        raise ValueError("no paired samples")

    header = [*CASE, *labels, *METRICS]
    if floor is not None:
        header.append("passes_min_gain")
    rows = []
    for key, seeds in sorted(groups.items()):
        samples = [sample for pairs in seeds.values() for sample in pairs.values()]
        base_times, tuned_times, gains = zip(*samples)
        seed_gains = [median(x[2] for x in pairs.values()) for pairs in seeds.values()]
        gain = median(gains)
        values = (median(base_times), median(tuned_times), gain, min(seed_gains), max(seed_gains))
        row = [*key, len(samples), len(seeds), *(format(v, ".12g") for v in values)]
        if floor is not None:
            row.append(gain >= floor)
        rows.append(row)
    return header, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path, help="CSV with one row per measured pair")
    parser.add_argument("--min-gain-pct", type=finite_decimal, help="label groups meeting this reduction")
    args = parser.parse_args()
    try:
        with args.samples.open(encoding="utf-8-sig", newline="") as source:
            header, rows = summarize(source, args.min_gain_pct)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)


if __name__ == "__main__":
    main()
