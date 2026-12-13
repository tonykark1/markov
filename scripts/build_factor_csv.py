#!/usr/bin/env python3
"""Build the monthly factor CSV used by run_research.py from Kenneth French library files.

Download and unzip these two files from the Kenneth R. French Data Library:

    F-F_Research_Data_5_Factors_2x3_CSV.zip  -> F-F_Research_Data_5_Factors_2x3.csv
    F-F_Momentum_Factor_CSV.zip              -> F-F_Momentum_Factor.csv

then run

    python scripts/build_factor_csv.py FIVE_FACTOR_CSV MOMENTUM_CSV --output data/factors.csv

The output has columns date,MKT,SMB,HML,RMW,CMA,MOM in percent per month, where MKT is
Mkt-RF and dates are month ends. Only the monthly block at the top of each file is read.
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path

import pandas as pd


def read_monthly_block(path: Path, header_key: str) -> pd.DataFrame:
    lines = path.read_text(encoding="latin-1").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(",") and header_key in line)
    rows = [lines[start]]
    for line in lines[start + 1 :]:
        token = line.split(",")[0].strip()
        if not (len(token) == 6 and token.isdigit()):
            break
        rows.append(line)
    frame = pd.read_csv(io.StringIO("\n".join(rows)))
    frame.columns = ["yyyymm"] + [column.strip() for column in frame.columns[1:]]
    frame["date"] = pd.to_datetime(frame["yyyymm"].astype(str), format="%Y%m")
    frame["date"] = frame["date"] + pd.offsets.MonthEnd(0)
    return frame.drop(columns="yyyymm").set_index("date")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("five_factor_csv", type=Path)
    parser.add_argument("momentum_csv", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/factors.csv"))
    args = parser.parse_args()

    five = read_monthly_block(args.five_factor_csv, "Mkt-RF")
    momentum = read_monthly_block(args.momentum_csv, "Mom")
    out = five.join(momentum, how="inner").rename(columns={"Mkt-RF": "MKT", "Mom": "MOM"})
    out = out[["MKT", "SMB", "HML", "RMW", "CMA", "MOM"]].reset_index()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    first, last = out["date"].iloc[0], out["date"].iloc[-1]
    print(f"wrote {len(out)} months ({first} to {last}) to {args.output}")


if __name__ == "__main__":
    main()
