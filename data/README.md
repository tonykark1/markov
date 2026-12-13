# Data contract

Raw factor source files are intentionally not redistributed in this repository.

For the core replication pipeline, prepare a monthly CSV with:

```text
date,MKT,SMB,HML,RMW,CMA,MOM
```

Conventions:

- one row per month;
- no duplicate dates;
- factor returns in a single consistent unit (percent or decimal, but not mixed);
- no forward-filled factor observations;
- finite numeric observations only;
- sort strictly by date;
- for walk-forward/OOS experiments, standardize using training-window statistics only.

Recommended source: the Kenneth R. French Data Library for Fama-French factors and momentum. `scripts/build_factor_csv.py` builds the file from the unzipped `F-F_Research_Data_5_Factors_2x3.csv` and `F-F_Momentum_Factor.csv`, taking MKT as Mkt-RF, in percent per month. Record the download date, because the library revises historical values. The committed results use files downloaded on 13 December 2026, built from the October 2026 CRSP database.

Run the core replication with:

```bash
python scripts/run_research.py /path/to/factors.csv --start 2004-01-01 --end 2017-12-31 --output results/reproduced
```
