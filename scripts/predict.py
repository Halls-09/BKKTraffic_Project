"""Which Bangkok road segments will be congested one hour after TS?

uv run python scripts/predict.py --ts "2022-09-22 16:00" --top 20
uv run python scripts/predict.py --ts "2022-09-22 16:00" --top 10 --explain 3
"""

import argparse

import polars as pl

from bkk_traffic.predict import CongestionForecaster


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    ap.add_argument(
        "--ts", required=True, help="prediction time (valid/test period, 15-min grid)"
    )
    ap.add_argument("--top", type=int, default=20, help="how many segments to list")
    ap.add_argument(
        "--explain", type=int, default=0, help="SHAP reasons for the top N segments"
    )
    ap.add_argument("--csv", help="also write the full ranking to this CSV path")
    args = ap.parse_args()

    fc = CongestionForecaster()
    ranked = fc.predict_at(args.ts)
    n_alert = ranked["alert"].sum()
    print(
        f"{ranked.height:,} segments observed at {args.ts}; {n_alert:,} predicted congested "
        f"at +1h (threshold {fc.threshold:.2f})\n"
    )
    pl.Config.set_tbl_rows(args.top).set_tbl_cols(12).set_float_precision(3)
    print(
        ranked.head(args.top).select(
            "rank",
            "seg_id",
            "district",
            "p_congested",
            "ratio",
            "is_congested",
            "target_congested",
        )
    )
    if args.explain:
        segs = ranked.head(args.explain)["seg_id"].to_list()
        print("\nTop drivers (SHAP, log-odds; + pushes towards congestion):")
        print(
            fc.explain_at(args.ts, segs, top_n=4).select(
                "seg_id", "group", "feature", "value", "shap_logodds"
            )
        )
    if args.csv:
        ranked.write_csv(args.csv)
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
