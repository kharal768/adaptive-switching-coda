"""Hourly concentrate assays of the iron-ore flotation plant (Pu, 2020, Mendeley Data, doi:10.17632/2vsrjbtfp5.1).
The public CSV has several rows per hour (assays held between analyses); rows are averaged within each hour.
Usage: python3 flot_prepare.py <path to the CSV from the Mendeley archive>
Output: ../data/flot_hourly.csv (columns t, % Iron Concentrate, % Silica Concentrate, % Iron Feed, % Silica Feed)"""
import sys, pandas as pd
r = pd.read_csv(sys.argv[1], low_memory=False)
r["t"] = pd.to_datetime(r["date"], format="%m/%d/%Y %H:%M")
cols = ["% Iron Concentrate", "% Silica Concentrate", "% Iron Feed", "% Silica Feed"]
r.groupby("t")[cols].mean().reset_index().to_csv("../data/flot_hourly.csv", index=False)
