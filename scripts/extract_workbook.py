"""Optional provenance utility: recreate CSVs from the supplied original workbook.
Requires openpyxl in addition to the core requirements. Does not fetch upstream data.
Usage: python scripts/extract_workbook.py /path/to/India_Dataset_Overview.xlsx
"""
import argparse
from pathlib import Path
import pandas as pd

def main():
    p=argparse.ArgumentParser()
    p.add_argument("workbook",type=Path)
    p.add_argument("--output",type=Path,default=Path(__file__).resolve().parents[1]/"data")
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    raw=pd.read_excel(a.workbook,sheet_name="Raw Dataset (8760 hrs)")
    raw["timestamp"]=pd.to_datetime(raw["timestamp"])
    raw=raw.rename(columns={"grid_price_usd_per_kwh":"grid_price_inr_per_kwh"})
    raw.to_csv(a.output/"india_hourly_2019.csv",index=False)
    for sheet,name in [("Train Split (70%)","train"),("Val Split (15%)","validation"),("Test Split (15%)","test")]:
        frame=pd.read_excel(a.workbook,sheet_name=sheet).rename(columns={"Unnamed: 0":"timestamp"})
        frame.to_csv(a.output/f"legacy_{name}_normalized.csv",index=False)
    pd.read_excel(a.workbook,sheet_name="Summary").to_csv(a.output/"workbook_summary_as_supplied.csv",index=False)
if __name__=="__main__":
    main()
