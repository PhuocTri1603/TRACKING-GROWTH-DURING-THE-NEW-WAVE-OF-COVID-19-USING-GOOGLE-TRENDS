from pathlib import Path
import subprocess
import sys
import pandas as pd

root=Path("nowcasting")
target=root/"data/adb/gdp_quarterly.csv"
fresh=root/"output/adb_gdp/gdp_quarterly.csv"
fresh.unlink(missing_ok=True)
try:
    subprocess.run([sys.executable,str(root/"pipeline/collect_gdp_adb.py"),"--refresh"],timeout=1200,check=False)
except subprocess.TimeoutExpired:
    print("ADB timeout; retaining checkpoint")
if fresh.exists():
    old=pd.read_csv(target)
    new=pd.read_csv(fresh)
    merged=pd.concat([old,new],ignore_index=True).drop_duplicates(["countries","date"],keep="last")
    merged.sort_values(["countries","date"]).to_csv(target,index=False)
    print("GDP rows:",len(merged))
else:
    print("No new GDP response; retaining checkpoint")
