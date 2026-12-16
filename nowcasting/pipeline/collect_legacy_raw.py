"""Original 2021 singleton topic queries; raw archive only, no ANN mapping."""
import argparse
import datetime as dt
import json
from pathlib import Path
import pandas as pd
from pytrends.request import TrendReq

MIDS = ["/m/01kcnl","/g/11f15dfhh7","/m/0d3fyv","/m/0218w7","/g/11jg4ldpyf","/m/0jt7xwz","/g/11fl1rz2wz","/m/03nw7w","/m/08tqx8","/g/121k2p3x","/m/02p18sk","/m/0g_fl","/g/11b63943yt","/m/0h3p28z","/m/08nwn8","/m/05y7_j","/g/1211cg58","/m/07s_c","/m/0k0pxrc","/m/02p2c9s","/m/088p1q","/m/05c4t6r","/m/01mxnf","/m/033gpp","/m/01vnp9","/g/1tdp5qx8","/g/11b6c41qzv","/g/1tj2fh73","/m/04115t2","/g/11b5ypr_nn","/m/0666d1","/m/09v3khf","/g/11bwpqw8vr","/g/12bmrxgtx","/m/0gn3x3","/m/03gsy96","/m/0273t5w","/m/01m123","/m/0dfm1w","/m/025tgfr","/m/02gyy_","/g/11c1wj020w","/m/03rfz7","/m/01dnzs","/g/11h1sqgm4","/m/0g8n5","/m/012qn2","/m/04n7dpf","/m/02crs_","/g/121bk8gc","/m/09jvc1","/g/11bbmr3x8s","/m/06bmj","/m/0dr8s9","/g/11j5frgy02","/m/04_1hv3","/m/0gz_4","/m/02yc2","/m/04lbbc","/m/01hhz","/m/0352k1","/m/01vjsq","/m/0h1dr","/g/1229dkk4","/m/01sr3q","/g/121gd9s1","/m/03w7y7","/m/07k55_3","/m/087xfl","/m/03h0typ","/g/1ydw76zpn","/m/02tp2m","/m/08l37x","/m/076zpk1","/m/0dllzkg"]
parser = argparse.ArgumentParser()
parser.add_argument("--weekday", type=int, required=True, choices=range(1, 8))
parser.add_argument("--frequency", choices=["monthly", "weekly"], default="monthly")
args = parser.parse_args()
registry = pd.read_csv("nowcasting/data/checkpoint/registry/features_candidates.csv", dtype=str).fillna("")
categories = registry.loc[registry.query_type.eq("category"), "query_id"].astype(int).tolist()
assert len(categories) == len(set(categories)) == 86
queries = [("topic", i) for i in MIDS] + [("category", str(i)) for i in categories]
today = dt.date.today()
timeframe = "all" if args.frequency == "monthly" else f"{today - dt.timedelta(days=1819)} {today}"
groups = pd.read_csv("nowcasting/config/country_groups.csv")
countries = groups.loc[groups.weekday.eq(args.weekday), "geo"]
root = Path("nowcasting/data/legacy_raw")
# Persist the full pending plan, including its original timeframe.
state_path = root / "resume" / (args.frequency + ".json")
state_path.parent.mkdir(parents=True, exist_ok=True)
def save_state(state):
    tmp = state_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(state_path)
if state_path.exists():
    state = json.loads(state_path.read_text())
else:
    state = {"timeframe": timeframe, "pending": [[c, k, i] for c in countries for k, i in queries],
             "completed": 0, "empty": 0, "errors": 0}
    save_state(state)
stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
pytrends = TrendReq(hl="en-US", tz=360)
print("Resume pending:", len(state["pending"]), flush=True)
while state["pending"]:
    c, kind, i = state["pending"][0]
    folder = root / c / args.frequency / kind / i.strip("/").replace("/", "_")
    folder.mkdir(parents=True, exist_ok=True)
    try:
        pytrends.build_payload([i] if kind == "topic" else [""], timeframe=state["timeframe"], geo=c, cat=0 if kind == "topic" else int(i), gprop="")
        results = pytrends.interest_over_time()
        results.to_csv(folder / (stamp + ".csv"))
        state["completed"] += 1
        state["empty"] += int(results.empty)
        print(c, args.frequency, kind, i, len(results), flush=True)
    except Exception as exc:
        (folder / (stamp + ".error.json")).write_text(json.dumps({"query_id": i, "geo": c, "error": str(exc)}))
        if "429" in str(exc):
            save_state(state)
            print("Rate limited; pending:", len(state["pending"]), flush=True)
            raise SystemExit(75)
        state["errors"] += 1
    state["pending"].pop(0)
    save_state(state)
print("Plan finished:", state, flush=True)
state_path.unlink()
