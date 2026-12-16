"""Audit exact ANN column order and compare candidate MIDs with original list."""
import ast
from pathlib import Path
import pandas as pd
root = Path("nowcasting")
registry = pd.read_csv(root/"data/checkpoint/registry/features_candidates.csv", dtype=str).fillna("")
columns = pd.read_csv("train1.csv", nrows=0).columns[3:].tolist()
assert len(columns) == 161 and columns == registry.legacy_name.tolist()
tree = ast.parse((root/"pipeline/collect_legacy_raw.py").read_text())
mids = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "MIDS" for t in n.targets))
registry["ann_column_match"] = True
registry["original_order_mid"] = [""]*86 + mids
registry["mapping_evidence"] = registry.apply(lambda r: "category_candidate_not_historical" if r.query_type=="category" else "candidate_agrees_with_original_order" if r.query_id==r.original_order_mid else "original_order_only_unverified", axis=1)
out = root/"data/legacy_mapping_audit.csv"
registry.to_csv(out,index=False)
print(registry.mapping_evidence.value_counts().to_string())

# Preserve proposed IDs separately; order alone is not semantic verification.
registry["proposed_query_id"] = registry.query_id
mask = registry.query_type.eq("topic")
registry.loc[mask, "proposed_query_id"] = registry.loc[mask, "original_order_mid"]
registry["production_verified"] = False
registry.to_csv(out,index=False)
registry.loc[registry.mapping_evidence.eq("original_order_only_unverified")].to_csv(root/"data/legacy_mapping_pending.csv",index=False)
