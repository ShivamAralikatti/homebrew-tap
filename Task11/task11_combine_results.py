#!/usr/bin/env python3
"""Combine completed Task 11 Part A and Part B outputs into one review packet summary."""
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parent
A=ROOT/"partA";B=ROOT/"partB"
OUT=ROOT/"task11_final_plain_language_read.txt"
SCORE=ROOT/"task11_final_scorecard.csv"

required=[A/"task11_partA_probe1_verdict.csv",A/"task11_partA_probe2_verdict.csv",A/"task11_partA_probe1_2x2_cells.csv",B/"task11_partB_8set_asymmetry_table.csv",B/"task11_partB_replication_count.csv"]
missing=[str(p) for p in required if not p.exists()]
if missing:raise SystemExit("Missing required Task 11 outputs:\n"+"\n".join(missing))
v1=pd.read_csv(required[0]).iloc[0];v2=pd.read_csv(required[1]).iloc[0];cells=pd.read_csv(required[2]);table=pd.read_csv(required[3]);count=pd.read_csv(required[4]).iloc[0]
score=pd.DataFrame([{
 "probe1_mechanism_verdict":v1["verdict"],
 "probe2_evidence_strength_verdict":v2["verdict"],
 "sets_showing_predefined_asymmetry":int(count["sets_showing_pattern"]),
 "sets_total":int(count["sets_total"]),
 "sets_calibrated_and_analyzed":int(count["sets_calibrated_and_analyzed"]),
 "replication_fraction_all":float(count["fraction_of_all_sets"]),
 "replication_fraction_eligible":float(count["fraction_of_eligible_sets"]),
 "scope":"black-box behavioural mechanism; no internal-state claim",
}])
score.to_csv(SCORE,index=False)
lines=["TASK 11 — FINAL PLAIN-LANGUAGE READ","",f"Probe 1 verdict: {v1['verdict']}",f"Probe 2 verdict: {v2['verdict']}",f"Pre-specified graded-up / bimodal-down pattern: {int(count['sets_showing_pattern'])}/{int(count['sets_total'])} total sets; {int(count['sets_showing_pattern'])}/{int(count['sets_calibrated_and_analyzed'])} calibrated sets.","","Part A 2x2 cells:",cells.to_string(index=False),"","Part B eight-set table:",table.to_string(index=False),"","Scope statement: These experiments characterize black-box input-output behavior. They do not identify weights, activations, attention patterns, or a circuit-level cause."]
OUT.write_text("\n".join(lines)+"\n",encoding="utf-8")
print(OUT)
print(SCORE)
