"""Run Stage 3 classification experiments without loading final test data."""
from __future__ import annotations

import argparse
import json

from src.classification import audit_classification_inputs, finalize_classification, run_binary_family, run_multiclass


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families",nargs="+",default=[])
    parser.add_argument("--audit",action="store_true")
    parser.add_argument("--multiclass",action="store_true")
    parser.add_argument("--finalize",action="store_true")
    args=parser.parse_args()
    if args.audit: print(json.dumps(audit_classification_inputs(),indent=2,default=str))
    families=args.families or ([] if args.audit or args.multiclass or args.finalize else ["baseline","logistic","knn","naive_bayes","tree","svm","sgd","imbalance"])
    for family in families:
        result=run_binary_family(family)
        print(f"{family}: {len(result)} validation results")
        print(result.groupby("target").head(5)[["target","model_name","average_precision","f1","balanced_accuracy"]].to_string(index=False))
    if args.multiclass: print(run_multiclass().to_string(index=False))
    if args.finalize: print(json.dumps(finalize_classification(),indent=2,default=str))


if __name__=="__main__": main()
