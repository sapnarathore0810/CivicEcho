"""Chronological folds with closure-derived label availability purging."""
from __future__ import annotations

import numpy as np
import pandas as pd


def purged_temporal_folds(frame: pd.DataFrame, target: str, n_splits: int = 3,
                          created_col: str = "created_date", closed_col: str = "closed_date"):
    required={created_col,closed_col,target}
    missing=required.difference(frame.columns)
    if missing: raise ValueError(f"Missing temporal split columns: {sorted(missing)}")
    ordered=frame.sort_values(created_col,kind="stable").reset_index(drop=True)
    horizon=pd.Timedelta(days=30) if target=="recurrence_30d" else pd.Timedelta(0)
    splits=[]; summary=[]
    initial_fraction=.50 if n_splits<=3 else .40
    validation_fraction=.15 if n_splits<=3 else .12
    if initial_fraction+n_splits*validation_fraction>=1: raise ValueError("Too many temporal folds for the available rows")
    block=max(1,int(len(ordered)*validation_fraction))
    for fold in range(n_splits):
        start=max(1,int(len(ordered)*(initial_fraction+fold*validation_fraction)))
        end=min(len(ordered),start+block)
        candidate_train=np.arange(start,dtype=int); val_idx=np.arange(start,end,dtype=int)
        if not len(val_idx): raise ValueError(f"Fold {fold+1} has no validation rows")
        val_start=ordered.iloc[val_idx][created_col].min()
        train_labels_available=(ordered.iloc[candidate_train][closed_col]+horizon)<=val_start
        train_idx=candidate_train[train_labels_available.to_numpy()]
        if not len(train_idx): raise ValueError(f"Fold {fold} has no label-available training records")
        if ordered.iloc[train_idx][created_col].max()>=val_start: raise AssertionError("Temporal fold overlaps in time")
        if not ((ordered.iloc[train_idx][closed_col]+horizon)<=val_start).all(): raise AssertionError("Fold retained labels not yet observable")
        splits.append((train_idx,val_idx))
        summary.append({"fold":fold+1,"train_rows":int(len(train_idx)),"validation_rows":int(len(val_idx)),
                        "train_created_min":str(ordered.iloc[train_idx][created_col].min()),"train_created_max":str(ordered.iloc[train_idx][created_col].max()),
                        "validation_created_min":str(val_start),"validation_created_max":str(ordered.iloc[val_idx][created_col].max()),
                        "training_label_available_max":str((ordered.iloc[train_idx][closed_col]+horizon).max()),
                        "purged_training_rows":int(len(candidate_train)-len(train_idx)),"label_horizon_days":30 if horizon else 0})
    return ordered,splits,pd.DataFrame(summary)
