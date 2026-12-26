"""Leakage-safe feature selection experiments for the extended Stage 4 schema."""
from __future__ import annotations

import time
from functools import partial

import numpy as np
import pandas as pd
from sklearn.feature_selection import (SelectFromModel, SelectKBest, VarianceThreshold,
                                       chi2, f_classif, f_regression, mutual_info_classif,
                                       mutual_info_regression, RFE)
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler
from sklearn.linear_model import LogisticRegression, Lasso
from sklearn.metrics import average_precision_score
from sklearn.tree import DecisionTreeRegressor

from src.advanced_features import NUMERIC, CATEGORICAL
from src.regression_metrics import calculate_regression_metrics
from src.classification_metrics import binary_metrics


def make_advanced_preprocessor(frame: pd.DataFrame, nonnegative: bool = False) -> ColumnTransformer:
    numeric=[c for c in NUMERIC if c in frame]; categorical=[c for c in CATEGORICAL if c in frame]
    num_pipe=Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",MinMaxScaler() if nonnegative else StandardScaler())])
    cat_pipe=Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore",min_frequency=10,sparse_output=True))])
    return ColumnTransformer([("numeric",num_pipe,numeric),("categorical",cat_pipe,categorical)],sparse_threshold=.25)


def selector_specs(task: str, k: int = 25) -> dict:
    if task=="regression":
        return {"variance":VarianceThreshold(0.0),"f_regression":SelectKBest(f_regression,k=k),
                "mutual_information":SelectKBest(partial(mutual_info_regression,random_state=42),k=k),
                "l1":SelectFromModel(Lasso(alpha=.1,max_iter=2000,random_state=42),max_features=k),
                "rfe":RFE(DecisionTreeRegressor(max_depth=5,random_state=42),n_features_to_select=k,step=.2)}
    if task=="classification":
        return {"variance":VarianceThreshold(0.0),"anova_f":SelectKBest(f_classif,k=k),
                "mutual_information":SelectKBest(partial(mutual_info_classif,random_state=42),k=k),
                "chi_square":SelectKBest(chi2,k=k),
                "l1":SelectFromModel(LogisticRegression(C=.15,penalty="l1",solver="liblinear",max_iter=1000,random_state=42),max_features=k),
                "rfe":RFE(LogisticRegression(C=1,solver="liblinear",max_iter=1000,random_state=42),n_features_to_select=k,step=.2)}
    raise ValueError("task must be regression or classification")


def run_feature_selection(train: pd.DataFrame, validation: pd.DataFrame, target: str, task: str, k: int = 25) -> tuple[pd.DataFrame, dict]:
    selector_train=train.sample(min(5000,len(train)),random_state=42).sort_values("created_date",kind="stable")
    y_train=selector_train[target].to_numpy(float if task=="regression" else int); y_val=validation[target].to_numpy(float if task=="regression" else int)
    specs=selector_specs(task,k); rows=[]; selected={}
    for name,selector in specs.items():
        pre=make_advanced_preprocessor(selector_train,nonnegative=(name=="chi_square"))
        estimator=DecisionTreeRegressor(max_depth=8,min_samples_leaf=20,random_state=42) if task=="regression" else LogisticRegression(C=1,solver="liblinear",max_iter=1200,random_state=42)
        pipeline=Pipeline([("preprocessor",pre),("selector",selector),("model",estimator)])
        started=time.perf_counter(); pipeline.fit(selector_train,y_train); fit_time=time.perf_counter()-started
        started=time.perf_counter(); pred=pipeline.predict(validation); pred_time=time.perf_counter()-started
        names=pipeline.named_steps["preprocessor"].get_feature_names_out().tolist()
        mask=pipeline.named_steps["selector"].get_support()
        selected_names=[n for n,use in zip(names,mask) if use]
        selected[name]=selected_names
        if task=="regression":
            metrics=calculate_regression_metrics(y_val,pred)
            primary=metrics.get("mae",metrics.get("validation_mae"))
            row={"selector":name,"selector_fit_rows":len(selector_train),"selected_feature_count":len(selected_names),"validation_mae":primary,"fit_seconds":fit_time,"prediction_seconds":pred_time}
        else:
            probability=pipeline.predict_proba(validation)[:,1]
            metrics=binary_metrics(y_val,(probability>=.5).astype(int),probability,probability)
            row={"selector":name,"selector_fit_rows":len(selector_train),"selected_feature_count":len(selected_names),"validation_average_precision":metrics["average_precision"],"validation_f1":metrics["f1"],"balanced_accuracy":metrics["balanced_accuracy"],"fit_seconds":fit_time,"prediction_seconds":pred_time}
        rows.append(row)
    # Correlation filter is calculated from training numeric fields only, then encoded in a fit-on-training pipeline.
    num=[c for c in NUMERIC if c in train]
    if num:
        correlations=train[num].corr().abs(); upper=correlations.where(np.triu(np.ones(correlations.shape),k=1).astype(bool))
        dropped=[column for column in upper if (upper[column]>.98).any()]
        kept=[c for c in NUMERIC if c not in dropped and c in train]+[c for c in CATEGORICAL if c in train]
        pre=make_advanced_preprocessor(selector_train[kept],False)
        model=DecisionTreeRegressor(max_depth=8,min_samples_leaf=20,random_state=42) if task=="regression" else LogisticRegression(C=1,solver="liblinear",max_iter=1200,random_state=42)
        pipe=Pipeline([("preprocessor",pre),("model",model)]); pipe.fit(selector_train[kept],y_train); pred=pipe.predict(validation[kept])
        if task=="regression": row={"selector":"correlation_0.98","selector_fit_rows":len(selector_train),"selected_feature_count":len(pipe.named_steps["preprocessor"].get_feature_names_out()),"validation_mae":calculate_regression_metrics(y_val,pred).get("mae"),"fit_seconds":np.nan,"prediction_seconds":np.nan}
        else:
            prob=pipe.predict_proba(validation[kept])[:,1]; met=binary_metrics(y_val,(prob>=.5).astype(int),prob,prob)
            row={"selector":"correlation_0.98","selector_fit_rows":len(selector_train),"selected_feature_count":len(pipe.named_steps["preprocessor"].get_feature_names_out()),"validation_average_precision":met["average_precision"],"validation_f1":met["f1"],"balanced_accuracy":met["balanced_accuracy"],"fit_seconds":np.nan,"prediction_seconds":np.nan}
        rows.append(row); selected["correlation_0.98"]=[c for c in NUMERIC+CATEGORICAL if c in kept]
    table=pd.DataFrame(rows)
    from pathlib import Path
    from src.advanced_features import ROOT
    output=ROOT/"reports/optimization"; figures=ROOT/"reports/figures/optimization"; output.mkdir(parents=True,exist_ok=True); figures.mkdir(parents=True,exist_ok=True)
    table.to_csv(output/f"{target}_feature_selection.csv",index=False)
    (output/f"{target}_selected_features.json").write_text(__import__("json").dumps(selected,indent=2,default=str),encoding="utf-8")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    metric="validation_mae" if task=="regression" else "validation_average_precision"
    if metric in table:
        order=table.sort_values(metric,ascending=task=="regression",na_position="last")
        fig,ax=plt.subplots(figsize=(9,5),facecolor="#FAFAF8"); ax.barh(order.selector,order[metric],color="#C7B9E8"); ax.set(xlabel=metric.replace("_"," "),title=f"{target}: training-only feature selection variants"); fig.tight_layout(); fig.savefig(figures/f"{target}-feature-selection.png",dpi=180); plt.close(fig)
    return table,selected
