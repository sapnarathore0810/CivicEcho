"""Purged temporal optimization and development-only model comparison."""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import (ElasticNet, HuberRegressor, LogisticRegression,
                                  QuantileRegressor, Ridge, SGDClassifier, SGDRegressor)
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, StandardScaler

from src.advanced_features import (CATEGORICAL, CREATED, FEATURES, NUMERIC, ROOT,
                                   load_enriched_split)
from src.classification_metrics import binary_metrics
from src.feature_selection import make_advanced_preprocessor
from src.regression_metrics import calculate_regression_metrics
from src.temporal_validation import purged_temporal_folds
from src.preparation import make_preprocessor
from src.regression import INPUTS as ORIGINAL_INPUTS

REPORT=ROOT/"reports/optimization"
FIG=ROOT/"reports/figures/optimization"
MODEL=ROOT/"models/optimized"
SEED=42


class CategoryMedianRegressor(BaseEstimator,RegressorMixin):
    """Training-only category or category/borough median with fallback."""
    def __init__(self, use_borough: bool=True): self.use_borough=use_borough
    def fit(self,x,y):
        frame=pd.DataFrame(x).reset_index(drop=True); target=np.asarray(y,float)
        self.global_median_=float(np.median(target))
        self.category_medians_=pd.Series(target).groupby(frame["complaint_type"].astype("string")).median().to_dict()
        if self.use_borough:
            self.pair_medians_=pd.DataFrame({"category":frame.complaint_type.astype("string"),"borough":frame.borough.astype("string"),"target":target}).groupby(["category","borough"]).target.median().to_dict()
        else: self.pair_medians_={}
        return self
    def predict(self,x):
        frame=pd.DataFrame(x); values=[]
        for category,borough in zip(frame["complaint_type"].astype("string"),frame.get("borough",pd.Series([pd.NA]*len(frame))).astype("string")):
            pair=self.pair_medians_.get((category,borough),np.nan)
            cat=self.category_medians_.get(category,np.nan)
            values.append(pair if pd.notna(pair) else cat if pd.notna(cat) else self.global_median_)
        return np.asarray(values,float)


class SeededSubsetSVR(BaseEstimator,RegressorMixin):
    """Kernel SVR fitted on a reproducible training-only fold subset."""
    def __init__(self,kernel:str="rbf",C:float=1.,epsilon:float=.1,subset_size:int=2000,random_state:int=42):
        self.kernel=kernel; self.C=C; self.epsilon=epsilon; self.subset_size=subset_size; self.random_state=random_state
    def fit(self,x,y):
        from scipy import sparse
        n=x.shape[0]; take=min(self.subset_size,n); rng=np.random.default_rng(self.random_state); self.subset_indices_=np.sort(rng.choice(n,take,replace=False))
        self.model_=SVR(kernel=self.kernel,C=self.C,epsilon=self.epsilon,gamma="scale")
        fit_x=x[self.subset_indices_] if sparse.issparse(x) else np.asarray(x)[self.subset_indices_]
        self.model_.fit(fit_x,np.asarray(y,float)[self.subset_indices_]); return self
    def predict(self,x): return self.model_.predict(x)


def _ensure():
    for path in (REPORT,FIG,MODEL): path.mkdir(parents=True,exist_ok=True)


def _folds(frame,target):
    ordered,folds,summary=purged_temporal_folds(frame,target,3)
    return ordered,folds,summary


def _search(name,pipe,grid,train,y,folds,scoring):
    started=time.perf_counter()
    search=GridSearchCV(pipe,grid,cv=folds,scoring=scoring,refit=True,n_jobs=1,return_train_score=True,error_score="raise")
    search.fit(train,y)
    return search,time.perf_counter()-started


def _reg_result(name,model,train,val,cv_mean,cv_std,fit_seconds,config,search_seconds=np.nan):
    y_train=train.resolution_hours.to_numpy(float); y_val=val.resolution_hours.to_numpy(float)
    pred_train=np.maximum(np.asarray(model.predict(train),float),0)
    predict_start=time.perf_counter(); raw_val=np.asarray(model.predict(val),float); prediction_seconds=time.perf_counter()-predict_start
    pred_val=np.maximum(raw_val,0)
    m=calculate_regression_metrics(y_val,pred_val)
    return {"model_name":name,"family":"stage4_optimized","configuration":json.dumps(config,default=str,sort_keys=True),
            "training_sample_size":len(train),"validation_sample_size":len(val),"cv_mae_mean":float(cv_mean),"cv_mae_std":float(cv_std),
            "training_mae_nonnegative":float(np.mean(np.abs(y_train-pred_train))),"validation_mae":m["mae"],"validation_rmse":m["rmse"],
            "validation_r2":m["r2"],"validation_median_absolute_error":m["median_absolute_error"],"negative_raw_prediction_count":int((np.asarray(model.predict(val),float)<0).sum()),
            "training_time_seconds":fit_seconds,"search_elapsed_seconds":search_seconds,"prediction_time_seconds":prediction_seconds,"limitations":"Development validation only; nonnegative postprocessing is frozen and applied during inference."}


def optimize_regression() -> pd.DataFrame:
    """Compare train-only medians and bounded MAE searches on purged folds."""
    _ensure(); train=load_enriched_split("resolution_hours","train"); val=load_enriched_split("resolution_hours","validation")
    ordered,folds,fold_summary=_folds(train,"resolution_hours"); y=ordered.resolution_hours.to_numpy(float)
    fold_summary.to_csv(REPORT/"regression_temporal_cv_folds.csv",index=False)
    rows=[]; fitted={}
    original_pre=make_preprocessor(["month","day_of_week","hour","is_weekend","prior_similar_count"],["complaint_type","borough","season"])
    baseline_specs=[("global_median",False), ("category_median",False), ("category_borough_median",True)]
    for name,use_borough in baseline_specs:
        xcols=["complaint_type","borough"] if use_borough else ["complaint_type"]
        fold_mae=[]
        for tr,va in folds:
            if name=="global_median": fold_prediction=np.full(len(va),np.median(y[tr]))
            else:
                sub=CategoryMedianRegressor(use_borough).fit(ordered.iloc[tr][xcols],y[tr])
                fold_prediction=sub.predict(ordered.iloc[va][xcols])
            fold_mae.append(float(np.mean(np.abs(y[va]-fold_prediction))))
        if name=="global_median": fitted[name]=float(np.median(y)); pred_train=np.full(len(train),fitted[name]); pred_val=np.full(len(val),fitted[name]); model=None
        else:
            model=CategoryMedianRegressor(use_borough).fit(train[xcols],train.resolution_hours); fitted[name]=model
            pred_train=model.predict(train[xcols]); pred_val=model.predict(val[xcols])
        m=calculate_regression_metrics(val.resolution_hours,np.maximum(pred_val,0))
        rows.append({"model_name":name,"family":"baseline","configuration":json.dumps({"fallback":"category then global" if use_borough else "global"}),
                     "training_sample_size":len(train),"validation_sample_size":len(val),"cv_mae_mean":float(np.mean(fold_mae)),"cv_mae_std":float(np.std(fold_mae,ddof=1)),
                     "training_mae_nonnegative":float(np.mean(np.abs(train.resolution_hours-pred_train))),"validation_mae":m["mae"],"validation_rmse":m["rmse"],"validation_r2":m["r2"],
                     "validation_median_absolute_error":m["median_absolute_error"],"negative_raw_prediction_count":0,"training_time_seconds":0.,"limitations":"Median statistics fit on eligible training rows only."})
    advanced_pre=make_advanced_preprocessor(train)
    candidates=[
        ("Ridge-enhanced",Pipeline([("preprocessor",advanced_pre),("model",Ridge())]),{"model__alpha":[1.,10.,100.]}),
        ("DecisionTree-enhanced",Pipeline([("preprocessor",advanced_pre),("model",DecisionTreeRegressor(random_state=SEED))]),{"model__max_depth":[5,10,15],"model__min_samples_leaf":[20,100]}),
        ("SGDRegressor-enhanced",Pipeline([("preprocessor",advanced_pre),("model",SGDRegressor(random_state=SEED,max_iter=2500,tol=1e-4))]),{"model__loss":["squared_error","huber"],"model__alpha":[.0001,.001]}),
        ("Huber-original",Pipeline([("preprocessor",original_pre),("model",HuberRegressor(max_iter=300))]),{"model__alpha":[.0001,.01]}),
        ("QuantileMedian-original",Pipeline([("preprocessor",original_pre),("model",QuantileRegressor(quantile=.5,solver="highs",alpha=.01))]),{"model__alpha":[.001,.1]}),
        ("KNN-original",Pipeline([("preprocessor",original_pre),("model",KNeighborsRegressor(n_jobs=1))]),{"model__n_neighbors":[15,31],"model__weights":["distance"]}),
        ("SVR-rbf-subset",Pipeline([("preprocessor",advanced_pre),("model",SeededSubsetSVR(kernel="rbf",subset_size=2000,random_state=SEED))]),{}),
        ("SVR-linear-subset",Pipeline([("preprocessor",advanced_pre),("model",SeededSubsetSVR(kernel="linear",subset_size=2000,random_state=SEED))]),{}),
        ("Ridge-log1p-original",Pipeline([("preprocessor",original_pre),("model",TransformedTargetRegressor(regressor=Ridge(alpha=10),func=np.log1p,inverse_func=np.expm1))]),{}),
    ]
    for name,pipe,grid in candidates:
        ordered,folds,_=_folds(train,"resolution_hours")
        # Original inputs and enhanced inputs are both available from the same raw-aligned rows.
        xcols=FEATURES if "enhanced" in name or name.startswith("SVR-") else ORIGINAL_INPUTS
        search,elapsed=_search(name,pipe,grid,ordered[xcols],ordered.resolution_hours.to_numpy(float),folds,"neg_mean_absolute_error")
        estimator=search.best_estimator_
        validation_view=val[xcols]
        row=_reg_result(name,estimator,train,val,-search.best_score_,search.cv_results_["std_test_score"][search.best_index_]*-1,search.cv_results_["mean_fit_time"][search.best_index_],search.best_params_,elapsed)
        row["cv_mae_std"]=float(search.cv_results_["std_test_score"][search.best_index_])
        rows.append(row); fitted[name]=estimator
        joblib.dump(estimator,MODEL/f"{name.lower().replace('-','_')}.joblib",compress=3)
    # Existing Stage 2 best fitted regressor is evaluated on its original validation contract.
    from src.regression import MODEL_DIR as STAGE2_MODEL_DIR
    from src.regression_metrics import calculate_regression_metrics as metrics_fn
    stage2=joblib.load(STAGE2_MODEL_DIR/"linear_log1p_target.joblib")
    pred=np.maximum(stage2.predict(val),0); m=metrics_fn(val.resolution_hours,pred)
    rows.append({"model_name":"Stage2-log1p-linear-reference","family":"existing_reference","configuration":"existing Stage 2 artifact","training_sample_size":len(train),"validation_sample_size":len(val),"cv_mae_mean":np.nan,"cv_mae_std":np.nan,"training_mae_nonnegative":np.nan,"validation_mae":m["mae"],"validation_rmse":m["rmse"],"validation_r2":m["r2"],"validation_median_absolute_error":m["median_absolute_error"],"negative_raw_prediction_count":int((stage2.predict(val)<0).sum()),"training_time_seconds":0,"limitations":"Uses original Stage 2 schema and validation partition."})
    result=pd.DataFrame(rows).sort_values("validation_mae"); result.to_csv(REPORT/"regression_optimization_comparison.csv",index=False)
    result.to_json(REPORT/"regression_optimization_comparison.json",orient="records",indent=2)
    # Save fitted baselines explicitly for later final candidate selection.
    joblib.dump(fitted["category_median"],MODEL/"category_median.joblib",compress=3)
    joblib.dump(fitted["category_borough_median"],MODEL/"category_borough_median.joblib",compress=3)
    _plot_regression_comparison(result)
    return result


def _plot_regression_comparison(rows):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,5),facecolor="#FAFAF8"); order=rows.sort_values("validation_mae",ascending=False); ax.barh(order.model_name,order.validation_mae,color="#A8C9F0"); ax.set(xlabel="Validation MAE (hours)",title="Stage 4 regression optimization"); fig.tight_layout(); fig.savefig(FIG/"regression-validation-mae.png",dpi=180); plt.close(fig)


def optimize_classification(target: str) -> pd.DataFrame:
    """Small GridSearchCV searches with per-fold train-fit preprocessing."""
    if target not in {"delayed","recurrence_30d"}: raise ValueError(target)
    _ensure(); train=load_enriched_split(target,"train").sort_values(CREATED,kind="stable"); val=load_enriched_split(target,"validation")
    horizon=pd.Timedelta(days=30) if target=="recurrence_30d" else pd.Timedelta(0)
    calibration_start=train.iloc[int(len(train)*.80)][CREATED]
    development_train=train.loc[(train[CREATED]<calibration_start)&((train["closed_date"]+horizon)<=calibration_start)].copy()
    calibration_reserve=train.loc[(train[CREATED]>=calibration_start)&((train["closed_date"]+horizon)<=val[CREATED].min())].copy()
    if len(development_train)<1000 or calibration_reserve[target].nunique()<2: raise ValueError(f"Insufficient separated calibration rows for {target}")
    ordered,folds,fold_summary=_folds(development_train,target); fold_summary.to_csv(REPORT/f"{target}_temporal_cv_folds.csv",index=False)
    y=ordered[target].to_numpy(int); x=ordered[FEATURES]; xv=val[FEATURES]; yv=val[target].to_numpy(int)
    specs=[
        ("LogisticRegression",Pipeline([("preprocessor",make_advanced_preprocessor(development_train)),("model",LogisticRegression(solver="liblinear",max_iter=1500,random_state=SEED))]),{"model__C":[.1,1.,10.],"model__penalty":["l2"],"model__class_weight":[None,"balanced"]}),
        ("DecisionTreeClassifier",Pipeline([("preprocessor",make_advanced_preprocessor(development_train)),("model",DecisionTreeClassifier(random_state=SEED))]),{"model__criterion":["gini","entropy"],"model__max_depth":[10,15],"model__min_samples_leaf":[20,100]}),
        ("MultinomialNB",Pipeline([("preprocessor",make_advanced_preprocessor(development_train,nonnegative=True)),("model",__import__("sklearn.naive_bayes",fromlist=["MultinomialNB"]).MultinomialNB())]),{"model__alpha":[.3,1.,3.]}),
        ("SGDClassifier",Pipeline([("preprocessor",make_advanced_preprocessor(development_train)),("model",SGDClassifier(loss="log_loss",penalty="l2",max_iter=2000,tol=1e-4,random_state=SEED))]),{"model__alpha":[.0001,.001],"model__class_weight":[None,"balanced"]}),
        ("LinearSVC",Pipeline([("preprocessor",make_advanced_preprocessor(development_train)),("model",LinearSVC(dual="auto",max_iter=5000,random_state=SEED))]),{"model__C":[.1,1.],"model__class_weight":[None,"balanced"]}),
    ]
    results=[]; estimators={}
    for name,pipe,grid in specs:
        search,elapsed=_search(name,pipe,grid,x,y,folds,"average_precision")
        estimator=search.best_estimator_; pred=estimator.predict(xv)
        probability=estimator.predict_proba(xv)[:,1] if hasattr(estimator,"predict_proba") else None
        score=probability if probability is not None else estimator.decision_function(xv)
        m=binary_metrics(yv,pred,score,probability)
        results.append({"target":target,"model_name":name,"best_parameters":json.dumps(search.best_params_,sort_keys=True),"cv_average_precision_mean":float(search.best_score_),"cv_average_precision_std":float(search.cv_results_["std_test_score"][search.best_index_]),"training_rows":len(development_train),"calibration_reserve_rows":len(calibration_reserve),"validation_rows":len(val),"training_fit_end":str(development_train[CREATED].max()),"calibration_start":str(calibration_reserve[CREATED].min()),"calibration_label_available_max":str((calibration_reserve["closed_date"]+horizon).max()),"validation_start":str(val[CREATED].min()),"validation_average_precision":m["average_precision"],"validation_roc_auc":m["roc_auc"],"validation_f1":m["f1"],"validation_balanced_accuracy":m["balanced_accuracy"],"validation_brier_score":m["brier_score"],"probability_available":probability is not None,"search_seconds":elapsed,"selected_features":"full Stage 4 engineered schema","limitations":"Three purged temporal folds; final 20% of training rows reserved for a separate calibration fit and not used in base-model fitting or search."})
        estimators[name]=estimator; joblib.dump(estimator,MODEL/f"{target}_{name.lower()}.joblib",compress=3)
    table=pd.DataFrame(results).sort_values("cv_average_precision_mean",ascending=False)
    table.to_csv(REPORT/f"{target}_classification_optimization.csv",index=False); table.to_json(REPORT/f"{target}_classification_optimization.json",orient="records",indent=2)
    joblib.dump(estimators,MODEL/f"{target}_optimization_candidates.joblib",compress=3)
    return table


def optimize_all_classification() -> dict:
    return {target:optimize_classification(target) for target in ("delayed","recurrence_30d")}


def make_smotenc_logistic(frame: pd.DataFrame):
    """Keep raw categorical columns categorical through SMOTENC, then one-hot encode."""
    from imblearn.over_sampling import SMOTENC
    from imblearn.pipeline import Pipeline as ImbPipeline
    num=[c for c in NUMERIC if c in frame]; cats=[c for c in CATEGORICAL if c in frame]
    numeric=Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler())])
    categorical=Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("ordinal",OrdinalEncoder(handle_unknown="use_encoded_value",unknown_value=-1))])
    pre=ColumnTransformer([("numeric",numeric,num),("categorical",categorical,cats)],sparse_threshold=0)
    cat_indices=list(range(len(num),len(num)+len(cats)))
    post=ColumnTransformer([("numeric","passthrough",list(range(len(num)))),("categorical",OneHotEncoder(handle_unknown="ignore",min_frequency=10,sparse_output=True),cat_indices)],sparse_threshold=.25)
    sampler=SMOTENC(categorical_features=cat_indices,random_state=SEED,k_neighbors=3)
    return ImbPipeline([("preprocessor",pre),("smotenc",sampler),("onehot",post),("model",LogisticRegression(C=1,solver="liblinear",max_iter=1500,random_state=SEED))])


def optimize_imbalance(target: str) -> pd.DataFrame:
    """Compare imbalance strategies inside each purged temporal training fold."""
    from imblearn.over_sampling import RandomOverSampler
    from imblearn.under_sampling import RandomUnderSampler
    from imblearn.pipeline import Pipeline as ImbPipeline
    from sklearn.linear_model import LogisticRegression
    if target not in {"delayed","recurrence_30d"}: raise ValueError(target)
    _ensure(); train=load_enriched_split(target,"train"); val=load_enriched_split(target,"validation")
    ordered,folds,summary=_folds(train,target); summary.to_csv(REPORT/f"{target}_imbalance_temporal_folds.csv",index=False)
    x=ordered[FEATURES]; y=ordered[target].to_numpy(int); xv=val[FEATURES]; yv=val[target].to_numpy(int)
    plain=make_advanced_preprocessor(train)
    specs={
        "original":ImbPipeline([("preprocessor",plain),("model",LogisticRegression(C=1,solver="liblinear",max_iter=1500,random_state=SEED))]),
        "class_weight_balanced":ImbPipeline([("preprocessor",plain),("model",LogisticRegression(C=1,class_weight="balanced",solver="liblinear",max_iter=1500,random_state=SEED))]),
        "random_oversampling":ImbPipeline([("preprocessor",plain),("resample",RandomOverSampler(random_state=SEED)),("model",LogisticRegression(C=1,solver="liblinear",max_iter=1500,random_state=SEED))]),
        "random_undersampling":ImbPipeline([("preprocessor",plain),("resample",RandomUnderSampler(random_state=SEED)),("model",LogisticRegression(C=1,solver="liblinear",max_iter=1500,random_state=SEED))]),
        "SMOTENC":make_smotenc_logistic(train),
    }
    rows=[]
    for name,pipe in specs.items():
        started=time.perf_counter(); cv=GridSearchCV(pipe,{},cv=folds,scoring="average_precision",refit=True,n_jobs=1,error_score="raise",return_train_score=True).fit(x,y); elapsed=time.perf_counter()-started
        model=cv.best_estimator_; prob=model.predict_proba(xv)[:,1]; pred=(prob>=.5).astype(int); metrics=binary_metrics(yv,pred,prob,prob)
        limitation={"original":"Original class distribution; no resampling.","class_weight_balanced":"Class weights are fit within each temporal fold; no rows are resampled.","random_oversampling":"Random oversampling is fit only inside each temporal fold's training rows.","random_undersampling":"Random undersampling is fit only inside each temporal fold's training rows.","SMOTENC":"SMOTENC keeps encoded categories discrete and generates synthetic rows only inside each temporal fold's training rows."}[name]
        rows.append({"target":target,"strategy":name,"cv_average_precision_mean":float(cv.best_score_),"cv_average_precision_std":float(cv.cv_results_["std_test_score"][0]),"validation_average_precision":metrics["average_precision"],"validation_balanced_accuracy":metrics["balanced_accuracy"],"validation_precision":metrics["precision"],"validation_recall":metrics["recall"],"validation_f1":metrics["f1"],"training_rows":len(train),"validation_rows":len(val),"elapsed_seconds":elapsed,"resampling_inside_temporal_folds":name in {"random_oversampling","random_undersampling","SMOTENC"},"limitations":limitation})
        joblib.dump(model,MODEL/f"{target}_imbalance_{name.lower()}.joblib",compress=3)
    rows.append({"target":target,"strategy":"SMOTE_not_run","cv_average_precision_mean":np.nan,"cv_average_precision_std":np.nan,"validation_average_precision":np.nan,"validation_balanced_accuracy":np.nan,"validation_precision":np.nan,"validation_recall":np.nan,"validation_f1":np.nan,"training_rows":len(train),"validation_rows":len(val),"elapsed_seconds":0.,"resampling_inside_temporal_folds":False,"limitations":"SMOTE was excluded because the selected input schema mixes continuous counts with high-cardinality categorical one-hot features; synthetic fractional category indicators would be invalid. SMOTENC is evaluated with categorical values kept discrete."})
    table=pd.DataFrame(rows).sort_values("cv_average_precision_mean",ascending=False); table.to_csv(REPORT/f"{target}_imbalance_optimization.csv",index=False)
    return table

