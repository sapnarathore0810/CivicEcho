"""Stage 3 leakage-aware binary and multiclass classification experiments."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.naive_bayes import BernoulliNB, GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier, plot_tree

from src.preparation import CREATED, CLOSED, make_preprocessor
from src.regression import CATEGORICAL, FORBIDDEN, INPUTS, NUMERIC, PROCESSED, ROOT
from src.classification_metrics import binary_metrics, multiclass_metrics

MODEL_ROOT = ROOT / "models/classification"
REPORT_ROOT = ROOT / "reports/classification"
FIG_ROOT = ROOT / "reports/figures/classification"
SEED = 42
PALETTE = ["#A8C9F0", "#C7B9E8", "#A9DCCB", "#F2C6B8", "#F0D88B", "#B9D7E8"]
TARGETS = ("delayed", "recurrence_30d")
TARGET_LABELS = {
    "delayed": {0: "Not delayed", 1: "Delayed"},
    "recurrence_30d": {0: "No observed repeat report", 1: "Observed repeat report"},
}


@dataclass
class BinaryData:
    target: str
    train: pd.DataFrame
    validation: pd.DataFrame
    y_train: np.ndarray
    y_validation: np.ndarray
    x_train: np.ndarray
    x_validation: np.ndarray
    feature_names: list[str]
    preprocessor: Any


class PreparedClassifier:
    """Serialized preprocessing and classifier with raw-frame prediction methods."""
    def __init__(self, preprocessor, model, feature_columns, class_mapping, score_kind):
        self.preprocessor = preprocessor
        self.model = model
        self.feature_columns = list(feature_columns)
        self.class_mapping = dict(class_mapping)
        self.score_kind = score_kind

    def _transform(self, frame):
        return self.preprocessor.transform(frame[self.feature_columns])

    def predict(self, frame):
        return np.asarray(self.model.predict(self._transform(frame)), dtype=int)

    def predict_proba(self, frame):
        if not hasattr(self.model, "predict_proba"):
            raise AttributeError("This classifier exposes decision scores, not probabilities")
        return np.asarray(self.model.predict_proba(self._transform(frame)), dtype=float)

    def decision_function(self, frame):
        if not hasattr(self.model, "decision_function"):
            raise AttributeError("This classifier does not expose a decision function")
        return np.asarray(self.model.decision_function(self._transform(frame)), dtype=float)


class NumpyBinaryLogistic:
    """Binary logistic regression trained with batch gradient descent."""
    def __init__(self, learning_rate=.1, epochs=120, l2=1e-3):
        self.learning_rate, self.epochs, self.l2 = float(learning_rate), int(epochs), float(l2)

    @staticmethod
    def sigmoid(values):
        values = np.clip(np.asarray(values, dtype=float), -35, 35)
        return 1.0 / (1.0 + np.exp(-values))

    def fit(self, x, y):
        matrix, target = np.asarray(x, dtype=float), np.asarray(y, dtype=float).reshape(-1)
        self.coef_ = np.zeros(matrix.shape[1], dtype=float)
        self.intercept_ = 0.0
        self.loss_curve_ = []
        self.converged_ = False
        for _ in range(self.epochs):
            probability = self.sigmoid(matrix @ self.coef_ + self.intercept_)
            error = probability - target
            self.coef_ -= self.learning_rate * ((matrix.T @ error) / len(target) + self.l2 * self.coef_)
            self.intercept_ -= self.learning_rate * float(error.mean())
            logits = np.clip(matrix @ self.coef_ + self.intercept_, -35, 35)
            self.loss_curve_.append(float(np.mean(np.logaddexp(0, logits) - target * logits)))
            if len(self.loss_curve_) >= 6 and max(abs(v) for v in np.diff(self.loss_curve_[-6:])) < 1e-6:
                self.converged_ = True
                break
        return self

    def predict_proba(self, x):
        probability = self.sigmoid(np.asarray(x, dtype=float) @ self.coef_ + self.intercept_)
        return np.column_stack([1-probability, probability])

    def predict(self, x):
        return (self.predict_proba(x)[:, 1] > .5).astype(int)


def ensure_dirs():
    for path in (MODEL_ROOT / "delay", MODEL_ROOT / "recurrence", MODEL_ROOT / "multiclass", REPORT_ROOT, FIG_ROOT):
        path.mkdir(parents=True, exist_ok=True)


def _feature_columns(frame):
    return [column for column in INPUTS if column in frame]


def audit_classification_inputs() -> dict:
    """Verify binary labels and label availability using training/validation only."""
    audit = {"final_test_loaded": False, "delay_threshold_training_median_hours": None, "targets": {}}
    duration_train = pd.read_csv(PROCESSED / "resolution_hours_train.csv", usecols=["unique_key", "resolution_hours"])
    threshold = float(duration_train.resolution_hours.median())
    delay_train = pd.read_csv(PROCESSED / "delayed_train.csv", usecols=["unique_key", "resolution_hours", "delayed"])
    delay_validation = pd.read_csv(PROCESSED / "delayed_validation.csv", usecols=["unique_key", "resolution_hours", "delayed"])
    for frame in (delay_train, delay_validation):
        if frame.delayed.isna().any() or not set(frame.delayed.unique()).issubset({0, 1}):
            raise AssertionError("Delay split has missing or non-binary labels")
        expected = (frame.resolution_hours > threshold).astype(int)
        if not np.array_equal(frame.delayed.to_numpy(dtype=int), expected.to_numpy(dtype=int)):
            raise AssertionError("Delay labels do not use the eligible training median")
    audit["delay_threshold_training_median_hours"] = threshold
    audit["targets"]["delayed"] = {"train_rows": len(delay_train), "validation_rows": len(delay_validation),
                                     "train_counts": delay_train.delayed.value_counts().sort_index().to_dict(),
                                     "validation_counts": delay_validation.delayed.value_counts().sort_index().to_dict()}
    for target in TARGETS:
        train = pd.read_csv(PROCESSED / f"{target}_train.csv", parse_dates=[CREATED, CLOSED])
        validation = pd.read_csv(PROCESSED / f"{target}_validation.csv", parse_dates=[CREATED, CLOSED])
        for frame in (train, validation):
            if frame[target].isna().any() or not set(frame[target].unique()).issubset({0, 1}):
                raise AssertionError(f"{target} split contains unknown or invalid supervised labels")
        if not train[CREATED].max() < validation[CREATED].min():
            raise AssertionError(f"{target} split is not chronological")
        horizon = pd.Timedelta(days=30) if target == "recurrence_30d" else pd.Timedelta(0)
        if not (train[CLOSED] + horizon).le(validation[CREATED].min()).all():
            raise AssertionError(f"{target} training labels were unavailable by validation boundary")
        if set(train.unique_key).intersection(validation.unique_key):
            raise AssertionError(f"{target} training and validation rows overlap")
        for split, frame in (("train", train), ("validation", validation)):
            x = pd.read_csv(PROCESSED / f"{target}_X_{split}.csv")
            if len(x) != len(frame) or x.isna().any().any():
                raise AssertionError(f"{target} feature/label alignment or imputation check failed")
            if set(FORBIDDEN).intersection(x.columns):
                raise AssertionError("A forbidden source field was used as a model input")
        counts = {int(k): int(v) for k, v in train[target].value_counts().sort_index().items()}
        val_counts = {int(k): int(v) for k, v in validation[target].value_counts().sort_index().items()}
        audit["targets"][target] = {"train_rows": len(train), "validation_rows": len(validation),
                                    "train_counts": counts, "validation_counts": val_counts,
                                    "train_prevalence": float(train[target].mean()),
                                    "validation_prevalence": float(validation[target].mean()),
                                    "train_created_max": str(train[CREATED].max()),
                                    "validation_created_min": str(validation[CREATED].min()),
                                    "training_label_available_max": str((train[CLOSED] + horizon).max())}
    return audit


def load_binary_data(target: str) -> BinaryData:
    if target not in TARGETS:
        raise ValueError(f"Unsupported binary target {target!r}")
    train = pd.read_csv(PROCESSED / f"{target}_train.csv", parse_dates=[CREATED, CLOSED])
    validation = pd.read_csv(PROCESSED / f"{target}_validation.csv", parse_dates=[CREATED, CLOSED])
    columns = _feature_columns(train)
    if set(FORBIDDEN).intersection(columns):
        raise AssertionError("Target, ID, or post-submission field found in inputs")
    numeric = [c for c in NUMERIC if c in columns]
    categorical = [c for c in CATEGORICAL if c in columns]
    prep = make_preprocessor(numeric, categorical)
    x_train = np.asarray(prep.fit_transform(train[columns]), dtype=float)
    x_validation = np.asarray(prep.transform(validation[columns]), dtype=float)
    if not np.isfinite(x_train).all() or not np.isfinite(x_validation).all():
        raise AssertionError("Classification features must be finite after preprocessing")
    return BinaryData(target, train, validation, train[target].to_numpy(dtype=int),
                      validation[target].to_numpy(dtype=int), x_train, x_validation,
                      prep.get_feature_names_out().tolist(), prep)


def _probability_scores(model, x):
    if hasattr(model, "predict_proba"):
        probabilities = np.asarray(model.predict_proba(x), dtype=float)
        if probabilities.ndim == 2:
            pos_col = list(model.classes_).index(1) if hasattr(model, "classes_") and 1 in model.classes_ else probabilities.shape[1]-1
            positive = probabilities[:, pos_col]
        else:
            positive = probabilities.reshape(-1)
        return positive, positive, "probability"
    if hasattr(model, "decision_function"):
        decision = np.asarray(model.decision_function(x), dtype=float).reshape(-1)
        return None, decision, "decision_score"
    return None, None, "class_only"


def _binary_row(data: BinaryData, name: str, family: str, model, configuration: dict,
                fit_seconds: float, predict_seconds: float, train_index=None, limitation=""):
    train_idx = np.arange(len(data.y_train)) if train_index is None else np.asarray(train_index, dtype=int)
    train_pred = np.asarray(model.predict(data.x_train[train_idx]), dtype=int)
    start = time.perf_counter(); val_pred = np.asarray(model.predict(data.x_validation), dtype=int); predict_seconds = time.perf_counter()-start
    val_probability, val_score, score_type = _probability_scores(model, data.x_validation)
    train_probability, train_score, _ = _probability_scores(model, data.x_train[train_idx])
    metrics = binary_metrics(data.y_validation, val_pred, val_score, val_probability)
    train_metrics = binary_metrics(data.y_train[train_idx], train_pred, train_score, train_probability)
    row = {"target": data.target, "model_name": name, "family": family,
           "configuration": json.dumps(configuration, sort_keys=True, default=str),
           "training_sample_size": len(data.y_train), "model_fit_sample_size": len(train_idx), "training_metric_sample_size": len(train_idx),
           "validation_sample_size": len(data.y_validation), "class_imbalance_strategy": configuration.get("class_imbalance_strategy", "original"),
           "training_accuracy": train_metrics["accuracy"], "validation_accuracy": metrics["accuracy"],
           "balanced_accuracy": metrics["balanced_accuracy"], "precision": metrics["precision"],
           "recall": metrics["recall"], "specificity": metrics["specificity"], "f1": metrics["f1"],
           "f_beta_2": metrics["f_beta_2"], "macro_f1": metrics["macro_f1"], "weighted_f1": metrics["weighted_f1"],
           "mcc": metrics["mcc"], "roc_auc": metrics["roc_auc"], "average_precision": metrics["average_precision"],
           "precision_recall_auc": metrics["precision_recall_auc"], "log_loss": metrics["log_loss"],
           "brier_score": metrics["brier_score"], "positive_prevalence": metrics["positive_prevalence"],
           "true_positives": metrics["true_positives"], "true_negatives": metrics["true_negatives"],
           "false_positives": metrics["false_positives"], "false_negatives": metrics["false_negatives"],
           "probability_available": val_probability is not None, "score_type": score_type,
           "training_time_seconds": float(fit_seconds), "prediction_time_seconds": float(predict_seconds),
           "limitations": limitation}
    score_table = pd.DataFrame({"unique_key": data.validation.unique_key.to_numpy(), "y_true": data.y_validation,
                                "y_pred": val_pred, "ranking_score": val_score if val_score is not None else np.nan,
                                "probability": val_probability if val_probability is not None else np.nan})
    return row, score_table


def _save_binary_results(target: str, rows: list[dict], scores: dict[str, pd.DataFrame]):
    ensure_dirs()
    path = REPORT_ROOT / f"{target}_model_comparison.csv"
    incoming = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        old = old.loc[~old.family.isin(incoming.family.unique())]
        incoming = pd.concat([old, incoming], ignore_index=True)
    incoming.to_csv(path, index=False)
    incoming.to_json(REPORT_ROOT / f"{target}_model_comparison.json", orient="records", indent=2)
    score_path = REPORT_ROOT / f"validation_scores_{target}.csv"
    if score_path.exists():
        old_scores = pd.read_csv(score_path)
        old_scores = old_scores.loc[~old_scores.model_name.isin(scores)]
        score_frame = pd.concat([old_scores, *[frame.assign(model_name=name) for name, frame in scores.items()]], ignore_index=True)
    else:
        score_frame = pd.concat([frame.assign(model_name=name) for name, frame in scores.items()], ignore_index=True)
    score_frame.to_csv(score_path, index=False)


def _save_classifier(target, name, prep, model, columns, score_type, configuration, class_mapping=None):
    folder = MODEL_ROOT / ("delay" if target == "delayed" else "recurrence")
    folder.mkdir(parents=True, exist_ok=True)
    artifact = PreparedClassifier(prep, model, columns, class_mapping or TARGET_LABELS[target], score_type)
    path = folder / f"{name}.joblib"
    joblib.dump(artifact, path, compress=3)
    metadata = {"artifact": path.name, "target": target, "target_definition": TARGET_LABELS[target],
                "input_features": list(columns), "training_size": len(pd.read_csv(PROCESSED / f"{target}_train.csv")),
                "feature_schema": prep.get_feature_names_out().tolist(), "score_type": score_type,
                "probability_available": score_type == "probability", "configuration": configuration,
                "final_test_used": False}
    path.with_suffix(".metadata.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")


def _append_coefficients(target, name, feature_names, coefficients, intercept):
    path = REPORT_ROOT / "classification_coefficients.json"
    current = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    current[f"{target}:{name}"] = {"intercept": float(np.asarray(intercept).reshape(-1)[0]),
                                   "coefficients": {str(k): float(v) for k, v in zip(feature_names, np.asarray(coefficients).reshape(-1))}}
    path.write_text(json.dumps(current, indent=2), encoding="utf-8")


def _decision_matrix(target, x_train, x_validation, feature_columns):
    numeric = [c for c in NUMERIC if c in feature_columns]
    categorical = [c for c in CATEGORICAL if c in feature_columns]
    prep = make_preprocessor(numeric, categorical)
    return prep, np.asarray(prep.fit_transform(x_train[feature_columns]), dtype=float), np.asarray(prep.transform(x_validation[feature_columns]), dtype=float)


def _class_counts(data: BinaryData):
    rows=[]
    for split,y in (("train",data.y_train),("validation",data.y_validation)):
        counts=pd.Series(y).value_counts().reindex([0,1],fill_value=0)
        for label,count in counts.items(): rows.append({"target":data.target,"split":split,"class":int(label),"class_name":TARGET_LABELS[data.target][int(label)],"count":int(count),"proportion":float(count/len(y))})
    return rows


def _record_distribution(target, data: BinaryData):
    path=REPORT_ROOT/"class_distribution.csv"; incoming=pd.DataFrame(_class_counts(data))
    if path.exists():
        old=pd.read_csv(path); old=old.loc[~((old.target==target)&old.split.isin(["train","validation"]))]; incoming=pd.concat([old,incoming],ignore_index=True)
    incoming.to_csv(path,index=False)
    joined=pd.concat([data.train.assign(split="train"),data.validation.assign(split="validation")],ignore_index=True)
    long=[]
    for column in ("complaint_type","borough"):
        if column not in joined: continue
        table=joined.groupby(["split",column,data.target],dropna=False).size().rename("count").reset_index()
        table=table.rename(columns={column:"group",data.target:"class"}); table.insert(0,"target",target); table.insert(1,"group_type",column)
        table["proportion_within_group"]=table["count"]/table.groupby(["split","group_type","group"])["count"].transform("sum")
        long.append(table)
    joined["month"] = pd.to_datetime(joined[CREATED],utc=True).dt.strftime("%Y-%m")
    table=joined.groupby(["split","month",data.target]).size().rename("count").reset_index().rename(columns={"month":"group",data.target:"class"})
    table.insert(0,"target",target); table.insert(1,"group_type","month")
    table["proportion_within_group"]=table["count"]/table.groupby(["split","group_type","group"])["count"].transform("sum")
    long.append(table)
    dist_path=REPORT_ROOT/f"{target}_group_class_distribution.csv"
    pd.concat(long,ignore_index=True).to_csv(dist_path,index=False)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    counts=pd.DataFrame(_class_counts(data)); pivot=counts.pivot(index="split",columns="class_name",values="count").fillna(0)
    fig,ax=plt.subplots(figsize=(7,4.5),facecolor="#FAFAF8"); pivot.plot(kind="bar",ax=ax,color=PALETTE[:2]); ax.set(title=f"{target}: eligible class counts",xlabel="Chronological partition",ylabel="Rows"); ax.tick_params(axis="x",rotation=0); fig.tight_layout(); fig.savefig(FIG_ROOT/f"{target}-class-distribution.png",dpi=180); plt.close(fig)
    for group_type in ("complaint_type","borough","month"):
        part=pd.concat(long,ignore_index=True).loc[lambda x:x.group_type.eq(group_type)]
        if part.empty: continue
        view=part.groupby(["split","group"]) ["count"].sum().unstack(0,fill_value=0)
        fig,ax=plt.subplots(figsize=(9,5),facecolor="#FAFAF8"); view.plot(kind="bar",ax=ax,color=PALETTE[:2]); ax.set(title=f"{target}: {group_type.replace('_',' ')} counts",xlabel=group_type.replace('_',' '),ylabel="Rows"); ax.tick_params(axis="x",rotation=25); fig.tight_layout(); fig.savefig(FIG_ROOT/f"{target}-{group_type}-distribution.png",dpi=180); plt.close(fig)


def _baseline(data: BinaryData):
    rows=[]; scores={}; models={}
    for strategy in ("most_frequent","prior","stratified"):
        model=DummyClassifier(strategy=strategy,random_state=SEED)
        start=time.perf_counter(); model.fit(data.x_train,data.y_train); fit=time.perf_counter()-start
        row,score=_binary_row(data,f"Dummy-{strategy}","baseline",model,{"strategy":strategy,"random_state":SEED},fit,0)
        rows.append(row); scores[row["model_name"]]=score; models[row["model_name"]]=model
    return rows,scores,models


def _fit_candidate(data, name, family, model, config, limitation="", train_indices=None):
    idx=np.arange(len(data.y_train)) if train_indices is None else np.asarray(train_indices,dtype=int)
    start=time.perf_counter(); model.fit(data.x_train[idx],data.y_train[idx]); fit=time.perf_counter()-start
    row,score=_binary_row(data,name,family,model,config,fit,0,train_index=idx,limitation=limitation)
    return row,score,model


def _class_resample(x,y,strategy):
    if strategy=="original": return x,y,np.arange(len(y))
    rng=np.random.default_rng(SEED); indices=[]
    groups={label:np.flatnonzero(y==label) for label in (0,1)}
    if strategy=="random_oversampling":
        largest=max(map(len,groups.values()))
        for label,values in groups.items(): indices.extend(values.tolist()); indices.extend(rng.choice(values,largest-len(values),replace=True).tolist())
    elif strategy=="random_undersampling":
        smallest=min(map(len,groups.values()))
        for values in groups.values(): indices.extend(rng.choice(values,smallest,replace=False).tolist())
    else: raise ValueError(strategy)
    indices=np.asarray(indices,dtype=int); rng.shuffle(indices)
    return x[indices],y[indices],indices


def run_binary_family(family: str) -> pd.DataFrame:
    """Train one binary classifier family for delay and recurrence separately."""
    if family not in {"baseline","logistic","knn","naive_bayes","tree","svm","sgd","imbalance"}:
        raise ValueError(f"Unknown binary family {family!r}")
    ensure_dirs()
    all_rows=[]
    for target in TARGETS:
        data=load_binary_data(target)
        _record_distribution(target,data)
        rows=[]; scores={}; artifacts={}
        if family=="baseline":
            rows,scores,models=_baseline(data)
            for name,model in models.items(): artifacts[name.lower().replace("-","_")]=(data.preprocessor,model,"probability",{"strategy":name})
        elif family=="logistic":
            candidates=[]
            for penalty in ("l1","l2"):
                for c_value in (.1,1.,10.):
                    model=LogisticRegression(C=c_value,penalty=penalty,solver="liblinear",max_iter=1500,random_state=SEED)
                    row,score,model=_fit_candidate(data,f"Logistic-{penalty}-C{c_value:g}",family,model,{"penalty":penalty,"C":c_value,"solver":"liblinear","class_imbalance_strategy":"original"})
                    row["configuration"]=json.dumps({"penalty":penalty,"C":c_value,"solver":"liblinear","iterations":int(np.max(model.n_iter_)),"converged":bool(np.max(model.n_iter_)<model.max_iter)})
                    rows.append(row); scores[row["model_name"]]=score; candidates.append((row["average_precision"],row,score,model))
                    _append_coefficients(target,row["model_name"],data.feature_names,model.coef_,model.intercept_)
            balanced=LogisticRegression(C=1,penalty="l2",solver="liblinear",class_weight="balanced",max_iter=1500,random_state=SEED)
            row,score,balanced=_fit_candidate(data,"Logistic-l2-C1-balanced",family,balanced,{"penalty":"l2","C":1,"solver":"liblinear","class_imbalance_strategy":"class_weight_balanced"})
            row["configuration"]=json.dumps({"penalty":"l2","C":1,"solver":"liblinear","class_weight":"balanced","iterations":int(np.max(balanced.n_iter_)),"converged":bool(np.max(balanced.n_iter_)<balanced.max_iter)})
            rows.append(row); scores[row["model_name"]]=score; candidates.append((row["average_precision"],row,score,balanced))
            best=max(candidates,key=lambda item:item[0] if np.isfinite(item[0]) else -1)
            artifacts["logistic_best"]=(data.preprocessor,best[3],"probability",json.loads(best[1]["configuration"]))
            # NumPy logistic on a seeded training-only subset.
            rng=np.random.default_rng(SEED); n=min(8000,len(data.y_train)); subset=np.sort(rng.choice(len(data.y_train),n,replace=False))
            model=NumpyBinaryLogistic(learning_rate=.1,epochs=120,l2=1e-3)
            row,score,model=_fit_candidate(data,"NumpyLogistic-GD",family,model,{"learning_rate":.1,"epochs_requested":120,"l2":1e-3,"training_subset":n},f"Training-only subset of {n:,} rows.",subset)
            row["configuration"]=json.dumps({"learning_rate":.1,"epochs_requested":120,"epochs_run":len(model.loss_curve_),"converged":model.converged_,"l2":1e-3,"training_subset":n},sort_keys=True)
            rows.append(row); scores[row["model_name"]]=score
            artifacts["numpy_logistic"]=(data.preprocessor,model,"probability",json.loads(row["configuration"]))
            _append_coefficients(target,row["model_name"],data.feature_names,model.coef_,model.intercept_)
            import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
            fig,ax=plt.subplots(figsize=(7,4.5),facecolor="#FAFAF8"); ax.plot(range(1,len(model.loss_curve_)+1),model.loss_curve_,color=PALETTE[1]); ax.set(title=f"{target} NumPy logistic loss",xlabel="Epoch",ylabel="Binary cross-entropy")
            fig.tight_layout(); fig.savefig(FIG_ROOT/f"{target}-numpy-logistic-loss.png",dpi=180); plt.close(fig)
        elif family=="knn":
            rows,scores,artifact_model=_run_knn(data,family)
            best_name=max(rows,key=lambda row:row["average_precision"] if np.isfinite(row["average_precision"]) else -1)
            config=json.loads(best_name["configuration"]); model=artifact_model[best_name["model_name"]]
            artifacts["knn_best"]=(data.preprocessor,model,"probability",config)
        elif family=="naive_bayes":
            rows,scores,artifacts=_run_naive_bayes(data,family)
        elif family=="tree":
            candidates=[]
            for criterion in ("gini","entropy"):
                for depth in (5,10,20,None):
                    model=DecisionTreeClassifier(criterion=criterion,max_depth=depth,min_samples_split=20,min_samples_leaf=10,random_state=SEED)
                    row,score,model=_fit_candidate(data,f"DecisionTree-{criterion}-depth{depth}",family,model,{"criterion":criterion,"max_depth":depth,"min_samples_split":20,"min_samples_leaf":10})
                    rows.append(row); scores[row["model_name"]]=score; candidates.append((row["average_precision"],row,model))
            best=max(candidates,key=lambda item:item[0] if np.isfinite(item[0]) else -1)
            artifacts["decision_tree_best"]=(data.preprocessor,best[2],"probability",json.loads(best[1]["configuration"]))
            _plot_tree_results(target,data,best[2],rows)
        elif family=="svm":
            candidates=[]
            for c_value in (.1,1.):
                for weighting in (None,"balanced"):
                    model=LinearSVC(C=c_value,class_weight=weighting,dual="auto",max_iter=5000,random_state=SEED)
                    cfg={"kernel":"linear","C":c_value,"class_weight":weighting,"score_type":"decision_function"}
                    row,score,model=_fit_candidate(data,f"LinearSVC-C{c_value:g}-{weighting or 'original'}",family,model,cfg)
                    rows.append(row); scores[row["model_name"]]=score; candidates.append((row["average_precision"],row,model,"linear"))
            rng=np.random.default_rng(SEED); n=min(2000,len(data.y_train)); subset=np.sort(rng.choice(len(data.y_train),n,replace=False))
            for kernel,params in (("poly",{"degree":2,"gamma":"scale"}),("rbf",{"gamma":"scale"})):
                model=SVC(kernel=kernel,C=1.,class_weight="balanced",**params)
                cfg={"kernel":kernel,"C":1.,"class_weight":"balanced",**params,"training_subset":n,"score_type":"decision_function"}
                row,score,model=_fit_candidate(data,f"SVC-{kernel}-C1",family,model,cfg,f"Kernel SVM trained on a seeded {n:,}-row subset.",subset)
                rows.append(row); scores[row["model_name"]]=score; candidates.append((row["average_precision"],row,model,kernel))
            best_by_kernel={}
            for candidate in candidates:
                key=candidate[3]
                if key not in best_by_kernel or candidate[0]>best_by_kernel[key][0]: best_by_kernel[key]=candidate
            for kernel,(_,row,model,_) in best_by_kernel.items(): artifacts[f"svm_{kernel}"]=(data.preprocessor,model,"decision_score",json.loads(row["configuration"]))
        elif family=="sgd":
            candidates=[]
            for loss in ("log_loss","hinge"):
                for alpha in (.0001,.001):
                    model=SGDClassifier(loss=loss,penalty="l2",alpha=alpha,max_iter=1500,tol=1e-4,random_state=SEED,average=True)
                    cfg={"loss":loss,"penalty":"l2","alpha":alpha,"iterations":None,"class_imbalance_strategy":"original"}
                    row,score,model=_fit_candidate(data,f"SGD-{loss}-alpha{alpha:g}",family,model,cfg)
                    row["configuration"]=json.dumps({**cfg,"iterations":int(model.n_iter_)},sort_keys=True)
                    rows.append(row); scores[row["model_name"]]=score; candidates.append((row["average_precision"],row,model))
            balanced=SGDClassifier(loss="log_loss",penalty="l2",alpha=.0001,class_weight="balanced",max_iter=1500,tol=1e-4,random_state=SEED,average=True)
            row,score,balanced=_fit_candidate(data,"SGD-log-loss-balanced",family,balanced,{"loss":"log_loss","alpha":.0001,"class_weight":"balanced"})
            row["configuration"]=json.dumps({"loss":"log_loss","alpha":.0001,"class_weight":"balanced","iterations":int(balanced.n_iter_)},sort_keys=True)
            rows.append(row); scores[row["model_name"]]=score; candidates.append((row["average_precision"],row,balanced))
            best=max(candidates,key=lambda item:item[0] if np.isfinite(item[0]) else -1)
            score_type="probability" if hasattr(best[2],"predict_proba") else "decision_score"
            artifacts["sgd_best"]=(data.preprocessor,best[2],score_type,json.loads(best[1]["configuration"]))
        elif family=="imbalance":
            candidates=[]
            for strategy in ("original","class_weight_balanced","random_oversampling","random_undersampling"):
                if strategy=="class_weight_balanced":
                    model=LogisticRegression(C=1,solver="liblinear",class_weight="balanced",max_iter=1500,random_state=SEED)
                    x_fit,y_fit,idx=data.x_train,data.y_train,np.arange(len(data.y_train))
                else:
                    model=LogisticRegression(C=1,solver="liblinear",max_iter=1500,random_state=SEED)
                    x_fit,y_fit,idx=_class_resample(data.x_train,data.y_train,strategy)
                start=time.perf_counter(); model.fit(x_fit,y_fit); fit=time.perf_counter()-start
                row,score=_binary_row(data,f"Logistic-imbalance-{strategy}",family,model,{"C":1,"strategy":strategy,"random_state":SEED},fit,0,train_index=idx)
                row["configuration"]=json.dumps({"C":1,"strategy":strategy,"random_state":SEED,"resampled_training_rows":len(y_fit)},sort_keys=True)
                rows.append(row); scores[row["model_name"]]=score; candidates.append((row["average_precision"],row,model))
            for _,row,model in candidates: artifacts["imbalance_"+row["model_name"].split("-")[-1]]=(data.preprocessor,model,"probability",json.loads(row["configuration"]))
        else:
            raise ValueError(family)

        _save_binary_results(target,rows,scores)
        folder = MODEL_ROOT / ("delay" if target=="delayed" else "recurrence")
        folder.mkdir(parents=True,exist_ok=True)
        for artifact_name,artifact in artifacts.items():
            prep,model,score_type,config,*used = artifact
            _save_classifier(target,artifact_name,prep,model,used[0] if used else _feature_columns(data.train),score_type,config)
        all_rows.extend(rows)
    return pd.DataFrame(all_rows).sort_values(["target","average_precision"],ascending=[True,False],na_position="last")


def _knn_probabilities(y, distances, indices, weights):
    labels=np.asarray(y,dtype=int)[indices]
    if weights=="uniform": return labels.mean(axis=1)
    output=np.empty(len(labels),dtype=float)
    for i,(row,distance) in enumerate(zip(labels,distances)):
        zero=distance==0
        output[i]=row[zero].mean() if zero.any() else np.average(row,weights=1/np.maximum(distance,1e-12))
    return output


def _run_knn(data,family):
    rows=[]; scores={}; artifacts={}; rng=np.random.default_rng(SEED); n=min(1200,len(data.y_train)); train_sample=np.sort(rng.choice(len(data.y_train),n,replace=False))
    for metric in ("euclidean","manhattan"):
        neighbor=NearestNeighbors(n_neighbors=32,metric=metric,n_jobs=1)
        start=time.perf_counter(); neighbor.fit(data.x_train); fit_seconds=time.perf_counter()-start
        start=time.perf_counter(); val_distance,val_index=neighbor.kneighbors(data.x_validation); val_time=time.perf_counter()-start
        start=time.perf_counter(); tr_distance,tr_index=neighbor.kneighbors(data.x_train[train_sample]); loo_time=time.perf_counter()-start
        fixed_distance=[]; fixed_index=[]
        for local,global_i in enumerate(train_sample):
            keep=tr_index[local]!=global_i; fixed_distance.append(tr_distance[local][keep][:31]); fixed_index.append(tr_index[local][keep][:31])
        fixed_distance=np.asarray(fixed_distance); fixed_index=np.asarray(fixed_index)
        for k in (5,15,31):
            for weighting in ("uniform","distance"):
                vp=_knn_probabilities(data.y_train,val_distance[:,:k],val_index[:,:k],weighting)
                tp=_knn_probabilities(data.y_train,fixed_distance[:,:k],fixed_index[:,:k],weighting)
                yp=(vp>.5).astype(int); train_pred=(tp>.5).astype(int)
                metrics=binary_metrics(data.y_validation,yp,vp,vp); train_metrics=binary_metrics(data.y_train[train_sample],train_pred,tp,tp)
                name=f"KNN-{metric}-{weighting}-k{k}"; cfg={"metric":metric,"weights":weighting,"n_neighbors":k,"loo_train_metric_rows":n}
                row={"target":data.target,"model_name":name,"family":family,"configuration":json.dumps(cfg),"training_sample_size":len(data.y_train),"model_fit_sample_size":len(data.y_train),"training_metric_sample_size":n,"validation_sample_size":len(data.y_validation),"class_imbalance_strategy":"original","training_accuracy":train_metrics["accuracy"],"validation_accuracy":metrics["accuracy"],"balanced_accuracy":metrics["balanced_accuracy"],"precision":metrics["precision"],"recall":metrics["recall"],"specificity":metrics["specificity"],"f1":metrics["f1"],"f_beta_2":metrics["f_beta_2"],"macro_f1":metrics["macro_f1"],"weighted_f1":metrics["weighted_f1"],"mcc":metrics["mcc"],"roc_auc":metrics["roc_auc"],"average_precision":metrics["average_precision"],"precision_recall_auc":metrics["precision_recall_auc"],"log_loss":metrics["log_loss"],"brier_score":metrics["brier_score"],"positive_prevalence":metrics["positive_prevalence"],"true_positives":metrics["true_positives"],"true_negatives":metrics["true_negatives"],"false_positives":metrics["false_positives"],"false_negatives":metrics["false_negatives"],"probability_available":True,"score_type":"probability","training_time_seconds":fit_seconds,"prediction_time_seconds":val_time,"limitations":f"Training accuracy is leave-one-out on {n:,} seeded training rows; KNN distance query time cached per metric."}
                rows.append(row); scores[name]=pd.DataFrame({"unique_key":data.validation.unique_key,"y_true":data.y_validation,"y_pred":yp,"ranking_score":vp,"probability":vp})
                model=KNeighborsClassifier(n_neighbors=k,metric=metric,weights=weighting,n_jobs=1).fit(data.x_train,data.y_train)
                artifacts[name]=model
    return rows,scores,artifacts


def _run_naive_bayes(data,family):
    rows=[]; scores={}; artifacts={}; columns=_feature_columns(data.train)
    specs=[]
    num=[c for c in NUMERIC if c in columns]
    gaussian_prep=make_preprocessor(num,[])
    gaussian_x=np.asarray(gaussian_prep.fit_transform(data.train[num]),float); gaussian_v=np.asarray(gaussian_prep.transform(data.validation[num]),float)
    specs.append(("GaussianNB",GaussianNB(),gaussian_x,gaussian_v,gaussian_prep,num,{"features":"scaled continuous numeric fields"}))
    cats=[c for c in ("complaint_type","borough") if c in columns]
    bernoulli_prep=ColumnTransformer([("categories",Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore",sparse_output=False))]),cats),("weekend",SimpleImputer(strategy="most_frequent"),["is_weekend"])],remainder="drop")
    bernoulli_x=np.asarray(bernoulli_prep.fit_transform(data.train),float); bernoulli_v=np.asarray(bernoulli_prep.transform(data.validation),float)
    specs.append(("BernoulliNB",BernoulliNB(alpha=1.,binarize=.5),bernoulli_x,bernoulli_v,bernoulli_prep,columns,{"features":"one-hot categories and binary weekend indicator","binarize":.5}))
    multinomial_prep=ColumnTransformer([("categories",Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore",sparse_output=False))]),cats),("prior_count",SimpleImputer(strategy="constant",fill_value=0),["prior_similar_count"])],remainder="drop")
    multi_x=np.asarray(multinomial_prep.fit_transform(data.train),float); multi_v=np.asarray(multinomial_prep.transform(data.validation),float)
    if (multi_x<0).any() or (multi_v<0).any(): raise AssertionError("MultinomialNB input must be nonnegative")
    specs.append(("MultinomialNB",MultinomialNB(alpha=1.),multi_x,multi_v,multinomial_prep,columns,{"features":"nonnegative one-hot categories plus prior count","nonnegative":True}))
    for name,model,xtr,xv,prep,used_columns,cfg in specs:
        start=time.perf_counter(); model.fit(xtr,data.y_train); fit=time.perf_counter()-start
        nbdata=BinaryData(data.target,data.train,data.validation,data.y_train,data.y_validation,xtr,xv,list(prep.get_feature_names_out()),prep)
        row,score=_binary_row(nbdata,name,family,model,cfg,fit,0,limitation="Algorithm-specific feature representation.")
        # _binary_row uses the shared transformed array. Re-score with the algorithm-specific matrix.
        start=time.perf_counter(); vp=np.asarray(model.predict_proba(xv))[:,list(model.classes_).index(1)]; pred_time=time.perf_counter()-start
        yp=(vp>.5).astype(int); metrics=binary_metrics(data.y_validation,yp,vp,vp)
        row.update({"validation_accuracy":metrics["accuracy"],"balanced_accuracy":metrics["balanced_accuracy"],"precision":metrics["precision"],"recall":metrics["recall"],"specificity":metrics["specificity"],"f1":metrics["f1"],"f_beta_2":metrics["f_beta_2"],"macro_f1":metrics["macro_f1"],"weighted_f1":metrics["weighted_f1"],"mcc":metrics["mcc"],"roc_auc":metrics["roc_auc"],"average_precision":metrics["average_precision"],"precision_recall_auc":metrics["precision_recall_auc"],"log_loss":metrics["log_loss"],"brier_score":metrics["brier_score"],"positive_prevalence":metrics["positive_prevalence"],"true_positives":metrics["true_positives"],"true_negatives":metrics["true_negatives"],"false_positives":metrics["false_positives"],"false_negatives":metrics["false_negatives"],"prediction_time_seconds":pred_time})
        rows.append(row); scores[name]=pd.DataFrame({"unique_key":data.validation.unique_key,"y_true":data.y_validation,"y_pred":yp,"ranking_score":vp,"probability":vp})
        artifacts[name]=(prep,model,"probability",cfg,used_columns)
    packaged={}
    for name,(prep,model,score_type,cfg,used_columns) in artifacts.items(): packaged[name.lower()] = (prep,model,score_type,cfg,used_columns)
    return rows,scores,packaged


def _plot_tree_results(target,data,model,rows):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    FIG_ROOT.mkdir(parents=True,exist_ok=True)
    order=np.argsort(model.feature_importances_)[-15:]
    fig,ax=plt.subplots(figsize=(8,5),facecolor="#FAFAF8"); ax.barh(np.array(data.feature_names)[order],model.feature_importances_[order],color=PALETTE[2]); ax.set(title=f"{target} tree feature importance",xlabel="Importance")
    fig.tight_layout(); fig.savefig(FIG_ROOT/f"{target}-tree-importance.png",dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(16,8),facecolor="#FAFAF8"); plot_tree(model,feature_names=data.feature_names,max_depth=3,filled=True,rounded=True,fontsize=7,ax=ax); ax.set_title(f"{target} tree, display limited to depth 3")
    fig.tight_layout(); fig.savefig(FIG_ROOT/f"{target}-tree-display.png",dpi=180); plt.close(fig)


def run_multiclass() -> pd.DataFrame:
    """Compare duration classes whose cut points are learned on training only."""
    from sklearn.metrics import classification_report
    ensure_dirs()
    train=pd.read_csv(PROCESSED/"resolution_hours_train.csv",parse_dates=[CREATED,CLOSED])
    val=pd.read_csv(PROCESSED/"resolution_hours_validation.csv",parse_dates=[CREATED,CLOSED])
    q1,q2=[float(v) for v in train.resolution_hours.quantile([1/3,2/3])]
    def labels(s): return np.digitize(s.to_numpy(float),[q1,q2]).astype(int)
    yt,yv=labels(train.resolution_hours),labels(val.resolution_hours)
    columns=_feature_columns(train); numeric=[c for c in NUMERIC if c in columns]; cats=[c for c in CATEGORICAL if c in columns]
    prep=make_preprocessor(numeric,cats); xt=np.asarray(prep.fit_transform(train[columns]),float); xv=np.asarray(prep.transform(val[columns]),float)
    specs=[]
    for strategy in ("ovr","ovo"):
        base=LogisticRegression(C=1,max_iter=1500,random_state=SEED)
        specs.append((f"Logistic-{strategy}",OneVsRestClassifier(base) if strategy=="ovr" else OneVsOneClassifier(base),{"wrapper":strategy}))
    specs.extend([("KNN-k15",KNeighborsClassifier(n_neighbors=15,weights="distance",n_jobs=1),{"k":15,"weights":"distance"}),
                  ("Tree-entropy-depth10",DecisionTreeClassifier(criterion="entropy",max_depth=10,min_samples_leaf=10,random_state=SEED),{"criterion":"entropy","depth":10})])
    rng=np.random.default_rng(SEED); subset=np.sort(rng.choice(len(yt),min(2000,len(yt)),replace=False))
    specs.append(("LinearSVC-ovr",OneVsRestClassifier(LinearSVC(C=1,dual="auto",max_iter=5000,random_state=SEED)),{"kernel":"linear","wrapper":"ovr","subset":len(subset)}))
    rows=[]; score_frames={}
    for name,model,cfg in specs:
        fit_rows=subset if "subset" in cfg else np.arange(len(yt)); start=time.perf_counter(); model.fit(xt[fit_rows],yt[fit_rows]); fit=time.perf_counter()-start
        start=time.perf_counter(); pred=model.predict(xv); predtime=time.perf_counter()-start
        metrics=multiclass_metrics(yv,pred,labels=[0,1,2]); row={"model_name":name,"configuration":json.dumps(cfg),"training_sample_size":len(fit_rows),"validation_sample_size":len(yv),"training_time_seconds":fit,"prediction_time_seconds":predtime,**{k:v for k,v in metrics.items() if k!="confusion_matrix"},"limitations":"Validation only; class boundaries are training tertiles."}
        report=classification_report(yv,pred,labels=[0,1,2],target_names=["quick","moderate","slow"],output_dict=True,zero_division=0)
        for class_name in ("quick","moderate","slow"):
            for metric_name in ("precision","recall","f1-score"):
                row[f"{class_name}_{metric_name.replace('-','_')}"]=float(report[class_name][metric_name])
        row["confusion_matrix_json"]=json.dumps(metrics["confusion_matrix"])
        rows.append(row); score_frames[name]=pd.DataFrame({"y_true":yv,"y_pred":pred})
        folder=MODEL_ROOT/"multiclass"; folder.mkdir(parents=True,exist_ok=True)
        artifact_name=f"{name.lower().replace('-','_')}"
        joblib.dump({"preprocessor":prep,"model":model,"class_edges_hours":[q1,q2],"class_mapping":{"0":"quick","1":"moderate","2":"slow"},"input_features":columns},folder/f"{artifact_name}.joblib",compress=3)
        (folder/f"{artifact_name}.metadata.json").write_text(json.dumps({"artifact":f"{artifact_name}.joblib","target":"resolution_duration_tertiles","class_edges_hours":[q1,q2],"class_mapping":{"0":"quick","1":"moderate","2":"slow"},"input_features":columns,"training_size":len(fit_rows),"validation_size":len(yv),"training_created_min":str(train[CREATED].min()),"training_created_max":str(train[CREATED].max()),"configuration":cfg,"final_test_used":False,"probability_available":hasattr(model,"predict_proba")},indent=2,default=str),encoding="utf-8")
        cm=np.asarray(metrics["confusion_matrix"])
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(5,4),facecolor="#FAFAF8"); ax.imshow(cm,cmap="PuBu"); ax.set(xticks=range(3),yticks=range(3),xticklabels=["Quick","Moderate","Slow"],yticklabels=["Quick","Moderate","Slow"],xlabel="Predicted",ylabel="Actual",title=f"{name} validation confusion matrix")
        for (i,j),v in np.ndenumerate(cm): ax.text(j,i,str(v),ha="center",va="center")
        fig.tight_layout(); fig.savefig(FIG_ROOT/f"multiclass-{name.lower().replace('-','_')}-confusion.png",dpi=180); plt.close(fig)
    out=pd.DataFrame(rows).sort_values("macro_f1",ascending=False); out.to_csv(REPORT_ROOT/"multiclass_model_comparison.csv",index=False)
    out.to_json(REPORT_ROOT/"multiclass_model_comparison.json",orient="records",indent=2)
    (REPORT_ROOT/"multiclass_class_boundaries.json").write_text(json.dumps({"quick_max_hours":q1,"moderate_max_hours":q2,"derived_from":"eligible training partition only","train_distribution":pd.Series(yt).value_counts().sort_index().to_dict(),"validation_distribution":pd.Series(yv).value_counts().sort_index().to_dict()},indent=2),encoding="utf-8")
    return out


def finalize_classification() -> dict:
    """Write validation-only threshold, subgroup, summary tables and figures."""
    ensure_dirs(); import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    summary={"final_test_loaded":False,"threshold_grid":[.2,.35,.5,.65,.8],"targets":{}}
    subgroup_rows=[]; threshold_rows=[]
    for target in TARGETS:
        comparison_path=REPORT_ROOT/f"{target}_model_comparison.csv"
        if not comparison_path.exists(): continue
        comp=pd.read_csv(comparison_path); scores_path=REPORT_ROOT/f"validation_scores_{target}.csv"
        scores=pd.read_csv(scores_path); data=load_binary_data(target)
        summary["targets"][target]={"training_rows":len(data.train),"validation_rows":len(data.validation),"class_counts_train":data.train[target].value_counts().sort_index().to_dict(),"class_counts_validation":data.validation[target].value_counts().sort_index().to_dict(),"positive_prevalence":float(data.y_validation.mean())}
        top=comp.sort_values("average_precision",ascending=False,na_position="last").iloc[0]
        top_name=top.model_name; top_scores=scores.loc[scores.model_name==top_name]
        probability_models=comp.loc[comp.probability_available.astype(str).str.lower().isin(["true","1"])].sort_values("average_precision",ascending=False,na_position="last")
        probability_scores=pd.DataFrame()
        probability_name=None
        if not probability_models.empty:
            probability_name=probability_models.iloc[0].model_name
            probability_scores=scores.loc[scores.model_name==probability_name]
        if not probability_scores.empty and probability_scores.probability.notna().all():
            y=probability_scores.y_true.to_numpy(int); p=probability_scores.probability.to_numpy(float)
            for threshold in summary["threshold_grid"]:
                pred=(p>=threshold).astype(int); m=binary_metrics(y,pred,p,p)
                threshold_rows.append({"target":target,"model_name":probability_name,"threshold":threshold,
                                       "false_positive_rate":m["false_positives"]/max(1,m["false_positives"]+m["true_negatives"]),
                                       "false_negative_rate":m["false_negatives"]/max(1,m["false_negatives"]+m["true_positives"]),**m})
            fig,ax=plt.subplots(figsize=(7,4.5),facecolor="#FAFAF8")
            for metric,color in (("precision",PALETTE[0]),("recall",PALETTE[2]),("f1",PALETTE[1]),("false_positive_rate",PALETTE[3]),("false_negative_rate",PALETTE[4])):
                ys=[]
                for threshold in summary["threshold_grid"]:
                    mm=binary_metrics(y,(p>=threshold).astype(int),p,p)
                    if metric=="false_positive_rate": value=mm["false_positives"]/max(1,mm["false_positives"]+mm["true_negatives"])
                    elif metric=="false_negative_rate": value=mm["false_negatives"]/max(1,mm["false_negatives"]+mm["true_positives"])
                    else: value=mm[metric]
                    ys.append(value)
                ax.plot(summary["threshold_grid"],ys,marker="o",label=metric.replace("_"," "),color=color)
            ax.set(xlabel="Exploratory threshold",ylabel="Validation metric",ylim=(0,1),title=f"{target}: {probability_name} validation threshold experiment"); ax.legend(ncol=2,fontsize=8); fig.tight_layout(); fig.savefig(FIG_ROOT/f"{target}-threshold-metrics.png",dpi=180); plt.close(fig)
        if not top_scores.empty:
            cm=confusion_matrix(top_scores.y_true,(top_scores.y_pred).astype(int),labels=[0,1])
            fig,ax=plt.subplots(figsize=(5,4),facecolor="#FAFAF8"); ax.imshow(cm,cmap="PuBu"); ax.set(xticks=[0,1],yticks=[0,1],xticklabels=["Class 0","Class 1"],yticklabels=["Class 0","Class 1"],xlabel="Predicted",ylabel="Actual",title=f"{target}: {top_name} validation confusion matrix")
            for (i,j),v in np.ndenumerate(cm): ax.text(j,i,str(v),ha="center",va="center")
            fig.tight_layout(); fig.savefig(FIG_ROOT/f"{target}-confusion-matrix.png",dpi=180); plt.close(fig)
        # Category, borough and month subgroup metrics for the highest AP model.
        if not top_scores.empty:
            aligned=data.validation.merge(top_scores[["unique_key","y_pred"]],on="unique_key",how="inner")
            aligned["month"]=aligned[CREATED].astype(str).str[:7]
            for col in ("complaint_type","borough","month"):
                for group,part in aligned.groupby(col,dropna=False):
                    if len(part)<10: continue
                    m=binary_metrics(part[target],part.y_pred)
                    subgroup_rows.append({"target":target,"model_name":top_name,"group_type":col,"group":str(group),"sample_size":len(part),"positive_prevalence":float(part[target].mean()),"accuracy":m["accuracy"],"balanced_accuracy":m["balanced_accuracy"],"precision":m["precision"],"recall":m["recall"],"f1":m["f1"]})
        # Standard comparison charts and ROC/PR curves for probability or score outputs.
        for metric in ("average_precision","f1","balanced_accuracy","validation_accuracy","training_time_seconds","prediction_time_seconds"):
            order=comp.sort_values(metric,ascending=False,na_position="last").head(12)
            fig,ax=plt.subplots(figsize=(9,5),facecolor="#FAFAF8"); ax.barh(order.model_name.iloc[::-1],order[metric].iloc[::-1],color=PALETTE[0]); ax.set(title=f"{target}: {metric.replace('_',' ')}",xlabel=metric.replace('_',' ')); fig.tight_layout(); fig.savefig(FIG_ROOT/f"{target}-{metric}.png",dpi=180); plt.close(fig)
        order=comp.sort_values("average_precision",ascending=False,na_position="last").head(12)
        fig,ax=plt.subplots(figsize=(9,5),facecolor="#FAFAF8"); positions=np.arange(len(order)); ax.plot(positions,order.training_accuracy,marker="o",label="training",color=PALETTE[2]); ax.plot(positions,order.validation_accuracy,marker="o",label="validation",color=PALETTE[0]); ax.set(xticks=positions,xticklabels=order.model_name,ylim=(0,1),ylabel="Accuracy",title=f"{target}: training versus validation accuracy"); ax.tick_params(axis="x",rotation=70,labelsize=7); ax.legend(); fig.tight_layout(); fig.savefig(FIG_ROOT/f"{target}-train-validation-accuracy.png",dpi=180); plt.close(fig)
        ranked_models=comp.sort_values("average_precision",ascending=False,na_position="last").head(8)
        fig,axs=plt.subplots(1,2,figsize=(12,5),facecolor="#FAFAF8"); axs[0].plot([0,1],[0,1],"--",color="#999",lw=1)
        for index,model_row in enumerate(ranked_models.itertuples()):
            part=scores.loc[scores.model_name==model_row.model_name]
            if part.empty or part.ranking_score.isna().any() or part.y_true.nunique()!=2: continue
            y=part.y_true.to_numpy(int); score=part.ranking_score.to_numpy(float); color=PALETTE[index%len(PALETTE)]
            fpr,tpr,_=roc_curve(y,score); precision,recall,_=precision_recall_curve(y,score)
            axs[0].plot(fpr,tpr,label=model_row.model_name,color=color); axs[1].plot(recall,precision,label=model_row.model_name,color=color)
        axs[0].set(xlabel="False positive rate",ylabel="True positive rate",title="ROC validation comparison")
        axs[1].axhline(data.y_validation.mean(),ls="--",color="#999",label="positive prevalence"); axs[1].set(xlabel="Recall",ylabel="Precision",title="Precision-recall validation comparison"); axs[0].legend(fontsize=6); axs[1].legend(fontsize=6); fig.suptitle(f"{target}: top validation ranking models"); fig.tight_layout(); fig.savefig(FIG_ROOT/f"{target}-roc-pr.png",dpi=180); plt.close(fig)
    pd.DataFrame(threshold_rows).to_csv(REPORT_ROOT/"classification_threshold_results.csv",index=False)
    pd.DataFrame(subgroup_rows).to_csv(REPORT_ROOT/"classification_subgroup_evaluation.csv",index=False)
    metadata=[]
    validation_metric_fields=("validation_accuracy","balanced_accuracy","precision","recall","specificity","f1","roc_auc","average_precision","precision_recall_auc","log_loss","brier_score")
    for target in TARGETS:
        comparison_path=REPORT_ROOT/f"{target}_model_comparison.csv"
        if not comparison_path.exists(): continue
        comparison=pd.read_csv(comparison_path)
        train=pd.read_csv(PROCESSED/f"{target}_train.csv",parse_dates=[CREATED])
        validation=pd.read_csv(PROCESSED/f"{target}_validation.csv")
        for path in (MODEL_ROOT/ ("delay" if target=="delayed" else "recurrence")).glob("*.metadata.json"):
            info=json.loads(path.read_text(encoding="utf-8")); stem=path.stem.replace(".metadata","")
            if stem.startswith("dummy_"): wanted="Dummy-"+stem.removeprefix("dummy_")
            elif stem=="numpy_logistic": wanted="NumpyLogistic-GD"
            elif stem in {"bernoullinb","gaussiannb","multinomialnb"}: wanted={"bernoullinb":"BernoulliNB","gaussiannb":"GaussianNB","multinomialnb":"MultinomialNB"}[stem]
            elif stem=="logistic_best": wanted=None; subset=comparison.loc[comparison.model_name.str.startswith("Logistic-") & ~comparison.model_name.str.startswith("Logistic-imbalance-")]
            elif stem=="knn_best": wanted=None; subset=comparison.loc[comparison.family.eq("knn")]
            elif stem=="decision_tree_best": wanted=None; subset=comparison.loc[comparison.family.eq("tree")]
            elif stem=="sgd_best": wanted=None; subset=comparison.loc[comparison.family.eq("sgd")]
            elif stem.startswith("svm_"): wanted=None; kernel=stem.removeprefix("svm_"); subset=comparison.loc[comparison.model_name.str.startswith("LinearSVC-") if kernel=="linear" else comparison.model_name.str.startswith(f"SVC-{kernel}-")]
            elif stem.startswith("imbalance_"): wanted=None; suffix=stem.removeprefix("imbalance_"); subset=comparison.loc[comparison.model_name.eq(f"Logistic-imbalance-{suffix}") | comparison.model_name.eq(f"Logistic-imbalance-class_weight_{suffix}")]
            else: wanted=stem
            if wanted is not None: subset=comparison.loc[comparison.model_name.eq(wanted)]
            if not subset.empty:
                result=subset.sort_values("average_precision",ascending=False,na_position="last").iloc[0]
                info["validation_metrics"]={field:(None if pd.isna(result.get(field)) else float(result.get(field))) for field in validation_metric_fields}
                info["validation_model_name"]=str(result.model_name)
            info["training_date_range"]={"start":str(train[CREATED].min()),"end":str(train[CREATED].max())}
            info["training_size"]=len(train); info["validation_size"]=len(validation); info["final_test_used"]=False
            path.write_text(json.dumps(info,indent=2,default=str),encoding="utf-8"); metadata.append(info)
    for path in (MODEL_ROOT/"multiclass").glob("*.metadata.json"):
        info=json.loads(path.read_text(encoding="utf-8")); name=info.get("artifact","").removesuffix(".joblib")
        match=pd.read_csv(REPORT_ROOT/"multiclass_model_comparison.csv").loc[lambda x:x.model_name.str.lower().str.replace("-","_").eq(name)]
        if not match.empty: info["validation_metrics"]=match.iloc[0].to_dict()
        info["final_test_used"]=False; path.write_text(json.dumps(info,indent=2,default=str),encoding="utf-8"); metadata.append(info)
    (REPORT_ROOT/"model_metadata.json").write_text(json.dumps({"artifacts":metadata,"final_test_used":False,"probability_calibration":"not performed; reserved for Stage 4"},indent=2,default=str),encoding="utf-8")
    (REPORT_ROOT/"classification_summary.json").write_text(json.dumps(summary,indent=2,default=str),encoding="utf-8")
    return summary
