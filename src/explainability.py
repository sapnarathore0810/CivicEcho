"""SHAP, LIME, permutation, native and partial-dependence development explanations."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance,PartialDependenceDisplay

from src.advanced_features import FEATURES,CATEGORICAL,NUMERIC,ROOT,load_enriched_split

REPORT=ROOT/"reports/final"; FIG=ROOT/"reports/figures/explainability"


def _encoded_lime(train,frame):
    numeric_medians={c:pd.to_numeric(train[c],errors="coerce").median() for c in NUMERIC}
    categories={c:sorted(train[c].dropna().astype(str).unique().tolist()) for c in CATEGORICAL}
    maps={c:{value:i for i,value in enumerate(values)} for c,values in categories.items()}
    def convert(data):
        matrix=np.zeros((len(data),len(FEATURES)),float)
        for j,c in enumerate(NUMERIC): matrix[:,j]=pd.to_numeric(data[c],errors="coerce").fillna(numeric_medians[c]).to_numpy(float)
        for offset,c in enumerate(CATEGORICAL,start=len(NUMERIC)):
            matrix[:,offset]=data[c].astype("string").map(maps[c]).fillna(0).to_numpy(float)
        return matrix
    def decode(matrix):
        data=pd.DataFrame(matrix,columns=FEATURES)
        for c in NUMERIC: data[c]=pd.to_numeric(data[c],errors="coerce").fillna(numeric_medians[c])
        for c in CATEGORICAL:
            vals=categories[c]; indexes=np.clip(np.rint(data[c].to_numpy(float)).astype(int),0,max(0,len(vals)-1))
            data[c]=[vals[i] if vals else None for i in indexes]
        return data
    return convert,decode,categories


def explain_selected_models(regression_model,classification_models: dict[str,object],model_names:dict[str,str]) -> dict:
    REPORT.mkdir(parents=True,exist_ok=True); FIG.mkdir(parents=True,exist_ok=True)
    train_reg=load_enriched_split("resolution_hours","train"); val_reg=load_enriched_split("resolution_hours","validation")
    objects={"resolution_hours":(regression_model,train_reg,val_reg,"regression")}
    for target,model in classification_models.items(): objects[target]=(model,load_enriched_split(target,"train"),load_enriched_split(target,"validation"),"classification")
    summaries={}
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    import shap
    from lime.lime_tabular import LimeTabularExplainer
    for target,(model,train,val,task) in objects.items():
        def predict_fn(values):
            data=values if isinstance(values,pd.DataFrame) else pd.DataFrame(values,columns=FEATURES)
            if task=="regression":
                if isinstance(model,(float,int,np.floating)): return np.full(len(data),float(model))
                return np.maximum(np.asarray(model.predict(data),float),0)
            return np.asarray(model.predict_proba(data[FEATURES]),float)[:,1]
        background=train[FEATURES].sample(min(30,len(train)),random_state=42).reset_index(drop=True)
        examples=val[FEATURES].sample(min(20,len(val)),random_state=42).reset_index(drop=True)
        shap_summary={}; shap_values=None
        try:
            convert,decode,_=_encoded_lime(train,background)
            encoded_background=convert(background)
            encoded_examples=convert(examples)
            def encoded_predict(values): return predict_fn(decode(np.asarray(values,float)))
            masker=shap.maskers.Independent(encoded_background,max_samples=len(encoded_background))
            explainer=shap.Explainer(encoded_predict,masker,algorithm="permutation",feature_names=FEATURES)
            shap_values=explainer(encoded_examples,max_evals=2*len(FEATURES)+1)
            values=np.asarray(shap_values.values,float)
            importance=np.mean(np.abs(values),axis=0)
            shap_summary={name:float(value) for name,value in sorted(zip(FEATURES,importance),key=lambda p:-p[1])}
            for kind in ("bar","beeswarm"):
                fig=plt.figure(figsize=(9,6),facecolor="#FAFAF8")
                (shap.plots.bar(shap_values,show=False,max_display=15) if kind=="bar" else shap.plots.beeswarm(shap_values,show=False,max_display=15))
                fig=plt.gcf(); fig.set_facecolor("#FAFAF8"); fig.tight_layout(); fig.savefig(FIG/f"{target}-shap-{kind}.png",dpi=180,bbox_inches="tight"); plt.close(fig)
            fig=plt.figure(figsize=(9,5),facecolor="#FAFAF8"); shap.plots.waterfall(shap_values[0],show=False,max_display=12); fig=plt.gcf(); fig.tight_layout(); fig.savefig(FIG/f"{target}-shap-waterfall.png",dpi=180,bbox_inches="tight"); plt.close(fig)
        except Exception as exc:
            shap_summary={"status":"failed","error":f"{type(exc).__name__}: {exc}"}
        convert,decode,categories=_encoded_lime(train,examples)
        encoded_train=convert(train[FEATURES].sample(min(3000,len(train)),random_state=42)); encoded_examples=convert(examples)
        categorical_indexes=list(range(len(NUMERIC),len(FEATURES)))
        categorical_names={i:categories[c] for i,c in zip(categorical_indexes,CATEGORICAL)}
        lime=LimeTabularExplainer(encoded_train,feature_names=FEATURES,categorical_features=categorical_indexes,categorical_names=categorical_names,mode="regression" if task=="regression" else "classification",random_state=42,discretize_continuous=True)
        local=lime.explain_instance(encoded_examples[0],lambda z:predict_fn(decode(z)) if task=="regression" else np.column_stack([1-predict_fn(decode(z)),predict_fn(decode(z))]),num_features=min(12,len(FEATURES)))
        local_rows=[{"feature":feature,"contribution":float(weight),"output_space":"hours" if task=="regression" else "LIME local class-1 surrogate weight"} for feature,weight in local.as_list()]
        (REPORT/f"{target}_local_lime.json").write_text(json.dumps({"method":"LIME local surrogate","prediction":float(predict_fn(examples)[0]),"features":local_rows,"limitations":"Local surrogate weights are not causal and do not sum to the model output."},indent=2),encoding="utf-8")
        scoring="neg_mean_absolute_error" if task=="regression" else "average_precision"
        sample=val[FEATURES].sample(min(400,len(val)),random_state=42)
        if isinstance(model,(float,int,np.floating)):
            permutation={feature:0. for feature in FEATURES}
        else:
            perm=permutation_importance(model,sample,val.loc[sample.index,target],n_repeats=3,random_state=42,scoring=scoring,n_jobs=1)
            permutation={feature:float(value) for feature,value in sorted(zip(FEATURES,perm.importances_mean),key=lambda p:-p[1])}
        native={}
        native_estimator=model
        native_names=FEATURES
        if hasattr(model,"named_steps"):
            native_estimator=model.named_steps.get("model",model)
            preprocessor=model.named_steps.get("preprocessor")
            if preprocessor is not None:
                try: native_names=preprocessor.get_feature_names_out().tolist()
                except Exception: native_names=FEATURES
        if hasattr(native_estimator,"feature_importances_"):
            native={str(k):float(v) for k,v in zip(native_names,native_estimator.feature_importances_)}
        elif hasattr(native_estimator,"coef_"):
            native={str(k):float(v) for k,v in zip(native_names,np.asarray(native_estimator.coef_).reshape(-1))}
        # Use sklearn PDP when the fitted estimator accepts the raw feature frame.
        pdp_status="not available for this selected baseline/model"
        if task=="classification" and hasattr(model,"predict_proba"):
            try:
                fig,ax=plt.subplots(1,2,figsize=(9,4),facecolor="#FAFAF8")
                PartialDependenceDisplay.from_estimator(model,sample,features=["prior_similar_30d","hour_sin"],response_method="predict_proba",target=1,ax=ax)
                fig.tight_layout(); fig.savefig(FIG/f"{target}-partial-dependence.png",dpi=180); plt.close(fig); pdp_status="sklearn partial dependence for class-1 probability"
            except Exception as exc: pdp_status=f"not available: {type(exc).__name__}: {exc}"
        detail={"selected_model":model_names.get(target,"development model"),"shap_output_space":"hours after nonnegative clipping" if task=="regression" else "class-1 probability","background_rows":len(background),"explained_rows":len(examples),"shap_global_mean_abs":shap_summary,"permutation_scoring":scoring,"permutation_importance":permutation,"native_importance":native,"partial_dependence":pdp_status,"lime_local_file":f"{target}_local_lime.json","causal_claims":False}
        (REPORT/f"{target}_feature_importance.json").write_text(json.dumps(detail,indent=2,default=str),encoding="utf-8")
        summaries[target]=detail
    (REPORT/"feature_importance.json").write_text(json.dumps({key:{"top_features":list(value.get("permutation_importance",{}).keys())} for key,value in summaries.items()},indent=2),encoding="utf-8")
    return summaries
