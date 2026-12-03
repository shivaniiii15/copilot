from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split,GridSearchCV,StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix
from features import build_features,NUMERIC,CATEGORICAL
from part_a import table


def pipeline(model,leak=False):
    nums=NUMERIC+(['next_cycle_recharge_inr'] if leak else []); cats=CATEGORICAL+(['closure_request_logged'] if leak else [])
    pre=ColumnTransformer([('num',Pipeline([('imputer',SimpleImputer(strategy='median')),('scaler',StandardScaler())]),nums),('cat',Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('encoder',OneHotEncoder(handle_unknown='ignore'))]),cats)])
    return Pipeline([('pre',pre),('model',model)])


def metrics(y,p):
    tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel()
    return dict(accuracy=accuracy_score(y,p),precision=precision_score(y,p,zero_division=0),recall=recall_score(y,p,zero_division=0),f1=f1_score(y,p,zero_division=0),tn=tn,fp=fp,fn=fn,tp=tp,cost=1200*fn+300*fp)


def main():
    s=build_features(pd.read_csv('data/clean/subscribers.csv'),pd.read_csv('data/clean/recharges.csv')); y=s.churned
    trainval,test=train_test_split(s,test_size=.2,stratify=y,random_state=42); train,val=train_test_split(trainval,test_size=.25,stratify=trainval.churned,random_state=42)
    yt,yv,ys=train.churned,val.churned,test.churned; cols=NUMERIC+CATEGORICAL; X=train[cols]; V=val[cols]; T=test[cols]
    report=['## Framing','| Question | Answer |\n|---|---|\n| Decision | Flag April churn risk |\n| Actor | Retention desk offers appropriate support |\n| Target | churned |\n| Type | Binary category |\n| Costs | False negative INR 1,200; false positive INR 300 |',f'Churn: {y.sum()}/{len(y)} ({y.mean():.2%}); missing recency: {s.recency_days.isna().sum()}. Split sizes and churners: '+str([(len(a),int(a.churned.sum())) for a in [train,val,test]]),'Train fits models and preprocessing; validation selects thresholds/models; test is untouched until final evaluation.']
    rf=RandomForestClassifier(n_estimators=100,random_state=42); leakcols=cols+['closure_request_logged','next_cycle_recharge_inr']; leaky=pipeline(rf,True).fit(train[leakcols],yt); cleanrf=pipeline(RandomForestClassifier(n_estimators=100,random_state=42)).fit(X,yt)
    report+=['## Leakage',table(pd.DataFrame([metrics(yv,leaky.predict(val[leakcols])),metrics(yv,cleanrf.predict(V))],index=['with leakage','without leakage'])),'closure_request_logged and next_cycle_recharge_inr are not known at snapshot. They expose the outcome, inflating validation performance and cannot be deployed.']
    lr=pipeline(LogisticRegression(max_iter=1000)).fit(X,yt); pre=lr.named_steps['pre']; num=pre.named_transformers_['num']; z=pre.transform(X); assert not np.isnan(z.toarray() if hasattr(z,'toarray') else z).any()
    report+=[f'Preprocessing output columns {z.shape[1]}, median age {num.named_steps["imputer"].statistics_[1]}, training mean tenure {num.named_steps["scaler"].mean_[0]:.4f}, full mean {s.tenure_months.mean():.4f}. Training sample differs from full population.']
    tree=pipeline(DecisionTreeClassifier(random_state=42)).fit(X,yt)
    report+=['## Baseline and overfitting',table(pd.DataFrame([metrics(yv,np.zeros(len(yv))),metrics(yv,lr.predict(V))],index=['majority','logistic'])),table(pd.DataFrame([{'train_accuracy':a.score(X,yt),'validation_f1':f1_score(yv,a.predict(V))} for a in [tree,cleanrf]],index=['tree','forest']))]
    depths=[]
    for depth in range(1,11):
        m=pipeline(DecisionTreeClassifier(max_depth=depth,random_state=42)).fit(X,yt); depths.append({'depth':depth,'train_accuracy':m.score(X,yt),'validation_f1':f1_score(yv,m.predict(V))})
    report += [table(pd.DataFrame(depths)),'The growing train/validation gap signals overfitting. Greedy splits fit idiosyncratic noise as depth increases.','## Cross-validation']
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    grids={'logistic':(LogisticRegression(max_iter=1000),{'model__C':[.01,.1,1,10,100]}),'forest':(RandomForestClassifier(random_state=42),{'model__n_estimators':[50,100,150],'model__max_depth':[3,4,5,6,8],'model__max_features':[3,4,5]})}
    fitted={}; choices={}; curves={}; cvstd={}
    for name,(est,grid) in grids.items():
        gs=GridSearchCV(pipeline(est),grid,cv=cv,scoring='f1',n_jobs=2).fit(X,yt); fitted[name]=gs.best_estimator_; cvstd[name]=gs.cv_results_['std_test_score'][gs.best_index_]; report += [f'{name}: {len(gs.cv_results_["params"])} combinations, {len(gs.cv_results_["params"])*5} CV fits, best {gs.best_params_}, mean F1 {gs.best_score_:.4f}, std {cvstd[name]:.4f}.']
        probs=fitted[name].predict_proba(V)[:,1]; curve=pd.DataFrame([dict(threshold=t,**metrics(yv,probs>=t)) for t in np.round(np.arange(.1,.91,.05),2)]); curves[name]=curve; choices[name]=curve.loc[curve.cost.idxmin()].to_dict()
    report += [f'{min(cvstd,key=cvstd.get)} is more consistent (lower fold SD), indicating less sensitivity to training sample composition.','## Validation thresholds']
    for name,curve in curves.items(): report += [name,table(curve[['threshold','cost']]),f'Selected threshold {choices[name]["threshold"]:.2f}, validation cost INR {choices[name]["cost"]:,.0f}.']
    selected=min(choices,key=lambda k:choices[k]['cost']); report += [f'Selected {selected} using validation cost only. Logistic regression is easier to explain through signed coefficients; random forests capture nonlinear interactions. Validation cost is aligned with the actual asymmetric loss and takes precedence.','## Held-out test']
    results={}
    for name,m in fitted.items(): results[name]=metrics(ys,m.predict_proba(T)[:,1]>=choices[name]['threshold'])
    report += [table(pd.DataFrame(results).T),f'No action: INR {1200*ys.sum():,.0f}; all offers: INR {300*(len(ys)-ys.sum()):,.0f}. Selected model passes bars: {results[selected]["cost"]<=74160 and results[selected]["recall"]>=.55 and results[selected]["f1"]>=.5}.']
    forest=fitted['forest']; log=fitted['logistic']; fi=pd.Series(forest.named_steps['model'].feature_importances_,index=forest.named_steps['pre'].get_feature_names_out()).sort_values(ascending=False).head(5); co=pd.Series(log.named_steps['model'].coef_[0],index=log.named_steps['pre'].get_feature_names_out()); report+=['## Interpretation',table(fi.to_frame('importance')),table(co.loc[['num__support_calls_90d','num__tenure_months','num__n_failed_6m']].to_frame('coefficient')),'More support calls and failed payments indicate friction; longer tenure suggests loyalty; recharge recency captures engagement, and successful recharge count reflects continuity. Importance is association, not causality.']
    model=fitted[selected]; joblib.dump(model,'outputs/churn_model.joblib'); reloaded=joblib.load('outputs/churn_model.joblib'); prob=model.predict_proba(T)[:,1]; assert np.array_equal(prob,reloaded.predict_proba(T)[:,1]); assert np.array_equal(model.predict(T),reloaded.predict(T))
    pd.DataFrame({'subscriber_id':test.subscriber_id,'churn_probability':prob,'churned':ys}).to_csv('outputs/test_scores.csv',index=False)
    report+=['Reload reproduces original predictions exactly. No imputer, scaler, encoder or threshold search saw test rows; training and CV first, validation selection second, final test evaluation last. The deliberately leaky experiment was diagnostic only.']
    Path('outputs/part_b.md').write_text('\n\n'.join(report)); print('Part B complete',selected,results[selected])

if __name__=='__main__': main()
