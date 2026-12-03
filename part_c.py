from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score,r2_score,mean_absolute_error,mean_squared_error
from sklearn.linear_model import LinearRegression,Ridge,Lasso
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split,GridSearchCV,cross_val_score
from part_a import table


def main():
    s=pd.read_csv('data/clean/subscribers.csv'); cols=['tenure_months','hours_watched_per_week','monthly_recharge_inr']; scaler=StandardScaler(); z=scaler.fit_transform(s[cols]); models={}; rows=[]
    for k in range(2,9):
        km=KMeans(n_clusters=k,n_init=10,random_state=42).fit(z); models[k]=km; rows.append({'K':k,'inertia':km.inertia_,'silhouette':silhouette_score(z,km.labels_)})
    report=['## Clustering',table(pd.DataFrame(rows)),'K=4 balances diminishing inertia improvements, similar silhouettes at K=3–5 and actionable subscriber groups. More centroids can reduce within-cluster distance; K=2 has broad separation and therefore stronger silhouette. Neither alone captures operational usefulness.']
    km=models[4]; s['segment_id']=km.labels_; profile=s.groupby('segment_id').agg(size=('subscriber_id','size'),tenure=('tenure_months','mean'),hours=('hours_watched_per_week','mean'),recharge=('monthly_recharge_inr','mean'),churn_rate=('churned','mean'))
    names={int(profile.recharge.idxmax()):'Premium',int(profile.churn_rate.idxmax()):'At-Risk'}; others=profile.loc[~profile.index.isin(names)].sort_values('recharge'); names.update({int(others.index[0]):'Budget',int(others.index[1]):'Established'}); s['segment_name']=s.segment_id.map(names); profile['name']=profile.index.map(names)
    report += [table(profile),'Premium: protect service quality; At-Risk: proactive onboarding and support; Budget: affordable plans; Established: maintain engagement. Cluster IDs are arbitrary, not ranks.']
    new=pd.DataFrame([[4,15,520]],columns=cols); scaled=scaler.transform(new)[0]; distances=np.sqrt(((km.cluster_centers_-scaled)**2).sum(axis=1)); nearest=int(distances.argmin()); assert nearest==km.predict(scaled.reshape(1,-1))[0]; report += [f'New subscriber scaled coordinates {scaled.tolist()}; Euclidean distances {distances.tolist()}; nearest {nearest}, {names[nearest]}, confirmed by predict.']
    s[['subscriber_id','segment_id','segment_name']].to_csv('outputs/segments.csv',index=False)
    corrcols=['hours_watched_per_week','hd_hours_per_week','sports_hours_per_week','channels_watched']; corr=s[corrcols].corr(); report += ['## Spend modelling',table(corr),str([(a,b,round(corr.loc[a,b],4)) for i,a in enumerate(corrcols) for b in corrcols[i+1:] if abs(corr.loc[a,b])>.9])]
    features=['monthly_recharge_inr','tenure_months','hours_watched_per_week','hd_hours_per_week','sports_hours_per_week','channels_watched','support_calls_90d']; stayed=s[s.churned.eq(0)]; Xtr,Xte,ytr,yte=train_test_split(stayed[features],stayed.next_cycle_recharge_inr,test_size=.2,random_state=42); report += [f'Spend train/test sizes: {len(Xtr)}/{len(Xte)}.']
    alphas=[.001,.01,.1,.5,1,2,3,10,30,100]; fits={}; rows=[]
    for name,est in [('linear',LinearRegression()),('ridge',Ridge()),('lasso',Lasso(max_iter=10000))]:
        p=make_pipeline(StandardScaler(),est); alpha=None
        if name=='linear': cv=cross_val_score(p,Xtr,ytr,cv=5,scoring='r2').mean(); p.fit(Xtr,ytr)
        else:
            gs=GridSearchCV(p,{name+'__alpha':alphas},cv=5,scoring='r2').fit(Xtr,ytr); p=gs.best_estimator_; alpha=gs.best_params_[name+'__alpha']; cv=gs.best_score_
        fits[name]=p; pred=p.predict(Xte); rows.append(dict(model=name,alpha=alpha,cv_r2=cv,test_r2=r2_score(yte,pred),mae=mean_absolute_error(yte,pred),rmse=np.sqrt(mean_squared_error(yte,pred))))
    zeros=[f for f,c in zip(features,fits['lasso'].named_steps['lasso'].coef_) if c==0]; report += [table(pd.DataFrame(rows)),f'Lasso zeros: {zeros}. L1 penalty eliminates some redundant predictors by shrinking coefficients to zero. Correlated signals can substitute for each other, so a zero coefficient does not mean no business relevance.']
    stability={}
    for name,est in [('linear',LinearRegression),('ridge',lambda:Ridge(alpha=30))]:
        co=[]
        for k in range(5):
            x=Xtr.sample(frac=.8,random_state=k); m=make_pipeline(StandardScaler(),est()).fit(x,ytr.loc[x.index]); co.append(m.steps[-1][1].coef_[features.index('hours_watched_per_week')])
        stability[name]=float(np.std(co,ddof=0))
    report += [f'Population coefficient SD (ddof=0): {stability}. Ridge stabilizes coefficients by shrinking correlated predictors; individual OLS coefficients are sensitive to sampling.']
    scores=pd.read_csv('outputs/test_scores.csv'); priority=scores.merge(s,on=['subscriber_id','churned']); priority['predicted_next_recharge_inr']=fits['ridge'].predict(priority[features]); priority['revenue_at_risk_inr']=priority.churn_probability*priority.predicted_next_recharge_inr
    colsout=['subscriber_id','churn_probability','predicted_next_recharge_inr','revenue_at_risk_inr','segment_name','churned']; priority=priority.nlargest(15,'revenue_at_risk_inr')[colsout]; priority.to_csv('outputs/retention_priority.csv',index=False); report += ['## Revenue at risk',table(priority),f'Total expected risk INR {priority.revenue_at_risk_inr.sum():,.2f}; actual churners {priority.churned.sum()}/15. This retrospective test-set list is illustrative, not a forward-looking evaluation.']
    Path('outputs/part_c.md').write_text('\n\n'.join(report)); print('Part C complete',int(priority.churned.sum()))

if __name__=='__main__': main()
