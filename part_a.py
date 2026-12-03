from pathlib import Path
import sqlite3
import pandas as pd


def table(df):
    return '```text\n'+df.to_string(index=True)+'\n```\n'


def main():
    raw=Path('data/raw'); clean=Path('data/clean'); clean.mkdir(exist_ok=True)
    s=pd.read_csv(raw/'subscribers.csv'); r=pd.read_csv(raw/'recharges.csv'); p=pd.read_csv(raw/'plans.csv')
    report=['## Raw audit']
    for name,frame in [('Subscribers',s),('Recharges',r)]:
        report += [f'{name}: {frame.shape}, exact duplicates {frame.duplicated().sum()}.',table(pd.DataFrame({'dtype':frame.dtypes,'missing':frame.isna().sum(),'percent':(frame.isna().mean()*100).round(2)}))]
    report += [f'Distinct subscriber IDs: {s.subscriber_id.nunique()}; invalid ages: {(s.age.notna() & ~s.age.between(10,100)).sum()}; raw cities: {s.city.nunique()}; raw auto-renew: {s.auto_renew.nunique()}.',f'Distinct recharge IDs: {r.recharge_id.nunique()}; nonnumeric amounts: {pd.to_numeric(r.amount_inr,errors="coerce").isna().sum()}; raw statuses: {r.status.nunique()}; orphan rows: {(~r.subscriber_id.isin(s.subscriber_id)).sum()}.']
    s=s.drop_duplicates().copy()
    city_map={'bangalore':'Bengaluru','bombay':'Mumbai','madras':'Chennai','calcutta':'Kolkata','new delhi':'Delhi','hyd':'Hyderabad'}
    city=s.city.str.strip().str.lower(); canonical=city.map(city_map).fillna(city.str.title()); changes=(s.city!=canonical).sum(); s['city']=canonical
    auto=s.auto_renew.str.strip().str.lower().map({'yes':'Yes','y':'Yes','no':'No','n':'No'}); auto_changes=(s.auto_renew!=auto).sum(); s['auto_renew']=auto
    invalid=s.age.notna() & ~s.age.between(10,100); s.loc[invalid,'age']=float('nan')
    report += ['## Cleaning',f'Subscribers: {len(s)} after removing 15 duplicates; city changed {changes}, auto-renew changed {auto_changes}, invalid ages replaced with missing: {invalid.sum()}. Missing age {s.age.isna().sum()}, payment mode {s.payment_mode.isna().sum()}; churned {s.churned.sum()} ({s.churned.mean():.2%}).',table(s.city.value_counts().to_frame()),table(s.auto_renew.value_counts().to_frame())]
    r=r.drop_duplicates().copy(); orphan=~r.subscriber_id.isin(s.subscriber_id); r=r.loc[~orphan].copy(); status_changes=(r.status!=r.status.str.lower()).sum(); r['status']=r.status.str.lower()
    amounts=pd.to_numeric(r.amount_inr,errors='coerce'); rebuilt=amounts.isna(); r['amount_inr']=amounts.fillna(r.subscriber_id.map(s.set_index('subscriber_id').monthly_recharge_inr)); r['recharge_date']=pd.to_datetime(r.recharge_date,errors='raise').dt.strftime('%Y-%m-%d')
    report += [f'Recharges: 60 duplicates and {orphan.sum()} orphans removed; {len(r)} remain. Status casing changed {status_changes}; {rebuilt.sum()} amounts rebuilt from subscriber monthly recharge; all {len(r)} dates parsed. Successful revenue INR {r.loc[r.status.eq("success"),"amount_inr"].sum():,.0f}.',table(r.status.value_counts().to_frame()),'No missing value was imputed in Part A; fitting imputation on the whole dataset would leak test information. Amount repairs use known subscriber charges. Plans copied unchanged.']
    for name,frame in [('subscribers',s),('recharges',r),('plans',p)]: frame.to_csv(clean/f'{name}.csv',index=False)
    with sqlite3.connect('data/tataplay.db') as conn:
        for name,frame in [('subscribers',s),('recharges',r),('plans',p)]: frame.to_sql(name,conn,if_exists='replace',index=False)
        queries=Path('sql/queries.sql').read_text().strip().split(';'); results=[pd.read_sql_query(q,conn) for q in queries if q.strip()]
    a,b,c,d=results
    check=r[r.status.eq('success')].merge(s[['subscriber_id','plan_id']],on='subscriber_id').merge(p,on='plan_id').groupby('plan_name').amount_inr.sum(); assert check['Premium']==a.loc[a.plan_name.eq('Premium'),'revenue'].iloc[0]
    report += ['## SQL results','Q1:',table(a),f'Pandas groupby confirms Premium revenue {check["Premium"]:,.0f}.',f'Q2: {len(b)} subscribers, {b.tenure_months.eq(0).sum()} with zero tenure. INNER JOIN excludes subscribers without successful matches. LEFT JOIN preserves them so NULL recharge keys reveal missing matches.','Q3:',table(c[c.ranking.eq(1)].groupby('city').size().to_frame('rank_1')),table(c[c.city.eq('Kolkata')].head(4)),'RANK returns all tied top spenders; DENSE_RANK also gives all rank-1 ties, but differs on subsequent ranks; ROW_NUMBER excludes tied winners.','Q4:',table(d)]
    assert len(s)==2400 and len(r)==12985 and len(b)==76 and d.running_total.iloc[-1]==2490
    Path('outputs/part_a.md').write_text('\n\n'.join(report)); print('Part A complete')

if __name__=='__main__': main()
