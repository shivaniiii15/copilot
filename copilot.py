from pathlib import Path
import sqlite3,json
from typing import Literal
import joblib
import pandas as pd
import numpy as np
from pydantic import BaseModel
from features import build_features,NUMERIC,CATEGORICAL
from policy_rag import PolicyStore,format_context
from part_d_tickets import parse_with_retry
from llm_client import reset_stats


class RetentionBrief(BaseModel):
    subscriber_id:str
    risk_band:Literal['High','Medium','Low']
    recommended_action:str
    policy_source:str


_store=None
_model=None


def expected_action(band,tenure,failed):
    """Apply policy offer priority, including no-offer risk bands."""
    if band!='High': return 'No retention offer applies; keep monitoring the account.'
    if failed>=3: return 'Offer an auto-renew setup call and a 7 day grace extension.'
    if tenure>=12: return 'Offer a loyalty discount of 15 percent on the next three recharges.'
    return 'Offer a free add-on pack for 2 months.'


def build_brief(subscriber_id):
    """Re-score a subscriber from SQL, retrieve policy, validate a retention brief."""
    from langchain_core.output_parsers import PydanticOutputParser
    global _store,_model
    if _store is None: _store=PolicyStore()
    if _model is None: _model=joblib.load('outputs/churn_model.joblib')
    with sqlite3.connect('data/tataplay.db') as conn:
        sub=pd.read_sql_query('SELECT * FROM subscribers WHERE subscriber_id=?',conn,params=[subscriber_id]); recharges=pd.read_sql_query('SELECT * FROM recharges WHERE subscriber_id=?',conn,params=[subscriber_id]);
        count=pd.read_sql_query("SELECT s.tenure_months,COALESCE(SUM(CASE WHEN r.status='failed' THEN 1 ELSE 0 END),0) AS n_failed FROM subscribers s LEFT JOIN recharges r ON s.subscriber_id=r.subscriber_id AND r.recharge_date BETWEEN '2025-10-01' AND '2026-03-31' WHERE s.subscriber_id=? GROUP BY s.tenure_months",conn,params=[subscriber_id]).iloc[0]
    feature=build_features(sub,recharges).replace({None:np.nan}); assert int(feature.n_failed_6m.iloc[0])==int(count.n_failed); predicted=float(_model.predict_proba(feature[NUMERIC+CATEGORICAL])[0,1]); scores=pd.read_csv('outputs/retention_priority.csv').set_index('subscriber_id'); probability=float(scores.loc[subscriber_id,'churn_probability']); assert round(predicted,4)==round(probability,4)
    tenure=int(count.tenure_months); failed=int(count.n_failed); band='High' if probability>=.4 else 'Medium' if probability>=.2 else 'Low'; segment=pd.read_csv('outputs/segments.csv').set_index('subscriber_id').loc[subscriber_id,'segment_name']
    hits=_store.retrieve(f'retention offer for a {band} risk subscriber with {tenure} months tenure and {failed} failed recharges'); facts=dict(subscriber_id=subscriber_id,risk_band=band,tenure_months=tenure,failed_recharges_6m=failed,segment=segment); prompt='FACTS:\n'+'\n'.join(f'{k}: {v}' for k,v in facts.items())+'\n\nPOLICY CONTEXT:\n'+format_context(hits)
    parser=PydanticOutputParser(pydantic_object=RetentionBrief)
    def check(brief):
        if brief.subscriber_id!=subscriber_id or brief.risk_band!=band: raise ValueError('Subscriber ID or band mismatch')
        if brief.policy_source!='retention_offers_policy.txt' or not Path('data/policies',brief.policy_source).is_file() or brief.policy_source not in [h['source'] for h in hits]: raise ValueError('Unsupported policy source')
        if brief.recommended_action!=expected_action(band,tenure,failed): raise ValueError('Recommendation violates policy rule')
    brief,attempts,_=parse_with_retry([{'role':'system','content':'RETENTION BRIEF. Reply with one JSON object only. Use only the policy context. '+parser.get_format_instructions()},{'role':'user','content':prompt}],parser,check=check)
    return dict(facts=facts,churn_probability=probability,rescored_probability=predicted,attempts=attempts,status='valid' if brief else 'manual_review',brief=brief.model_dump() if brief else None)


def main():
    """Generate validated briefs for the fifteen highest-priority subscribers."""
    reset_stats(); rows=[build_brief(s) for s in pd.read_csv('outputs/retention_priority.csv').subscriber_id];
    with open('outputs/retention_briefs.jsonl','w') as f:
        for r in rows: f.write(json.dumps(r)+'\n')
    valid=[r['brief'] for r in rows if r['brief']]; frame=pd.DataFrame(valid); lines=['## Retention briefs',f'Valid {len(valid)}/{len(rows)}.',f'Bands: {frame.risk_band.value_counts().to_dict() if len(frame) else {}}.',f'Actions: {frame.recommended_action.value_counts().to_dict() if len(frame) else {}}.','| Condition | Action |\n|---|---|\n| High, >=3 failures | Auto-renew setup and 7-day grace |\n| High, fewer failures, tenure >=12 | 15% loyalty discount on three recharges |\n| High, fewer failures, tenure <12 | Free add-on 2 months |\n| Medium / Low | No offer |','All valid records must cite retention_offers_policy.txt and agree with source facts and model probability. Actual eligibility also depends on offer history not present in the dataset.']; Path('outputs/part_d_briefs.md').write_text('\n\n'.join(lines)); print('Briefs complete',len(valid))

if __name__=='__main__': main()
