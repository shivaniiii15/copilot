import pandas as pd
import numpy as np

NUMERIC=['tenure_months','age','add_on_count','monthly_recharge_inr','hours_watched_per_week','hd_hours_per_week','sports_hours_per_week','channels_watched','support_calls_90d','n_success_6m','n_failed_6m','recency_days']
CATEGORICAL=['city','plan_id','payment_mode','auto_renew']
SNAP=pd.Timestamp('2026-03-31')


def build_features(subscribers,recharges):
    """Add 6-month recharge counts and recency features up to the snapshot date."""
    r=recharges.copy(); r['recharge_date']=pd.to_datetime(r.recharge_date); r=r[r.recharge_date.between(pd.Timestamp('2025-10-01'),SNAP)]
    s=subscribers.copy().replace({None:np.nan}); good=r[r.status.eq('success')]; bad=r[r.status.eq('failed')]
    s['n_success_6m']=s.subscriber_id.map(good.groupby('subscriber_id').size()).fillna(0).astype(int) if len(good) else 0
    s['n_failed_6m']=s.subscriber_id.map(bad.groupby('subscriber_id').size()).fillna(0).astype(int) if len(bad) else 0
    # pandas 3.1 raises TypeError when mapping an empty DatetimeArray Series
    s['recency_days']=(SNAP-s.subscriber_id.map(good.groupby('subscriber_id').recharge_date.max())).dt.days if len(good) else np.nan
    return s
