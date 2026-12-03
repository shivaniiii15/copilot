"""Optional dependency-free (apart from Pydantic/pandas) mock checks.
This tests the underlying prompts and validation, not LangChain or Chroma.
Run part_d_tickets.py in the full environment to reproduce the graded chains.
"""
import json
from pathlib import Path
import pandas as pd
from pydantic import ValidationError
from llm_client import call_llm,reset_stats,stats
from part_d_tickets import TicketRecord
from policy_rag import chunk_text,keyword_baseline
import mock_llm


def main():
    """Run mock-only classification and validation checks and save measured results."""
    tickets=pd.read_csv('data/raw/tickets.csv'); readable=tickets[tickets.text.ne('...')].copy(); examples=pd.read_csv('data/raw/few_shot_examples.csv')
    strong='TICKET CLASSIFIER. You are a support ticket classifier. Assign exactly one of billing, signal, plan_change, cancellation. Return only the label; do not create new labels.'
    prompts={'weak':'TICKET CLASSIFIER. Classify the ticket.','zero_shot':strong,'few_shot':strong+'\n'+'\n'.join(f'Ticket: {r.text}\nLabel: {r.label}' for r in examples.itertuples())}
    lines=['## Mock-only ticket verification (not LangChain execution)','These outputs were measured using direct calls to the supplied mock and Pydantic validation. The graded LangChain chains remain unexecuted in this environment; rerun part_d_tickets.py to replace these reports.']
    for name,system in prompts.items():
        reset_stats(); readable[name]=[call_llm([{'role':'system','content':system},{'role':'user','content':t}]) for t in readable.text]; valid=readable[name].isin(mock_llm.LABELS).sum(); correct=readable[name].eq(readable.true_category).sum(); lines.append(f'{name}: {valid} valid, {correct} correct ({correct/len(readable):.2%}), {stats["rate_limits"]} recovered rate limits.')
    readable[['ticket_id','true_category','zero_shot','few_shot']].to_csv('outputs/ticket_classification.csv',index=False)
    lines += ['Four remaining misclassifications:', '```text\n'+readable.loc[readable.few_shot.ne(readable.true_category),['ticket_id','text','true_category','few_shot']].to_string(index=False)+'\n```','Mixed intents confuse the lexical mock. Contrast primary and secondary intents in examples and specify which intent takes priority. Complex ambiguous reasoning can justify extra tokens; a fixed-label classification task does not need a lengthy reasoning trace.','## Pydantic checks']
    base=dict(subscriber_id=None,category='billing',urgency='3',wants_refund=False)
    for sample in [base,dict(base,urgency=9),dict(base,category='refund')]:
        try: lines.append(str(TicketRecord.model_validate(sample).model_dump()))
        except ValidationError as exc: lines.append(str([(e['loc'],e['type']) for e in exc.errors()]))
    reset_stats(); rows=[]; failures=[]; system='TICKET EXTRACTOR. Return one JSON record conforming to '+json.dumps(TicketRecord.model_json_schema())
    for row in tickets.itertuples():
        messages=[{'role':'system','content':system},{'role':'user','content':row.text}]; record=None
        for attempt in range(1,4):
            raw=call_llm(messages)
            try:
                parsed=json.loads(raw); record=TicketRecord.model_validate(parsed); break
            except (ValueError,ValidationError) as exc:
                if attempt==1:
                    try: data=json.loads(raw)
                    except ValueError: failures.append('invalid_json')
                    else: failures.append('urgency' if data.get('urgency')==7 else 'category')
                messages.extend([{'role':'assistant','content':raw},{'role':'user','content':'VALIDATION ERROR: '+str(exc)}])
        rows.append(dict(ticket_id=row.ticket_id,status='valid' if record else 'manual_review',attempts=attempt,record=record.model_dump() if record else None))
    with open('outputs/ticket_extractions.jsonl','w') as f:
        for row in rows: f.write(json.dumps(row)+'\n')
    valid=[r for r in rows if r['record']]; lines += [f'First pass valid: {sum(r["attempts"]==1 for r in valid)}; after retry: {sum(r["attempts"]==2 for r in valid)}; manual_review: {len(rows)-len(valid)}.',f'First failures: {pd.Series(failures).value_counts().to_dict()}; rate limits: {stats["rate_limits"]}. Refund: {sum(r["record"]["wants_refund"] for r in valid)}; null ID: {sum(r["record"]["subscriber_id"] is None for r in valid)}.','Manual review tickets should be queued for a human agent.']
    Path('outputs/part_d_tickets.md').write_text('\n\n'.join(lines)); docs={p.name:p.read_text() for p in Path('data/policies').glob('*.txt')}; ev=pd.read_csv('data/raw/policy_eval.csv').fillna(''); known=ev[ev.expected_file.ne('')]; counts={n:len(chunk_text(t)) for n,t in docs.items()}; baseline=sum(keyword_baseline(docs,r.question)==r.expected_file for r in known.itertuples()); Path('outputs/part_d_rag.md').write_text(f'## Partial policy checks\n\n400/60 chunk counts: {counts}; total {sum(counts.values())}. 200/30 total {sum(len(chunk_text(t,200,30)) for t in docs.values())}. Keyword baseline top-1 {baseline}/12. **Chroma embeddings, retrieval, grounded evaluation and retention brief generation were not executed:** dependencies/model unavailable. Run policy_rag.py and copilot.py in the full environment.')
    print('\n'.join(lines))

if __name__=='__main__': main()
