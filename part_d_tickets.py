from pathlib import Path
import json
from typing import Literal,Optional
import pandas as pd
from pydantic import BaseModel,Field,ValidationError
from llm_client import call_llm,prompt_call,reset_stats,stats
import mock_llm


class TicketRecord(BaseModel):
    subscriber_id: Optional[str]
    category: Literal['billing','signal','plan_change','cancellation','other']
    urgency: int=Field(ge=1,le=5)
    wants_refund: bool


def client_demo():
    """Exercise authentication, endpoint, length, memory and retry behavior."""
    p={'model':'openai/gpt-4o-mini','messages':[{'role':'user','content':'Hello'}]}; h={'Authorization':'Bearer offline-mock'}; lines=[]
    reset_stats(); lines.append(f'No authorization: {mock_llm.post(mock_llm.URL,json=p).status_code}')
    reset_stats(); lines.append(f'Wrong URL: {mock_llm.post("bad",headers=h,json=p).status_code}')
    reset_stats(); lines.append(f'Max tokens=3: {mock_llm.post(mock_llm.URL,headers=h,json=dict(p,max_tokens=3)).json()["choices"][0]["finish_reason"]}')
    reset_stats(); q={'role':'user','content':'What is my name?'}; lines.append(call_llm([q])); reset_stats(); lines.append(call_llm([{'role':'user','content':'My name is Asha.'},{'role':'assistant','content':'Hello Asha.'},q]))
    reset_stats()
    for _ in range(30): call_llm(p['messages'])
    lines.append(f'30 calls: {stats.copy()}'); return lines


def run_classification(tickets):
    """Compare weak, zero-shot and few-shot prompts through LangChain."""
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser
    readable=tickets[tickets.text.ne('...')].copy(); examples=pd.read_csv('data/raw/few_shot_examples.csv'); strong='TICKET CLASSIFIER. You are a support ticket classifier. Assign exactly one of billing, signal, plan_change, cancellation. Return only the label; do not create new labels.'
    few=strong+'\n'+'\n'.join(f'Ticket: {r.text}\nLabel: {r.label}' for r in examples.itertuples()); prompts={'weak':'TICKET CLASSIFIER. Classify the ticket.','zero_shot':strong,'few_shot':few}; lines=[]
    for name,system in prompts.items():
        reset_stats(); chain=ChatPromptTemplate.from_messages([('system',system),('human','{ticket}')]) | prompt_call | StrOutputParser(); readable[name]=[chain.invoke({'ticket':t}) for t in readable.text]; valid=readable[name].isin(mock_llm.LABELS).sum(); correct=readable[name].eq(readable.true_category).sum(); lines.append(f'{name}: {valid} valid, {correct} correct ({correct/len(readable):.2%}), {stats["rate_limits"]} recovered rate limits.')
    readable[['ticket_id','true_category','zero_shot','few_shot']].to_csv('outputs/ticket_classification.csv',index=False); lines += ['Wrong few-shot tickets:', '```text\n'+readable.loc[readable.few_shot.ne(readable.true_category),['ticket_id','text','true_category','few_shot']].to_string(index=False)+'\n```','Mixed intents confuse the lexical mock. Add examples contrasting primary and secondary intents, and make the intended resolution explicit. Complex ambiguous reasoning may justify extra tokens; a fixed-label classification task does not require a lengthy reasoning trace.']; return lines


def parse_with_retry(messages,parser,max_retries=2,check=None):
    """Parse the model reply and send its validation error back on failure."""
    from langchain_core.exceptions import OutputParserException
    messages=list(messages); first_failure=None
    for attempt in range(1,max_retries+2):
        raw=call_llm(messages)
        try:
            result=parser.parse(raw)
            if check: check(result)
            return result,attempt,first_failure
        except (OutputParserException,ValidationError,ValueError) as exc:
            if attempt==1:
                try: json.loads(raw)
                except ValueError: first_failure='invalid_json'
                else: first_failure='schema_or_consistency'
            messages.extend([{'role':'assistant','content':raw},{'role':'user','content':'VALIDATION ERROR: '+str(exc)}])
    return None,max_retries+1,first_failure


def run_extraction(tickets):
    """Extract and validate ticket records, retaining manual review failures."""
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import PydanticOutputParser
    from langchain_core.exceptions import OutputParserException
    parser=PydanticOutputParser(pydantic_object=TicketRecord)
    prompt=ChatPromptTemplate.from_messages([('system','TICKET EXTRACTOR. Return a JSON record. {format_instructions}'),('human','{ticket}')]).partial(format_instructions=parser.get_format_instructions())
    # Keep the raw response available so failed parser outputs can be appended on retry.
    captured={}
    def capture(raw):
        captured["raw"]=raw
        return raw
    chain=prompt | prompt_call | capture | parser
    lines=[]; base=dict(subscriber_id=None,category='billing',urgency='3',wants_refund=False)
    for sample in [base,dict(base,urgency=9),dict(base,category='refund')]:
        try: lines.append(str(TicketRecord.model_validate(sample).model_dump()))
        except ValidationError as e: lines.append(str([(x['loc'],x['type']) for x in e.errors()]))
    reset_stats(); records=[]; failures=[]; roles={'system':'system','human':'user','ai':'assistant'}
    for row in tickets.itertuples():
        value=prompt.invoke({'ticket':row.text}); messages=[{'role':roles[m.type],'content':m.content} for m in value.to_messages()]; attempt=1; failure=None; record=None
        try: record=chain.invoke({'ticket':row.text})
        except OutputParserException as e:
            raw=captured["raw"]
            try: parsed=json.loads(raw); failure='urgency' if parsed.get('urgency')==7 else 'category'
            except ValueError: failure='invalid_json'
            failures.append(failure); messages += [{'role':'assistant','content':raw},{'role':'user','content':'VALIDATION ERROR: '+str(e)}]; record,retries,_=parse_with_retry(messages,parser,max_retries=1); attempt+=retries
        records.append(dict(ticket_id=row.ticket_id,status='valid' if record else 'manual_review',attempts=attempt,record=record.model_dump() if record else None))
    with open('outputs/ticket_extractions.jsonl','w') as f:
        for r in records: f.write(json.dumps(r)+'\n')
    valid=[r for r in records if r['record']]; lines += [f'First pass valid: {sum(r["attempts"]==1 for r in valid)}; after retry: {sum(r["attempts"]==2 for r in valid)}; manual_review: {len(records)-len(valid)}.',f'First failures: {pd.Series(failures).value_counts().to_dict()}; rate limits: {stats["rate_limits"]}. Refund: {sum(r["record"]["wants_refund"] for r in valid)}; null ID: {sum(r["record"]["subscriber_id"] is None for r in valid)}.','Manual-review tickets would be queued for human verification, not silently dropped.']; return lines


def main():
    """Run the client, classification and extraction evaluations."""
    tickets=pd.read_csv('data/raw/tickets.csv'); lines=['## Client demonstrations']+client_demo(); Path('outputs/part_d_client.md').write_text('\n\n'.join(lines)); lines=['## Classification']+run_classification(tickets)+['## Validated extraction']+run_extraction(tickets); Path('outputs/part_d_tickets.md').write_text('\n\n'.join(lines)); print('Ticket pipelines complete')

if __name__=='__main__': main()
