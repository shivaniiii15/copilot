import os
import time
import warnings
import mock_llm

BASE_DELAY=0.05
stats={'rate_limits':0,'length':0,'posts':0}


def reset_stats():
    """Reset client statistics and the deterministic mock call counter."""
    stats.update(rate_limits=0,length=0,posts=0); mock_llm.reset()


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Return chat text, retrying only rate-limit failures up to three times."""
    live=os.getenv('LLM_MODE','mock').lower()=='live'
    if live:
        import requests
        key=os.getenv('OPENROUTER_API_KEY')
        if not key: raise RuntimeError('OPENROUTER_API_KEY is required in live mode')
        post=requests.post
    else:
        key='offline-mock'; post=mock_llm.post
    headers={'Authorization':f'Bearer {key}','Content-Type':'application/json'}
    payload={'model':'openai/gpt-4o-mini','messages':messages,'temperature':temperature,'max_tokens':max_tokens}
    for n in range(4):
        stats['posts']+=1; response=post(mock_llm.URL,headers=headers,json=payload,timeout=30)
        if response.status_code==200:
            choice=response.json()['choices'][0]
            if choice['finish_reason']=='length':
                stats['length']+=1; warnings.warn('LLM response truncated: finish_reason=length')
            return choice['message']['content']
        if response.status_code==429:
            stats['rate_limits']+=1
            if n<3:
                time.sleep(BASE_DELAY*2**n); continue
        raise RuntimeError(f'LLM HTTP {response.status_code}: {response.text}')


def prompt_call(prompt_value):
    """Convert LangChain messages to OpenRouter roles and call the client."""
    roles={'system':'system','human':'user','ai':'assistant'}
    return call_llm([{'role':roles[m.type],'content':m.content} for m in prompt_value.to_messages()])
