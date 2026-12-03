from pathlib import Path
import re
import os
import pandas as pd
import mock_llm
from llm_client import call_llm,reset_stats

FALLBACK="I don't have enough information to answer that."
GROUNDED='POLICY ASSISTANT. Answer using only the context below. If the context does not contain the answer, say I don\'t have enough information to answer that.'


def chunk_text(text,size=400,overlap=60):
    """Split text into overlapping character windows without redundant tails."""
    if size<=overlap or overlap<0: raise ValueError('size must exceed nonnegative overlap')
    return [text[start:start+size] for start in range(0,len(text),size-overlap) if start+overlap<len(text)]


class PolicyStore:
    """In-memory Chroma cosine index of policy document chunks."""
    def __init__(self,size=400,overlap=60):
        import chromadb
        from chromadb.utils import embedding_functions
        self.client=chromadb.Client(); name=f'policy_{size}_{overlap}'
        try: self.client.delete_collection(name)
        except Exception: pass
        self.embedding_mode=os.getenv('EMBEDDING_MODE','sentence-transformers')
        embedding=(embedding_functions.ONNXMiniLM_L6_V2() if self.embedding_mode=='onnx' else embedding_functions.SentenceTransformerEmbeddingFunction(model_name='all-MiniLM-L6-v2'))
        self.collection=self.client.create_collection(name=name,embedding_function=embedding,metadata={'hnsw:space':'cosine'})
        ids=[]; texts=[]; metadata=[]; self.documents={}; self.counts={}
        for path in sorted(Path('data/policies').glob('*.txt')):
            text=path.read_text(); self.documents[path.name]=text; chunks=chunk_text(text,size,overlap); self.counts[path.name]=len(chunks)
            for i,chunk in enumerate(chunks): ids.append(f'{path.name}:{i}'); texts.append(chunk); metadata.append({'source':path.name,'chunk':i})
        self.collection.add(ids=ids,documents=texts,metadatas=metadata)

    def retrieve(self,query,k=3):
        """Return the nearest chunks, their source files and cosine similarities."""
        hits=self.collection.query(query_texts=[query],n_results=min(k,self.collection.count()),include=['documents','metadatas','distances'])
        return [{'source':m['source'],'similarity':1-float(d),'text':t} for m,d,t in zip(hits['metadatas'][0],hits['distances'][0],hits['documents'][0])]

    def answer(self,question,threshold=.32,grounded=True):
        """Retrieve context and answer, rejecting low-similarity grounded queries."""
        hits=self.retrieve(question)
        if grounded and (not hits or hits[0]['similarity']<threshold): return FALLBACK,[]
        system=GROUNDED if grounded else 'POLICY ASSISTANT. Answer the question.'
        return call_llm([{'role':'system','content':system},{'role':'user','content':f'CONTEXT:\n{format_context(hits)}\nQUESTION:\n{question}'}]),[h['source'] for h in hits]


def format_context(hits):
    """Format retrieved chunks with one source label per chunk."""
    return '\n\n'.join(f'[{h["source"]}]\n{h["text"]}' for h in hits)


def keyword_baseline(documents,question):
    """Choose the policy sharing the largest set of non-stop words."""
    def words(text): return set(re.findall(r'[a-z]+',text.lower()))-mock_llm.STOP
    q=words(question); return max(sorted(documents),key=lambda name:len(q & words(documents[name])))


def contains_fact(text,fact):
    """Check expected fact despite whitespace at a chunk boundary."""
    return ' '.join(fact.lower().split()) in ' '.join(text.lower().split())


def main():
    """Evaluate retrieval, calibrate rejection, compare prompts and chunk sizes."""
    reset_stats(); evaluation=pd.read_csv('data/raw/policy_eval.csv').fillna(''); store=PolicyStore(); rows=[]
    for r in evaluation.itertuples():
        hits=store.retrieve(r.question); rows.append(dict(question=r.question,expected_file=r.expected_file,expected_fact=r.expected_fact,top1_source=hits[0]['source'],top1_similarity=hits[0]['similarity'],hit_at_3=bool(r.expected_file and r.expected_file in [h['source'] for h in hits]),keyword_source=keyword_baseline(store.documents,r.question)))
    results=pd.DataFrame(rows); known=results.expected_file.ne(''); yes=results.loc[known,'top1_similarity']; no=results.loc[~known,'top1_similarity']; threshold=float((yes.min()+no.max())/2); margin=float(yes.min()-no.max()); Path('outputs/rag_threshold.txt').write_text(str(threshold));
    results['grounded_answer']=[store.answer(q,threshold)[0] for q in results.question]; results['ungrounded_answer']=[store.answer(q,threshold,grounded=False)[0] for q in results.question]
    good=sum(contains_fact(r.grounded_answer,r.expected_fact) for r in results[known].itertuples()); rejected=results.loc[~known,'grounded_answer'].eq(FALLBACK).sum(); top1=results.loc[known,'top1_source'].eq(results.loc[known,'expected_file']).sum(); baseline=results.loc[known,'keyword_source'].eq(results.loc[known,'expected_file']).sum()
    columns=['question','expected_file','top1_source','top1_similarity','hit_at_3','grounded_answer','ungrounded_answer']; results[columns].to_csv('outputs/rag_eval.csv',index=False)
    lines=['## Policy retrieval',f'400/60 chunk counts: {store.counts}; total {sum(store.counts.values())}. {store.embedding_mode}, cosine distance.',f'Top-3 hits {results.hit_at_3.sum()}/12; top-1 {top1}/12; keyword top-1 {baseline}/12.',f'Answerable similarities: min {yes.min():.4f}, max {yes.max():.4f}, mean {yes.mean():.4f}; unanswerable: {no.tolist()}. Threshold {threshold:.4f}, gap {margin:.4f}.',f'Closest unanswerable: {results.loc[no.idxmax(),"question"]}. Shared concepts can increase similarity without supporting the requested fact. Semantic embeddings capture paraphrases beyond exact overlap, but do not establish answerability.',f'Grounded correct facts: {good}/12; exact rejections {rejected}/4. Ungrounded distinct answers: {results.ungrounded_answer.unique().tolist()}.','```text\n'+results[columns].to_string(index=False)+'\n```']
    for size,overlap in [(400,60),(200,30)]:
        st=store if size==400 else PolicyStore(size,overlap); fact_hits=0; correct=0
        for r in results[known].itertuples():
            hits=st.retrieve(r.question); fact_hits+=any(contains_fact(h['text'],r.expected_fact) for h in hits); correct+=contains_fact(st.answer(r.question,threshold=0)[0],r.expected_fact)
        lines.append(f'Chunk size {size}/{overlap}: {sum(st.counts.values())} chunks, top-3 fact hits {fact_hits}/12, grounded fact answers {correct}/12 (no calibrated rejection on known-answer subset).')
    lines.append('Smaller chunks cut sentences and reduce useful context. A matching fragment may omit the condition or exact fact that the answer needs; the threshold was calibrated on this small evaluation set and the margin is fragile.')
    Path('outputs/part_d_rag.md').write_text('\n\n'.join(lines)); print('RAG complete')

if __name__=='__main__': main()
