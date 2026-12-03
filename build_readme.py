from pathlib import Path
import platform
from importlib.metadata import version,PackageNotFoundError


def main():
    """Assemble all measured run reports into the single required README."""
    sections=['# Overview','Synthetic Tata Play Subscriber Retention & Support Copilot: clean data, leakage-aware churn prediction, subscriber segmentation, revenue ranking, and offline policy-grounded support. No real Tata Play data or policies are used.','# Reproduce','Use Python 3.11 or 3.12 and SQLite 3.25+. Run from the repository root. SentenceTransformerEmbeddingFunction uses all-MiniLM-L6-v2 and downloads the free model on first use. If PyTorch cannot be installed, omit sentence-transformers from requirements before installation and set EMBEDDING_MODE=onnx to use Chroma ONNXMiniLM_L6_V2. The offline mock requires no key.','1. `python -m venv .venv`\n2. Activate: `source .venv/bin/activate` (Windows PowerShell: `.venv\\Scripts\\Activate.ps1`)\n3. `python -m pip install -r requirements.txt`\n4. `python -m pip freeze > requirements.txt`\n5. `python generate_data.py`\n6. `python part_a.py`\n7. `python part_b.py`\n8. `python part_c.py`\n9. `python part_d_tickets.py`\n10. `python policy_rag.py`\n11. `python copilot.py`\n12. `python build_readme.py`','Expected generator line: `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5` (verified in the initial build).']
    versions=[]
    for name in ['numpy','pandas','scikit-learn','joblib','pydantic','langchain-core','chromadb','sentence-transformers']:
        try: versions.append(f'{name} {version(name)}')
        except PackageNotFoundError: versions.append(f'{name} not installed')
    sections+=['Execution environment used to assemble these reports: Python '+platform.python_version()+'; '+', '.join(versions)+'.']
    for part,files in [('A',['part_a']),('B',['part_b']),('C',['part_c']),('D',['part_d_client','part_d_tickets','part_d_rag','part_d_briefs'])]:
        sections.append('# Part '+part)
        for name in files:
            path=Path('outputs',name+'.md'); sections.append(path.read_text() if path.exists() else f'**Not executed: {name}.** Run the corresponding script after installing required dependencies. No measured results are claimed for this stage.')
        if part=='D': sections.append('The default client uses mock_llm.post. Optional live mode: set LLM_MODE=live and OPENROUTER_API_KEY in the environment and install requests. Never commit keys. A .env file is ignored, but environment variables must be loaded by the shell. No live endpoint was tested.')
    sections+=['# Limitations and Next Steps','The source data and policy text are fictional. Only one observation window is available; use temporal holdouts and real drift monitoring before deployment. The deterministic mock is not evidence of real LLM performance. The retrospective priority list and spend training on known stayers are not prospective evaluation. The retrieval threshold is calibrated on a small set and may be unstable. Offer history, approvals and coupon conflicts need verification before sending real offers. Review and rerun all code yourself before submitting under your course academic-integrity rules.']
    Path('README.md').write_text('\n\n'.join(sections)+'\n')

if __name__=='__main__': main()
