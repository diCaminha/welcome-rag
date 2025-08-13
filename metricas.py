import re
from collections import Counter

def normalize_text(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r'\s+', ' ', s)
    # remove pontuação simples
    s = re.sub(r'[^\w\sÁ-ú]', '', s)
    return s

def em(pred: str, gold: str) -> float:
    return float(normalize_text(pred) == normalize_text(gold))

def f1_token(pred: str, gold: str) -> float:
    p = normalize_text(pred).split()
    g = normalize_text(gold).split()
    if not p and not g: 
        return 1.0
    if not p or not g:
        return 0.0
    cp = Counter(p)
    cg = Counter(g)
    overlap = sum((cp & cg).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(p)
    recall    = overlap / len(g)
    return 2 * precision * recall / (precision + recall)

def contains_snippet(text: str, snippet: str) -> bool:
    nt = normalize_text(text)
    ns = normalize_text(snippet)
    return ns in nt

def retrieval_metrics(retrieved_docs, support_snippet: str):
    if not retrieved_docs:
        return {"recall_at_k": 0.0, "context_precision": 0.0}
    hits = [contains_snippet(d.page_content, support_snippet) for d in retrieved_docs]
    recall_at_k = 1.0 if any(hits) else 0.0
    context_precision = sum(hits) / len(retrieved_docs)
    return {"recall_at_k": recall_at_k, "context_precision": context_precision}