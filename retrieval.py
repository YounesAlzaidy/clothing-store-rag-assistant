"""Local text retrieval with BM25, semantic search, and rank fusion."""
import math
import re
from collections import Counter
from pathlib import Path

def tokenize(value):
	return re.findall(r"\w+", value.casefold())

def bm25(documents, query):
	tokens = [tokenize(doc) for doc in documents]
	n = len(tokens)
	if not n:
		return []
	avg = sum(map(len, tokens)) / n
	if not avg:
		return []
	terms = set(tokenize(query))
	df = Counter(term for doc in tokens for term in set(doc))
	scores = []
	for doc in tokens:
		freq = Counter(doc)
		score = 0.0
		for term in terms:
			if not freq[term]:
				continue
			idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
			norm = 1.5 * (0.25 + 0.75 * len(doc) / avg)
			score += idf * 2.5 * freq[term] / (freq[term] + norm)
		scores.append(score)
	return sorted([(i, s) for i, s in enumerate(scores) if s > 0],
		key=lambda pair: (-pair[1], pair[0]))

def semantic(documents, query, model_path):
    if not documents:
        return []
    if not Path(model_path).is_dir():
        raise ValueError("model_path must be a local directory")
    import torch
    import os
    os.environ.setdefault('USE_TF', '0')
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModel.from_pretrained(model_path, local_files_only=True).eval()
    def encode(texts):
        batch = tokenizer(texts, padding=True, truncation=True, max_length=512,
                          return_tensors="pt")
        with torch.no_grad():
            vectors = model(**batch).last_hidden_state[:, 0]
        return torch.nn.functional.normalize(vectors, p=2, dim=1)
    vectors = torch.cat([encode(documents[i:i+16]) for i in range(0, len(documents), 16)])
    q = encode(["Represent this sentence for searching relevant passages: " + query])[0]
    scores = (vectors @ q).tolist()
    return sorted(enumerate(scores), key=lambda pair: (-pair[1], pair[0]))

def reciprocal_rank_fusion(*rankings, k=60):
    scores = {}
    for ranking in rankings:
        for rank, (index, _) in enumerate(ranking, 1):
            scores[index] = scores.get(index, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
