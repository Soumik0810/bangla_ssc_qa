import math
import re
import time
from collections import Counter
from .config import location, write_json, read_json
from .data import normalize, split_rows

def tokens(text):
    # Keep Bengali combining marks with their letters; preserve operators as individual tokens.
    return re.findall(r'[\u0980-\u09ff]+|[^\W_]+|[^\w\s]|_', normalize(text).casefold())

class BM25:
    def __init__(self, docs):
        self.docs = docs
        self.tf = [Counter(tokens(d['text'])) for d in docs]
        self.lengths = [sum(c.values()) for c in self.tf]
        self.avg = sum(self.lengths) / max(1, len(docs))
        self.df = Counter(t for c in self.tf for t in c)

    def rank(self, query):
        scores = []
        for i, counts in enumerate(self.tf):
            score = 0.
            for t in set(tokens(query)):
                n = counts.get(t, 0)
                idf = math.log(1 + (len(self.docs) - self.df[t] + .5) / (self.df[t] + .5))
                score += idf * n * 2.5 / (n + 1.5 * (.25 + .75 * self.lengths[i] / max(self.avg, 1)))
            scores.append((i, score))
        return sorted(scores, key=lambda x: (-x[1], x[0]))

def build_index(dataset, method='bm25'):
    if method not in {'bm25', 'hybrid'}: raise ValueError('Invalid retriever')
    docs = []
    model_repo = 'intfloat/multilingual-e5-small'
    encoder = None
    if method == 'hybrid':
        from sentence_transformers import SentenceTransformer
        encoder = SentenceTransformer(model_repo, device='cpu')
    # Only training QA is allowed into this default knowledge base.
    for r in split_rows(dataset, 'train'):
        text = 'Question: ' + r['question'] + '\nSolution: ' + r['answer']
        if encoder:
            offsets = encoder.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)['offset_mapping']
            chunks = [text[offsets[start][0]:offsets[min(start+384,len(offsets))-1][1]] for start in range(0,len(offsets),320)]
        else:
            chunks = [text[start:start+1100] for start in range(0,len(text),900)]
        for i, chunk in enumerate(chunks):
            docs.append({'id': r['id'] + '_' + str(i), 'row_id': r['id'], 'source_id': r['source_id'], 'text': chunk})
    ident = 'idx_' + dataset[3:] + '_' + method
    folder = location('indexes', ident)
    write_json(folder / 'docs.json', docs)
    if method == 'hybrid':
        import numpy as np
        vectors = encoder.encode(['passage: ' + d['text'] for d in docs], normalize_embeddings=True, show_progress_bar=True)
        np.save(folder / 'vectors.npy', vectors)
    manifest = {'id': ident, 'dataset': dataset, 'method': method, 'chunks': len(docs),
                'corpus_split': 'train', 'embedding_model': model_repo if method == 'hybrid' else None,
                'created': time.time(), 'chunk_size': 384 if method=='hybrid' else 1100,
                'overlap': 64 if method=='hybrid' else 200, 'chunk_unit': 'e5_tokens' if method=='hybrid' else 'characters'}
    write_json(folder / 'manifest.json', manifest)
    return manifest

class Retriever:
    def __init__(self, ident, dataset):
        folder = location('indexes', ident)
        self.manifest = read_json(folder / 'manifest.json')
        if self.manifest['dataset'] != dataset: raise ValueError('Index belongs to a different dataset')
        self.docs = read_json(folder / 'docs.json')
        self.bm = BM25(self.docs)
        if self.manifest['method'] == 'hybrid':
            import numpy as np
            from sentence_transformers import SentenceTransformer
            self.encoder = SentenceTransformer(self.manifest['embedding_model'], device='cpu')
            self.vectors = np.load(folder / 'vectors.npy', allow_pickle=False)

    def search(self, query, k=3):
        rank = self.bm.rank(query)
        if self.manifest['method'] == 'hybrid':
            vec = self.encoder.encode(['query: ' + query], normalize_embeddings=True)[0]
            dense = sorted(enumerate(self.vectors @ vec), key=lambda x: -x[1])
            scores = Counter()
            for ranking in [rank[:50], dense[:50]]:
                for pos, (i, _) in enumerate(ranking): scores[i] += 1 / (60 + pos + 1)
            rank = scores.most_common()
        return [dict(self.docs[i], score=float(score)) for i, score in rank[:k] if score > 0]
