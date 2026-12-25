"""Persistent knowledge bases with hybrid (vector + BM25) search.

Layout on disk (no pickle anywhere):
    <base>/<slug>/meta.json     name, embedding model, documents, overview
    <base>/<slug>/chunks.json   chunk texts + metadata
    <base>/<slug>/vectors.npy   float32 matrix, one L2-normalised row per chunk
"""
import io
import json
import math
import os
import re
import shutil
import threading
import time
import unicodedata
import uuid
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

RRF_K = 60
LEXICAL_WEIGHT = 0.7
# Guards read-modify-write of a base across browser tabs (threads of one Streamlit process).
LOCK = threading.RLock()

_STOP = set(
    "a an and are as at be but by for from has have he her his i if in into is it its of "
    "on or our she so than that the their them they this to was we were what when where "
    "which who why will with you your".split())


class KBError(Exception):
    pass


def normalise(mat):
    mat = np.asarray(mat, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


# shortcut: English-only suffix stripping; other languages match on exact tokens. Swap in a
# real stemmer (e.g. snowballstemmer) if non-English keyword recall matters.
def _stem(tok):
    """Very light English suffix stripping so 'rate', 'rates' and 'rated' share a stem."""
    if tok.isascii() and tok.isalpha() and len(tok) > 3:
        for suf in ("ing", "ed", "es", "s"):
            if tok.endswith(suf) and len(tok) - len(suf) >= 3 and not (suf == "s" and tok[-2] == "s"):
                tok = tok[:-len(suf)]
                break
        if tok.endswith("e") and len(tok) > 3:
            tok = tok[:-1]
    return tok


def tokenize(text):
    # Combining marks (category M) stay inside words: Hindi vowel signs, Urdu/Arabic diacritics.
    words = "".join(c if c.isalnum() or c == "_" or unicodedata.category(c)[0] == "M" else " "
                    for c in text.lower()).split()
    return [_stem(t) for t in words if t not in _STOP and (len(t) > 1 or t.isdigit())]


class BM25:
    def __init__(self, token_lists, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.n = len(token_lists)
        self.dl = np.array([len(t) for t in token_lists], dtype=np.float32)
        self.avgdl = float(self.dl.mean()) if self.n else 1.0
        self.postings = defaultdict(list)
        for i, toks in enumerate(token_lists):
            for term, tf in Counter(toks).items():
                self.postings[term].append((i, tf))

    def scores(self, query_tokens):
        out = np.zeros(self.n, dtype=np.float32)
        for term in set(query_tokens):
            plist = self.postings.get(term)
            if not plist:
                continue
            df = len(plist)
            idf = math.log(1 + (self.n - df + 0.5) / (df + 0.5))
            for i, tf in plist:
                denom = tf + self.k1 * (1 - self.b + self.b * self.dl[i] / self.avgdl)
                out[i] += idf * tf * (self.k1 + 1) / denom
        return out


def embed_text(chunk):
    """Text that gets embedded / BM25-indexed: the chunk plus where it came from."""
    head = chunk.get("source", "")
    if chunk.get("page") is not None:
        head += f" · p.{chunk['page']}"
    if chunk.get("section"):
        head += f" · {chunk['section']}"
    return f"{head}\n{chunk['text']}"


def _atomic_write(path, data: bytes):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def slugify(name):
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", name).strip("-").lower()
    if re.fullmatch(r"con|prn|aux|nul|(com|lpt)\d", slug):   # Windows can't create these folders
        slug += "-kb"
    return slug[:40] or "kb"


class KnowledgeBase:
    def __init__(self, path, meta, chunks, vectors):
        self.path = Path(path)
        self.name = meta["name"]
        self.embed_model = meta["embed_model"]
        self.dim = int(meta["dim"])
        self.docs = meta.get("docs", {})
        self.overview = meta.get("overview")
        self.created = meta.get("created", time.time())
        self.chunks = chunks
        self.vectors = np.asarray(vectors, dtype=np.float32).reshape(-1, self.dim)
        self.rev = meta.get("rev")  # changes on every save
        self._bm25 = None
        self.version = 0  # bumped on every mutation (used for UI keys)

    # ------------------------------------------------------------ lifecycle
    @classmethod
    def create(cls, base, name, embed_model, dim):
        base = Path(base)
        base.mkdir(parents=True, exist_ok=True)
        slug, i = slugify(name), 2
        while (base / slug).exists():
            slug = f"{slugify(name)}-{i}"
            i += 1
        name = name.strip() or "Untitled"
        taken = {n.lower() for _, n in list_kbs(base)}
        label, i = name, 2
        while label.lower() in taken:       # two bases with one name look identical in the picker
            label = f"{name} ({i})"
            i += 1
        meta = {"name": label, "embed_model": embed_model,
                "dim": dim, "docs": {}, "overview": None, "created": time.time()}
        kb = cls(base / slug, meta, [], np.zeros((0, dim), np.float32))
        kb.save()
        return kb

    @classmethod
    def load(cls, path):
        path = Path(path)
        try:
            with LOCK:
                meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
                chunks = json.loads((path / "chunks.json").read_text(encoding="utf-8"))
                vectors = np.load(path / "vectors.npy", allow_pickle=False)
            if len(chunks) != len(vectors):
                raise ValueError(f"{len(chunks)} chunks vs {len(vectors)} vectors")
            return cls(path, meta, chunks, vectors)
        except Exception as e:  # noqa: BLE001
            raise KBError(f"Could not read knowledge base '{path.name}': {e!r}") from e

    def refresh(self):
        """Reload if the copy on disk was saved by someone else (or was deleted)."""
        with LOCK:
            try:
                rev = json.loads((self.path / "meta.json").read_text(encoding="utf-8")).get("rev")
            except Exception as e:  # noqa: BLE001
                raise KBError(f"Knowledge base '{self.path.name}' is gone or damaged.") from e
            if rev != self.rev:
                version = self.version
                self.__dict__.update(type(self).load(self.path).__dict__)
                self.version = version + 1

    @property
    def slug(self):
        return self.path.name

    def save(self):
        with LOCK:
            self._write()

    def _write(self):
        # shortcut: three files written one by one (each atomically); a crash in between is
        # caught by the length check in load(). Use SQLite if you need true transactions.
        self.path.mkdir(parents=True, exist_ok=True)
        self.rev = uuid.uuid4().hex
        buf = io.BytesIO()
        np.save(buf, self.vectors, allow_pickle=False)
        _atomic_write(self.path / "vectors.npy", buf.getvalue())
        _atomic_write(self.path / "chunks.json",
                      json.dumps(self.chunks, ensure_ascii=False).encode("utf-8"))
        meta = {"name": self.name, "embed_model": self.embed_model, "dim": self.dim,
                "docs": self.docs, "overview": self.overview, "created": self.created, "rev": self.rev}
        _atomic_write(self.path / "meta.json",
                      json.dumps(meta, ensure_ascii=False, indent=1).encode("utf-8"))

    # ------------------------------------------------------------ documents
    def find_doc(self, name=None, origin=None, note=False):
        for d in self.docs.values():
            if origin and d.get("origin") == origin:
                return d
            # a pasted note and a file with the same name are different documents
            if (not origin and not d.get("origin") and d["name"] == name
                    and (d.get("kind") == "note") == note):
                return d
        return None

    def add_document(self, doc, chunks, vectors):
        """chunks: dicts with text/page/section/source. vectors: (n, dim) normalised."""
        vectors = np.asarray(vectors, dtype=np.float32)
        if len(chunks) != len(vectors) or vectors.shape[1] != self.dim:
            raise KBError("Chunk/vector mismatch while adding a document.")
        doc = dict(doc, id=doc.get("id") or uuid.uuid4().hex[:12], n_chunks=len(chunks))
        for c in chunks:
            c["id"] = uuid.uuid4().hex[:12]
            c["doc_id"] = doc["id"]
        self.docs[doc["id"]] = doc
        self.chunks.extend(chunks)
        self.vectors = np.vstack([self.vectors, vectors])
        self._touch()
        return doc

    def remove_document(self, doc_id):
        keep = [i for i, c in enumerate(self.chunks) if c["doc_id"] != doc_id]
        self.chunks = [self.chunks[i] for i in keep]
        self.vectors = self.vectors[keep] if keep else np.zeros((0, self.dim), np.float32)
        self.docs.pop(doc_id, None)
        self._touch()

    def _touch(self):
        self._bm25 = None
        self.version += 1

    # --------------------------------------------------------------- search
    def _get_bm25(self):
        if self._bm25 is None:
            self._bm25 = BM25([tokenize(embed_text(c)) for c in self.chunks])
        return self._bm25

    def search(self, qvec, query, pool=15, doc_ids=None, hybrid=True):
        """Return up to `pool` candidate hits, best first.

        Vector similarity and BM25 keyword rankings are fused with Reciprocal Rank
        Fusion, which catches both paraphrases (vectors) and exact names, numbers
        and rare terms (BM25).
        """
        n = len(self.chunks)
        if n == 0:
            return []
        if doc_ids:
            allowed = set(doc_ids)
            cand = np.array([i for i, c in enumerate(self.chunks) if c["doc_id"] in allowed])
        else:
            cand = np.arange(n)
        if len(cand) == 0:
            return []

        # shortcut: brute-force scan, instant up to ~100k passages; switch to an ANN index
        # (hnswlib/FAISS) beyond that.
        cos = self.vectors @ np.asarray(qvec, dtype=np.float32)
        fused = defaultdict(float)
        for r, i in enumerate(cand[np.argsort(-cos[cand])][:pool]):
            fused[int(i)] += 1.0 / (RRF_K + r + 1)

        bm = None
        if hybrid:
            bm = self._get_bm25().scores(tokenize(query))
            for r, i in enumerate(cand[np.argsort(-bm[cand])][:pool]):
                if bm[i] > 0:
                    fused[int(i)] += LEXICAL_WEIGHT / (RRF_K + r + 1)

        ranked = sorted(fused, key=fused.get, reverse=True)[:pool]
        return [{"idx": i, "chunk": self.chunks[i], "cosine": float(cos[i]),
                 "bm25": float(bm[i]) if bm is not None else 0.0, "score": fused[i]}
                for i in ranked]

    def mmr_select(self, hits, k, lam=0.7):
        """Pick k hits balancing relevance and diversity (avoids near-duplicates)."""
        if len(hits) <= k:
            return list(hits)
        top = max(h["score"] for h in hits) or 1.0
        rel = [h["score"] / top for h in hits]
        vecs = self.vectors[[h["idx"] for h in hits]]
        chosen, remaining = [], list(range(len(hits)))
        while remaining and len(chosen) < k:
            best, best_s = None, -1e9
            for j in remaining:
                div = max((float(vecs[j] @ vecs[c]) for c in chosen), default=0.0)
                s = lam * rel[j] - (1 - lam) * div
                if s > best_s:
                    best, best_s = j, s
            chosen.append(best)
            remaining.remove(best)
        return [hits[j] for j in chosen]


# ------------------------------------------------------------------ registry
def list_kbs(base):
    base = Path(base)
    out = []
    if base.exists():
        for p in sorted(base.iterdir()):
            try:
                meta = json.loads((p / "meta.json").read_text(encoding="utf-8"))
                out.append((p.name, meta["name"], meta.get("created", 0)))
            except Exception:  # noqa: BLE001
                continue
    return [(s, n) for s, n, _ in sorted(out, key=lambda t: t[2])]


def delete_kb(base, slug):
    base = Path(base).resolve()
    target = (base / slug).resolve()
    if target.parent != base or not target.exists():
        raise KBError("Invalid knowledge base.")
    shutil.rmtree(target)
