"""Modular recommendation backend for BookForYou.

Supports:
- Pre-computed catalog lookup (< 0.1 s): cached SBERT vectors + BART/catalog trope tags
- Multi-book catalog queries: L2-normalized mean SBERT vector + union of trope tags
- Live inference baselines: fine-tuned BART (models/bart-tropes) & BART zero-shot (bart-large-mnli)
- Fast free-text extractors: Modular SBERT k-NN + SHA-256 query cache, Fast Closed-Vocab
- Worked-example mode over data/sample.json (5 books A..E, queries Q1/Q2)
- Stage 2 ATO & Late Fusion re-ranking with full calculation & per-query evaluation metrics
"""
import hashlib
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import torch
from transformers import (
    AutoModel,
    AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    pipeline,
)

import tags as tags_mod

SBERT_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
BART_ZEROSHOT_ID = "facebook/bart-large-mnli"
MAX_TOKENS = 256

DEMO_PRESETS = [
    {
        "catalog_idx": 5622,
        "query_id": "Q1",
        "label": "A World Without Princes (The School for Good and Evil, #2)",
        "theme": "Magic Academy / Fairy Tale Retelling",
    },
    {
        "catalog_idx": 10518,
        "query_id": "Q2",
        "label": "The Marriage Lie",
        "theme": "Psychological Thriller / Suspense",
    },
    {
        "catalog_idx": 17008,
        "query_id": "Q3",
        "label": "Fangirl",
        "theme": "YA Contemporary / Coming of Age",
    },
    {
        "catalog_idx": 4726,
        "query_id": "Q4",
        "label": "Glass Sword (Red Queen, #2)",
        "theme": "YA High Fantasy / Magic / Royalty",
    },
    {
        "catalog_idx": 21194,
        "query_id": "Q5",
        "label": "The Witch Hunter (The Witch Hunter, #1)",
        "theme": "Historical Fantasy / Witch",
    },
]

FREETEXT_PRESETS = {
    "Magic Academy + Enemies-to-Lovers (YA Fantasy)": (
        "Sent to a hidden academy of magic and deadly trials, a fierce young mage must survive "
        "brutal enchantments and court conspiracies. Forced to train alongside her arrogant rival, "
        "their bitter hostility slowly shifts into forbidden attraction as an ancient curse threatens "
        "to shatter the kingdom."
    ),
    "Small-Town Murder Mystery & Detective": (
        "When a prominent local heiress is found murdered inside her locked manor, a cynical "
        "detective returns to the quiet English village to uncover decades of buried family secrets, "
        "false alibis, and a killer hiding in plain sight."
    ),
}


def resolve_device(device: str = "auto") -> str:
    """Resolve 'auto', 'cuda', or 'cpu' safely."""
    if device == "cuda":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def _sync_device(device: str) -> None:
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()


def _load_hf_pair(model_id_or_path: str, model_cls):
    """Load tokenizer and model preferring local cache before remote lookup."""
    try:
        tok = AutoTokenizer.from_pretrained(model_id_or_path, local_files_only=True)
        mod = model_cls.from_pretrained(model_id_or_path, local_files_only=True)
    except OSError:
        tok = AutoTokenizer.from_pretrained(model_id_or_path)
        mod = model_cls.from_pretrained(model_id_or_path)
    return tok, mod


def _dcg(rels: list[int]) -> float:
    return float(sum(r / math.log2(i + 2) for i, r in enumerate(rels)))


class BookForYouEngine:
    """BookForYou recommendation engine with pre-computed, modular fast, sample, and live modes."""

    def __init__(self, base_dir: str | Path | None = None):
        self.base_dir = Path(base_dir).resolve() if base_dir else Path(__file__).resolve().parent
        books_path = self.base_dir / "data" / "books.jsonl"
        vocab_path = self.base_dir / "data" / "vocab.json"
        emb_path = self.base_dir / "data" / "cache" / "emb.npy"
        qtags_path = self.base_dir / "data" / "cache" / "query_tags.json"
        self.sample_path = self.base_dir / "data" / "sample.json"
        self.freetext_cache_path = self.base_dir / "data" / "cache" / "freetext_cache.json"
        self.bart_dir = self.base_dir / "models" / "bart-tropes"

        self.catalog: list[dict] = []
        with books_path.open("r", encoding="utf-8") as f:
            for line in f:
                book = json.loads(line)
                if book.get("in_catalog"):
                    self.catalog.append(book)

        self.id_to_idx = {b["id"]: i for i, b in enumerate(self.catalog)}
        self.tagsets = [set(b["tags"]) for b in self.catalog]

        self.popular_mask = np.zeros(len(self.catalog), dtype=bool)
        if self.catalog:
            top_pop = np.argsort([-int(b.get("n_ratings", 0)) for b in self.catalog])[:1000]
            self.popular_mask[top_pop] = True

        with vocab_path.open("r", encoding="utf-8") as f:
            vocab_dict = json.load(f)
        self.vocab = list(vocab_dict.keys())
        self.vocab_set = set(self.vocab)
        self.tag_to_ix = {t: i for i, t in enumerate(self.vocab)}

        self.M = np.zeros((len(self.catalog), len(self.vocab)), dtype=np.float32)
        for i, b in enumerate(self.catalog):
            for t in b["tags"]:
                ix = self.tag_to_ix.get(t)
                if ix is not None:
                    self.M[i, ix] = 1.0
        df = self.M.sum(axis=0)
        n_docs = float(max(len(self.catalog), 1))
        # Smoothed IDF downweights ultra-common umbrella tags (e.g., fiction) in k-NN voting.
        self.tag_idf = (np.log((n_docs + 1.0) / (df + 1.0)) + 1.0).astype(np.float32)

        self.E = np.load(emb_path).astype(np.float32, copy=False)
        if self.E.shape[0] != len(self.catalog):
            raise ValueError(
                f"Embedding row mismatch: emb.npy has {self.E.shape[0]} rows, "
                f"but catalog has {len(self.catalog)} books."
            )

        self.bart_query_tags: dict[int, list[str]] = {}
        if qtags_path.exists():
            with qtags_path.open("r", encoding="utf-8") as f:
                raw_qt = json.load(f)
            self.bart_query_tags = {int(k): list(v) for k, v in raw_qt.items()}

        self.freetext_cache: dict[str, dict] = {}
        if self.freetext_cache_path.exists():
            try:
                with self.freetext_cache_path.open("r", encoding="utf-8") as f:
                    self.freetext_cache = json.load(f)
            except json.JSONDecodeError:
                self.freetext_cache = {}

        self._sbert_models: dict[str, tuple] = {}
        self._bart_models: dict[str, tuple] = {}
        self._bart_zs_pipelines: dict[str, object] = {}
        self._vocab_embs: dict[tuple[str, tuple[str, ...]], np.ndarray] = {}
        self._sample_cache: dict | None = None

    def _get_sbert(self, device: str) -> tuple:
        dev = resolve_device(device)
        if dev not in self._sbert_models:
            tok, mod = _load_hf_pair(SBERT_MODEL_ID, AutoModel)
            mod = mod.to(dev).eval()
            self._sbert_models[dev] = (tok, mod)
        return self._sbert_models[dev]

    def _get_bart(self, device: str) -> tuple:
        dev = resolve_device(device)
        if dev not in self._bart_models:
            if not self.bart_dir.exists():
                raise FileNotFoundError(f"Fine-tuned BART model not found at {self.bart_dir}")
            tok, mod = _load_hf_pair(str(self.bart_dir), AutoModelForSeq2SeqLM)
            mod = mod.to(dev).eval()
            self._bart_models[dev] = (tok, mod)
        return self._bart_models[dev]

    def _get_bart_zeroshot(self, device: str):
        dev = resolve_device(device)
        if dev not in self._bart_zs_pipelines:
            tok, mod = _load_hf_pair(BART_ZEROSHOT_ID, AutoModelForSequenceClassification)
            self._bart_zs_pipelines[dev] = pipeline(
                "zero-shot-classification",
                model=mod,
                tokenizer=tok,
                device=0 if dev == "cuda" else -1,
            )
        return self._bart_zs_pipelines[dev]

    def warm_models(
        self,
        device: str = "auto",
        include_bart: bool = True,
        include_sbert: bool = True,
        include_zeroshot: bool = False,
    ) -> str:
        """Pre-load neural models onto target device so inference latency excludes cold load."""
        dev = resolve_device(device)
        if include_sbert:
            self._get_sbert(dev)
        if include_bart:
            self._get_bart(dev)
        if include_zeroshot:
            self._get_bart_zeroshot(dev)
        return dev

    def _encode_sbert_batch(
        self,
        texts: list[str],
        device: str = "auto",
        clean_fn=tags_mod.clean_text,
    ) -> np.ndarray:
        dev = resolve_device(device)
        tok, mod = self._get_sbert(dev)
        cleaned = [clean_fn(t) for t in texts]
        enc = tok(cleaned, truncation=True, max_length=MAX_TOKENS, padding=True, return_tensors="pt").to(dev)
        with torch.no_grad():
            h = mod(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            vecs = torch.nn.functional.normalize((h * mask).sum(1) / mask.sum(1), dim=1)
        return vecs.detach().cpu().numpy().astype(np.float32)

    def encode_sbert(self, text: str, device: str = "auto", clean_fn=tags_mod.clean_text) -> np.ndarray:
        """Encode synopsis with all-MiniLM-L6-v2 mean pooling and L2 normalization."""
        return self._encode_sbert_batch([text], device=device, clean_fn=clean_fn)[0]

    def _get_vocab_embeddings(self, vocab_list: list[str], device: str = "auto") -> np.ndarray:
        dev = resolve_device(device)
        key = (dev, tuple(vocab_list))
        if key not in self._vocab_embs:
            self._vocab_embs[key] = self._encode_sbert_batch(
                vocab_list, device=dev, clean_fn=lambda x: x
            )
        return self._vocab_embs[key]

    def extract_tropes_bart(self, text: str, device: str = "auto", num_beams: int = 4) -> list[str]:
        """Generate trope tags using the fine-tuned BART-base model."""
        dev = resolve_device(device)
        tok, mod = self._get_bart(dev)
        cleaned = tags_mod.clean_text(text)
        enc = tok([cleaned], truncation=True, max_length=MAX_TOKENS, padding=True, return_tensors="pt").to(dev)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
            gen = mod.generate(**enc, num_beams=num_beams, max_new_tokens=64)
        decoded = tok.batch_decode(gen, skip_special_tokens=True)[0]
        extracted: list[str] = []
        for piece in decoded.split(","):
            t = piece.strip().lower()
            if t and t not in extracted:
                extracted.append(t)
        return extracted

    def extract_tropes_bart_zeroshot(
        self,
        text: str,
        vocab_list: list[str] | None = None,
        top_n: int = 8,
        device: str = "auto",
    ) -> list[str]:
        """Classify tropes from vocabulary using zero-shot BART (facebook/bart-large-mnli)."""
        dev = resolve_device(device)
        zs = self._get_bart_zeroshot(dev)
        vlist = sorted(vocab_list if vocab_list is not None else self.vocab)
        cleaned = tags_mod.clean_synopsis(text)
        out = zs(
            cleaned,
            vlist,
            hypothesis_template="This story has the trope: {}.",
            multi_label=True,
            batch_size=32,
        )
        return [str(lbl).strip().lower() for lbl in out["labels"][:top_n]]

    def extract_tropes_knn(
        self,
        emb_vec: np.ndarray,
        top_neighbors: int = 25,
        top_n: int = 10,
        exclude_idx: int | None = None,
    ) -> list[str]:
        """Fast similarity-weighted k-NN trope extraction over pre-computed catalog vectors."""
        sims = self.E @ emb_vec
        if exclude_idx is not None:
            sims = sims.copy()
            sims[exclude_idx] = -np.inf
        k = min(top_neighbors, len(self.catalog) - (1 if exclude_idx is not None else 0))
        nbrs = np.argpartition(-sims, k - 1)[:k]
        weights = (np.clip(sims[nbrs], 0.0, None) @ self.M[nbrs]) * self.tag_idf
        total_w = float(weights.sum())
        if total_w <= 0.0:
            return []
        weights = weights / total_w
        ranked_ix = np.argsort(-weights, kind="stable")
        max_w = float(weights[ranked_ix[0]])
        selected: list[str] = []
        for ix in ranked_ix:
            w = float(weights[ix])
            if w <= 0.0:
                break
            if len(selected) >= 5 and w < 0.35 * max_w:
                break
            selected.append(self.vocab[int(ix)])
            if len(selected) >= top_n:
                break
        return selected

    def extract_tropes_closed_vocab(
        self,
        text: str,
        vocab_list: list[str] | None = None,
        top_n: int = 8,
        device: str = "auto",
        q_vec: np.ndarray | None = None,
    ) -> list[str]:
        """Fast regex + SBERT cosine matching against a closed trope vocabulary."""
        dev = resolve_device(device)
        vlist = list(vocab_list) if vocab_list is not None else list(self.vocab)
        cleaned = tags_mod.clean_synopsis(text).lower()
        direct = [t for t in vlist if re.search(rf"\b{re.escape(t)}\b", cleaned)]
        if len(direct) >= top_n:
            return direct[:top_n]
        if q_vec is None:
            q_vec = self.encode_sbert(cleaned, device=dev, clean_fn=tags_mod.clean_synopsis)
        v_embs = self._get_vocab_embeddings(vlist, device=dev)
        sims = v_embs @ q_vec
        direct_set = set(direct)
        ranked = [
            vlist[int(ix)]
            for ix in np.argsort(-sims, kind="stable")
            if vlist[int(ix)] not in direct_set
        ]
        return direct + ranked[: max(0, top_n - len(direct))]

    def load_sample_dataset(self, device: str = "auto") -> dict:
        """Lazily load and embed the 5-book worked-example dataset (data/sample.json)."""
        if self._sample_cache is not None:
            return self._sample_cache
        dev = resolve_device(device)
        with self.sample_path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        vocab = set(raw["vocab"])
        status_tags = set(raw["status_tags"])
        keep_plural = set(raw["keep_plural"])

        cat_items = list(raw["catalog"].items())
        cat_vecs = self._encode_sbert_batch(
            [item["synopsis"] for _, item in cat_items],
            device=dev,
            clean_fn=tags_mod.clean_synopsis,
        )
        sample_catalog: list[dict] = []
        sample_tagsets: list[set[str]] = []
        for (bid, item), vec in zip(cat_items, cat_vecs):
            _, _, _, _, curated = tags_mod.curate(item["tags"], vocab, status_tags, keep_plural)
            cset = set(curated)
            sample_tagsets.append(cset)
            sample_catalog.append(
                {
                    "id": bid,
                    "title": item["title"],
                    "description": tags_mod.clean_text(item["synopsis"]),
                    "tags": curated,
                    "popular": bool(item.get("popular", False)),
                    "n_ratings": 10000 if item.get("popular") else 250,
                    "vec": vec,
                }
            )

        q_items = list(raw["query_books"].items())
        q_vecs = self._encode_sbert_batch(
            [item["synopsis"] for _, item in q_items],
            device=dev,
            clean_fn=tags_mod.clean_synopsis,
        )
        sample_queries: dict[str, dict] = {}
        for (qid, item), vec in zip(q_items, q_vecs):
            _, _, _, _, curated_q = tags_mod.curate(item["tags"], vocab, status_tags, keep_plural)
            sample_queries[qid] = {
                "id": qid,
                "title": f"Query Book {qid}",
                "description": tags_mod.clean_text(item["synopsis"]),
                "cleaned": tags_mod.clean_synopsis(item["synopsis"]),
                "t_q": list(item.get("t_q", [])),
                "orig_tags": sorted(curated_q),
                "vec": vec,
            }

        self._sample_cache = {
            "vocab": sorted(vocab),
            "catalog": sample_catalog,
            "tagsets": sample_tagsets,
            "E": np.stack([b["vec"] for b in sample_catalog]).astype(np.float32),
            "popular_mask": np.array([b["popular"] for b in sample_catalog], dtype=bool),
            "queries": sample_queries,
        }
        return self._sample_cache

    def _save_freetext_cache(self) -> None:
        self.freetext_cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.freetext_cache_path.open("w", encoding="utf-8") as f:
            json.dump(self.freetext_cache, f)

    def _rank_candidates(
        self,
        *,
        corpus_records: list[dict],
        corpus_E: np.ndarray,
        corpus_tagsets: list[set[str]],
        corpus_popular: np.ndarray,
        query_title: str,
        query_desc: str,
        query_id: str | None,
        q_vec: np.ndarray,
        q_tags: list[str],
        tag_source: str,
        mode: str,
        device: str,
        lam: float,
        top_k: int,
        pool_size: int,
        exclude_idxs: set[int] | None,
        t_stage1a_ms: float,
        t_stage1b_embed_ms: float,
        eval_kind: str,
        query_orig_tags: set[str] | None = None,
        query_books: list[dict] | None = None,
    ) -> dict:
        lam = float(max(0.0, min(1.0, lam)))
        excl = set(exclude_idxs) if exclude_idxs else set()
        max_avail = len(corpus_records) - len(excl)
        eff_pool = max(1, min(int(pool_size), max_avail))
        eff_k = max(1, min(int(top_k), eff_pool))

        # Stage 1b retrieval
        t_ret0 = time.perf_counter()
        sims = corpus_E @ q_vec
        if excl:
            sims = sims.copy()
            for ix in excl:
                sims[ix] = -np.inf
        if eff_pool < len(sims):
            cand_raw = np.argpartition(-sims, eff_pool - 1)[:eff_pool]
        else:
            cand_raw = np.array([i for i in range(len(sims)) if i not in excl], dtype=np.int64)
        pool = cand_raw[np.argsort(-sims[cand_raw], kind="stable")]
        s_pool = sims[pool]
        t_stage1b_search_ms = (time.perf_counter() - t_ret0) * 1000.0
        t_stage1b_ms = t_stage1b_embed_ms + t_stage1b_search_ms

        # Stage 2 ATO & Late Fusion
        t_st2_0 = time.perf_counter()
        tq_set = set(q_tags)
        n_tq = len(tq_set)
        ato_pool = np.array(
            [len(tq_set & corpus_tagsets[int(j)]) / n_tq if n_tq else 0.0 for j in pool],
            dtype=np.float32,
        )
        final_pool = lam * s_pool + (1.0 - lam) * ato_pool
        final_order = np.argsort(-final_pool, kind="stable")

        final_rank_by_pool_pos = np.empty(eff_pool, dtype=np.int32)
        for f_rank, p_pos in enumerate(final_order, start=1):
            final_rank_by_pool_pos[int(p_pos)] = f_rank

        def build_item(pool_pos: int) -> dict:
            cat_idx = int(pool[pool_pos])
            book = corpus_records[cat_idx]
            cand_tags = corpus_tagsets[cat_idx]
            matched = sorted(tq_set & cand_tags)
            unmatched_q = sorted(tq_set - cand_tags)
            extra_cand = sorted(cand_tags - tq_set)
            r_sbert = int(pool_pos) + 1
            r_final = int(final_rank_by_pool_pos[pool_pos])
            s_val = float(s_pool[pool_pos])
            a_val = float(ato_pool[pool_pos])
            f_val = float(final_pool[pool_pos])
            return {
                "rank_final": r_final,
                "rank_sbert": r_sbert,
                "rank_delta": r_sbert - r_final,
                "catalog_idx": cat_idx,
                "book_id": book["id"],
                "title": book["title"],
                "description": book["description"],
                "n_ratings": int(book.get("n_ratings", 0)),
                "sbert_score": s_val,
                "ato_score": a_val,
                "final_score": f_val,
                "n_matched": len(matched),
                "n_extra": len(extra_cand),
                "n_query_tags": n_tq,
                "matched_tags": matched,
                "unmatched_query_tags": unmatched_q,
                "extra_candidate_tags": extra_cand,
                "candidate_tags": sorted(cand_tags),
            }

        items = [build_item(int(p)) for p in final_order[:eff_k]]
        top10_items = [build_item(int(p)) for p in final_order[: min(10, eff_pool)]]
        sbert_top5 = [build_item(p) for p in range(min(5, eff_pool))]

        risers = [it for it in items if it["rank_delta"] > 0]
        biggest_riser = max(risers, key=lambda it: (it["rank_delta"], it["final_score"])) if risers else None

        droppers = [it for it in sbert_top5 if it["rank_delta"] < 0]
        biggest_dropper = min(droppers, key=lambda it: (it["rank_delta"], -it["sbert_score"])) if droppers else None

        def find_ties(seq: list[dict]) -> list[tuple[dict, dict]]:
            pairs: list[tuple[dict, dict]] = []
            for i in range(len(seq)):
                for j in range(i + 1, len(seq)):
                    a, b = seq[i], seq[j]
                    if abs(a["ato_score"] - b["ato_score"]) < 1e-6 and abs(a["sbert_score"] - b["sbert_score"]) > 1e-4:
                        if a["sbert_score"] >= b["sbert_score"]:
                            pairs.append((a, b))
                        else:
                            pairs.append((b, a))
            return pairs

        tiebreakers = find_ties(items)
        if not tiebreakers:
            tiebreakers = find_ties(top10_items)

        pool_eval = [
            {
                "catalog_idx": int(pool[p]),
                "id": str(corpus_records[int(pool[p])]["id"]),
                "title": corpus_records[int(pool[p])]["title"],
                "sbert": float(s_pool[p]),
                "ato": float(ato_pool[p]),
                "tags": corpus_tagsets[int(pool[p])],
                "popular": bool(corpus_popular[int(pool[p])]),
            }
            for p in range(eff_pool)
        ]

        t_stage2_ms = (time.perf_counter() - t_st2_0) * 1000.0
        total_ms = t_stage1a_ms + t_stage1b_ms + t_stage2_ms

        single_idx = next(iter(excl)) if len(excl) == 1 and eval_kind == "catalog" else None
        return {
            "query": {
                "title": query_title,
                "description": query_desc,
                "book_id": query_id,
                "catalog_idx": single_idx,
                "catalog_idxs": sorted(excl) if eval_kind == "catalog" else [],
                "query_books": query_books or [],
                "tags": list(q_tags),
                "orig_tags": sorted(query_orig_tags) if query_orig_tags else [],
                "n_tags": n_tq,
                "tag_source": tag_source,
            },
            "config": {
                "mode": mode,
                "device": device,
                "lam": lam,
                "top_k": eff_k,
                "pool_size": eff_pool,
            },
            "timings_ms": {
                "stage1a_ms": round(t_stage1a_ms, 3),
                "stage1b_embed_ms": round(t_stage1b_embed_ms, 3),
                "stage1b_search_ms": round(t_stage1b_search_ms, 3),
                "stage1b_ms": round(t_stage1b_ms, 3),
                "stage2_ms": round(t_stage2_ms, 3),
                "total_ms": round(total_ms, 3),
            },
            "items": items,
            "sbert_top5": sbert_top5,
            "biggest_riser": biggest_riser,
            "biggest_dropper": biggest_dropper,
            "tiebreakers": tiebreakers,
            "eval_context": {
                "kind": eval_kind,
                "query_orig_tags": sorted(query_orig_tags) if query_orig_tags else [],
                "exclude_idxs": sorted(excl),
                "pool": pool_eval,
                "_q_vec": q_vec,
                "_t_stage1a_ms": t_stage1a_ms,
                "_t_stage1b_embed_ms": t_stage1b_embed_ms,
            },
        }

    def _score_and_format(
        self,
        *,
        query_title: str,
        query_desc: str,
        query_id: str | None,
        q_vec: np.ndarray,
        q_tags: list[str],
        tag_source: str,
        mode: str,
        device: str,
        lam: float,
        top_k: int,
        pool_size: int,
        exclude_idx: int | None = None,
        exclude_idxs: set[int] | None = None,
        t_stage1a_ms: float = 0.0,
        t_stage1b_embed_ms: float = 0.0,
        eval_kind: str = "freetext",
        query_orig_tags: set[str] | None = None,
        query_books: list[dict] | None = None,
    ) -> dict:
        excl = set(exclude_idxs) if exclude_idxs else set()
        if exclude_idx is not None:
            excl.add(exclude_idx)
        return self._rank_candidates(
            corpus_records=self.catalog,
            corpus_E=self.E,
            corpus_tagsets=self.tagsets,
            corpus_popular=self.popular_mask,
            query_title=query_title,
            query_desc=query_desc,
            query_id=query_id,
            q_vec=q_vec,
            q_tags=q_tags,
            tag_source=tag_source,
            mode=mode,
            device=device,
            lam=lam,
            top_k=top_k,
            pool_size=pool_size,
            exclude_idxs=excl,
            t_stage1a_ms=t_stage1a_ms,
            t_stage1b_embed_ms=t_stage1b_embed_ms,
            eval_kind=eval_kind,
            query_orig_tags=query_orig_tags,
            query_books=query_books,
        )

    def rescore_result(self, result: dict, lam: float, top_k: int) -> dict:
        """Re-rank an existing result for updated lambda/top_k without repeating neural inference."""
        ctx = result["eval_context"]
        q = result["query"]
        cfg = result["config"]
        q_vec = ctx["_q_vec"]
        if ctx["kind"] == "sample":
            sdata = self.load_sample_dataset()
            return self._rank_candidates(
                corpus_records=sdata["catalog"],
                corpus_E=sdata["E"],
                corpus_tagsets=sdata["tagsets"],
                corpus_popular=sdata["popular_mask"],
                query_title=q["title"],
                query_desc=q["description"],
                query_id=q["book_id"],
                q_vec=q_vec,
                q_tags=q["tags"],
                tag_source=q["tag_source"],
                mode=cfg["mode"],
                device=cfg["device"],
                lam=lam,
                top_k=top_k,
                pool_size=cfg["pool_size"],
                exclude_idxs=set(ctx["exclude_idxs"]),
                t_stage1a_ms=ctx["_t_stage1a_ms"],
                t_stage1b_embed_ms=ctx["_t_stage1b_embed_ms"],
                eval_kind="sample",
                query_orig_tags=set(ctx["query_orig_tags"]),
                query_books=q.get("query_books"),
            )
        return self._score_and_format(
            query_title=q["title"],
            query_desc=q["description"],
            query_id=q["book_id"],
            q_vec=q_vec,
            q_tags=q["tags"],
            tag_source=q["tag_source"],
            mode=cfg["mode"],
            device=cfg["device"],
            lam=lam,
            top_k=top_k,
            pool_size=cfg["pool_size"],
            exclude_idxs=set(ctx["exclude_idxs"]),
            t_stage1a_ms=ctx["_t_stage1a_ms"],
            t_stage1b_embed_ms=ctx["_t_stage1b_embed_ms"],
            eval_kind=ctx["kind"],
            query_orig_tags=set(ctx["query_orig_tags"]),
            query_books=q.get("query_books"),
        )

    def recommend_catalog(
        self,
        catalog_idx: int,
        lam: float = 0.5,
        top_k: int = 5,
        pool_size: int = 100,
        mode: str = "precomputed",
        device: str = "auto",
    ) -> dict:
        """Recommend books for a single book in the catalog."""
        return self.recommend_multi_catalog(
            [catalog_idx],
            lam=lam,
            top_k=top_k,
            pool_size=pool_size,
            mode=mode,
            device=device,
        )

    def recommend_multi_catalog(
        self,
        catalog_idxs: list[int],
        lam: float = 0.5,
        top_k: int = 5,
        pool_size: int = 100,
        mode: str = "precomputed",
        device: str = "auto",
    ) -> dict:
        """Recommend books from 1 or more selected catalog books (mean SBERT + union tropes)."""
        if not catalog_idxs:
            raise ValueError("Please select at least one book from the catalog.")
        if mode not in ("precomputed", "live"):
            raise ValueError(f"Unknown catalog mode: {mode!r}")

        uniq_idxs: list[int] = []
        for idx in catalog_idxs:
            if not (0 <= idx < len(self.catalog)):
                raise IndexError(f"catalog_idx {idx} out of range (0..{len(self.catalog) - 1})")
            if idx not in uniq_idxs:
                uniq_idxs.append(idx)

        selected_books = [self.catalog[i] for i in uniq_idxs]
        q_orig_tags: set[str] = set().union(*(self.tagsets[i] for i in uniq_idxs))

        if mode == "precomputed":
            t0 = time.perf_counter()
            merged_tags: list[str] = []
            seen_tags: set[str] = set()
            sources: set[str] = set()
            for i, b in zip(uniq_idxs, selected_books):
                if i in self.bart_query_tags:
                    tlist = self.bart_query_tags[i]
                    sources.add("Pre-computed BART Tag Cache")
                else:
                    tlist = b["tags"]
                    sources.add("Pre-computed Catalog Tag Lookup")
                for t in tlist:
                    if t not in seen_tags:
                        seen_tags.add(t)
                        merged_tags.append(t)
            t_stage1a_ms = (time.perf_counter() - t0) * 1000.0
            tag_source = (
                next(iter(sources))
                if len(sources) == 1
                else "Gabungan BART Cache & Catalog Lookup"
            )
            if len(uniq_idxs) > 1:
                tag_source = f"{tag_source} (Combined {len(uniq_idxs)} Books)"

            t1 = time.perf_counter()
            if len(uniq_idxs) == 1:
                q_vec = self.E[uniq_idxs[0]]
            else:
                mean_v = np.mean(self.E[uniq_idxs], axis=0)
                norm = float(np.linalg.norm(mean_v))
                q_vec = (mean_v / norm if norm > 0 else mean_v).astype(np.float32)
            t_stage1b_embed_ms = (time.perf_counter() - t1) * 1000.0
            used_dev = "lookup"
        else:
            used_dev = resolve_device(device)
            _sync_device(used_dev)
            t0 = time.perf_counter()
            merged_tags = []
            seen_tags = set()
            for b in selected_books:
                for t in self.extract_tropes_bart(b["description"], device=used_dev):
                    if t not in seen_tags:
                        seen_tags.add(t)
                        merged_tags.append(t)
            _sync_device(used_dev)
            t_stage1a_ms = (time.perf_counter() - t0) * 1000.0
            tag_source = f"Live BART Inference ({used_dev.upper()})"
            if len(uniq_idxs) > 1:
                tag_source = f"{tag_source} ({len(uniq_idxs)} Books)"

            _sync_device(used_dev)
            t1 = time.perf_counter()
            vecs = [self.encode_sbert(b["description"], device=used_dev) for b in selected_books]
            if len(vecs) == 1:
                q_vec = vecs[0]
            else:
                mean_v = np.mean(vecs, axis=0)
                norm = float(np.linalg.norm(mean_v))
                q_vec = (mean_v / norm if norm > 0 else mean_v).astype(np.float32)
            _sync_device(used_dev)
            t_stage1b_embed_ms = (time.perf_counter() - t1) * 1000.0

        query_books = [
            {
                "catalog_idx": i,
                "book_id": b["id"],
                "title": b["title"],
                "description": b["description"],
                "tags": list(self.bart_query_tags.get(i, b["tags"])),
            }
            for i, b in zip(uniq_idxs, selected_books)
        ]

        if len(uniq_idxs) == 1:
            q_title = selected_books[0]["title"]
            q_desc = selected_books[0]["description"]
            q_id = selected_books[0]["id"]
        else:
            q_title = " + ".join(b["title"] for b in selected_books)
            q_desc = "\n\n".join(f"[{b['title']}] {b['description']}" for b in selected_books)
            q_id = ", ".join(str(b["id"]) for b in selected_books)

        return self._score_and_format(
            query_title=q_title,
            query_desc=q_desc,
            query_id=q_id,
            q_vec=q_vec,
            q_tags=merged_tags,
            tag_source=tag_source,
            mode=mode,
            device=used_dev,
            lam=lam,
            top_k=top_k,
            pool_size=pool_size,
            exclude_idxs=set(uniq_idxs),
            t_stage1a_ms=t_stage1a_ms,
            t_stage1b_embed_ms=t_stage1b_embed_ms,
            eval_kind="catalog",
            query_orig_tags=q_orig_tags,
            query_books=query_books,
        )

    def recommend_text(
        self,
        synopsis: str,
        lam: float = 0.5,
        top_k: int = 5,
        pool_size: int = 100,
        mode: str = "modular_fast",
        device: str = "auto",
        use_cache: bool = True,
        query_title: str = "Free-Text Synopsis Query",
    ) -> dict:
        """Recommend books from an arbitrary free-text synopsis."""
        cleaned = tags_mod.clean_text(synopsis)
        if not cleaned:
            raise ValueError("Synopsis cannot be empty.")
        if mode not in ("modular_fast", "closed_vocab", "live", "bart_zeroshot"):
            raise ValueError(f"Unknown free-text mode: {mode!r}")

        cache_key = hashlib.sha256(cleaned.lower().encode("utf-8")).hexdigest()
        used_dev = resolve_device(device)

        if mode == "modular_fast":
            if use_cache and cache_key in self.freetext_cache:
                t0 = time.perf_counter()
                entry = self.freetext_cache[cache_key]
                q_tags = list(entry["tags"])
                t_stage1a_ms = (time.perf_counter() - t0) * 1000.0

                t1 = time.perf_counter()
                q_vec = np.asarray(entry["emb"], dtype=np.float32)
                t_stage1b_embed_ms = (time.perf_counter() - t1) * 1000.0
                tag_source = "Modular Query Cache Hit"
                used_dev = "cache"
            else:
                _sync_device(used_dev)
                t1 = time.perf_counter()
                q_vec = self.encode_sbert(cleaned, device=used_dev)
                _sync_device(used_dev)
                t_stage1b_embed_ms = (time.perf_counter() - t1) * 1000.0

                t0 = time.perf_counter()
                q_tags = self.extract_tropes_knn(q_vec)
                t_stage1a_ms = (time.perf_counter() - t0) * 1000.0
                tag_source = "Modular Fast (SBERT k-NN Trope Transfer)"

                if use_cache:
                    self.freetext_cache[cache_key] = {
                        "tags": q_tags,
                        "emb": [round(float(x), 6) for x in q_vec.tolist()],
                    }
                    self._save_freetext_cache()
        elif mode == "closed_vocab":
            _sync_device(used_dev)
            t1 = time.perf_counter()
            q_vec = self.encode_sbert(cleaned, device=used_dev, clean_fn=tags_mod.clean_synopsis)
            _sync_device(used_dev)
            t_stage1b_embed_ms = (time.perf_counter() - t1) * 1000.0

            _sync_device(used_dev)
            t0 = time.perf_counter()
            q_tags = self.extract_tropes_closed_vocab(cleaned, device=used_dev, q_vec=q_vec)
            _sync_device(used_dev)
            t_stage1a_ms = (time.perf_counter() - t0) * 1000.0
            tag_source = "Fast Closed-Vocab (Regex + SBERT Tag Match)"
        elif mode == "bart_zeroshot":
            _sync_device(used_dev)
            t0 = time.perf_counter()
            q_tags = self.extract_tropes_bart_zeroshot(cleaned, device=used_dev)
            _sync_device(used_dev)
            t_stage1a_ms = (time.perf_counter() - t0) * 1000.0
            tag_source = f"Live BART Zero-Shot ({used_dev.upper()})"

            _sync_device(used_dev)
            t1 = time.perf_counter()
            q_vec = self.encode_sbert(cleaned, device=used_dev)
            _sync_device(used_dev)
            t_stage1b_embed_ms = (time.perf_counter() - t1) * 1000.0
        else:
            _sync_device(used_dev)
            t0 = time.perf_counter()
            q_tags = self.extract_tropes_bart(cleaned, device=used_dev)
            _sync_device(used_dev)
            t_stage1a_ms = (time.perf_counter() - t0) * 1000.0
            tag_source = f"Live BART Inference ({used_dev.upper()})"

            _sync_device(used_dev)
            t1 = time.perf_counter()
            q_vec = self.encode_sbert(cleaned, device=used_dev)
            _sync_device(used_dev)
            t_stage1b_embed_ms = (time.perf_counter() - t1) * 1000.0

        return self._score_and_format(
            query_title=query_title,
            query_desc=cleaned,
            query_id=None,
            q_vec=q_vec,
            q_tags=q_tags,
            tag_source=tag_source,
            mode=mode,
            device=used_dev,
            lam=lam,
            top_k=top_k,
            pool_size=pool_size,
            exclude_idx=None,
            t_stage1a_ms=t_stage1a_ms,
            t_stage1b_embed_ms=t_stage1b_embed_ms,
            eval_kind="freetext",
        )

    def get_top_tropes(self, limit: int = 36) -> list[dict]:
        """Return the most frequent tropes in the catalog with document counts."""
        counts = self.M.sum(axis=0)
        pairs = sorted(
            ((self.vocab[i], int(counts[i])) for i in range(len(self.vocab))),
            key=lambda x: (-x[1], x[0]),
        )
        return [{"tag": tag, "count": cnt} for tag, cnt in pairs[:limit]]

    def recommend_tropes(
        self,
        tropes: list[str],
        lam: float = 0.5,
        top_k: int = 10,
        pool_size: int = 100,
    ) -> dict:
        """Recommend books from a user-selected list of tropes (Trope Blender)."""
        cleaned_req = [str(t).strip().lower() for t in (tropes or []) if str(t).strip()]
        valid_tags: list[str] = []
        seen: set[str] = set()
        for t in cleaned_req:
            if t in self.tag_to_ix and t not in seen:
                seen.add(t)
                valid_tags.append(t)
        if not valid_tags:
            raise ValueError("Pilih minimal satu trope yang valid dari daftar.")

        t0 = time.perf_counter()
        q_mask = np.zeros(len(self.vocab), dtype=np.float32)
        for t in valid_tags:
            q_mask[self.tag_to_ix[t]] = 1.0
        shared_counts = self.M @ q_mask
        t_stage1a_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        best_n = min(40, len(self.catalog))
        top_seed_idxs = np.argpartition(shared_counts, -best_n)[-best_n:]
        top_seed_idxs = [int(ix) for ix in top_seed_idxs if shared_counts[ix] > 0]
        if top_seed_idxs:
            weights = shared_counts[top_seed_idxs].astype(np.float32)[:, None]
            q_vec = (self.E[top_seed_idxs] * weights).sum(axis=0)
            norm = float(np.linalg.norm(q_vec))
            if norm > 1e-8:
                q_vec = (q_vec / norm).astype(np.float32)
            else:
                q_vec = self.encode_sbert(" ".join(valid_tags), device="cpu")
        else:
            q_vec = self.encode_sbert(" ".join(valid_tags), device="cpu")
        t_stage1b_embed_ms = (time.perf_counter() - t1) * 1000.0

        return self._score_and_format(
            query_title="Racik Trope: " + ", ".join(f"#{t}" for t in valid_tags[:4]),
            query_desc="Reader-selected trope combination query: " + ", ".join(valid_tags),
            query_id=None,
            q_vec=q_vec,
            q_tags=valid_tags,
            tag_source="Trope Blender (User-Selected Tags)",
            mode="trope_blender",
            device="precomputed",
            lam=lam,
            top_k=top_k,
            pool_size=pool_size,
            exclude_idx=None,
            t_stage1a_ms=t_stage1a_ms,
            t_stage1b_embed_ms=t_stage1b_embed_ms,
            eval_kind="freetext",
        )

    def recommend_sample(
        self,
        query_ids: list[str] | None = None,
        lam: float = 0.5,
        top_k: int = 3,
        mode: str = "precomputed",
        custom_synopsis: str | None = None,
        device: str = "auto",
    ) -> dict:
        """Recommend over the 5-book worked-example dataset (data/sample.json)."""
        used_dev = resolve_device(device)
        sdata = self.load_sample_dataset(device=used_dev)
        sample_cat = sdata["catalog"]
        sample_vocab = sdata["vocab"]

        if custom_synopsis is not None:
            cleaned = tags_mod.clean_text(custom_synopsis)
            if not cleaned:
                raise ValueError("Synopsis cannot be empty.")
            _sync_device(used_dev)
            t1 = time.perf_counter()
            q_vec = self.encode_sbert(cleaned, device=used_dev, clean_fn=tags_mod.clean_synopsis)
            _sync_device(used_dev)
            t_stage1b_embed_ms = (time.perf_counter() - t1) * 1000.0

            _sync_device(used_dev)
            t0 = time.perf_counter()
            if mode == "bart_zeroshot":
                q_tags = self.extract_tropes_bart_zeroshot(cleaned, vocab_list=sample_vocab, top_n=5, device=used_dev)
                tag_source = f"Live BART Zero-Shot ({used_dev.upper()})"
            else:
                q_tags = self.extract_tropes_closed_vocab(
                    cleaned, vocab_list=sample_vocab, top_n=5, device=used_dev, q_vec=q_vec
                )
                tag_source = "Fast Closed-Vocab (sample.json)"
            _sync_device(used_dev)
            t_stage1a_ms = (time.perf_counter() - t0) * 1000.0
            q_orig_tags = set(q_tags)
            q_title = "Free-Text Synopsis (5-Book Case Study)"
            q_desc = cleaned
            q_id = "Free-Text Input"
            query_books = []
        else:
            qids = [q for q in (query_ids or ["Q1"]) if q in sdata["queries"]]
            if not qids:
                raise ValueError("Please select at least one query book (Q1 or Q2).")

            if mode == "bart_zeroshot":
                _sync_device(used_dev)
                t0 = time.perf_counter()
                merged_tags: list[str] = []
                seen_t: set[str] = set()
                for qid in qids:
                    for t in self.extract_tropes_bart_zeroshot(
                        sdata["queries"][qid]["description"],
                        vocab_list=sample_vocab,
                        top_n=5,
                        device=used_dev,
                    ):
                        if t not in seen_t:
                            seen_t.add(t)
                            merged_tags.append(t)
                _sync_device(used_dev)
                t_stage1a_ms = (time.perf_counter() - t0) * 1000.0
                tag_source = f"Live BART Zero-Shot ({used_dev.upper()})"
            else:
                t0 = time.perf_counter()
                merged_tags = []
                seen_t = set()
                for qid in qids:
                    for t in sdata["queries"][qid]["t_q"]:
                        if t not in seen_t:
                            seen_t.add(t)
                            merged_tags.append(t)
                t_stage1a_ms = (time.perf_counter() - t0) * 1000.0
                tag_source = "Pre-computed t_q (sample.json)"

            t1 = time.perf_counter()
            vecs = [sdata["queries"][qid]["vec"] for qid in qids]
            if len(vecs) == 1:
                q_vec = vecs[0]
            else:
                mean_v = np.mean(vecs, axis=0)
                norm = float(np.linalg.norm(mean_v))
                q_vec = (mean_v / norm if norm > 0 else mean_v).astype(np.float32)
            t_stage1b_embed_ms = (time.perf_counter() - t1) * 1000.0

            q_tags = merged_tags
            q_orig_tags = set().union(*(set(sdata["queries"][qid]["orig_tags"]) for qid in qids))
            q_title = " + ".join(f"Query {qid}" for qid in qids)
            q_desc = "\n\n".join(f"[{qid}] {sdata['queries'][qid]['description']}" for qid in qids)
            q_id = "+".join(qids)
            query_books = [
                {
                    "book_id": qid,
                    "title": f"Query Book {qid}",
                    "description": sdata["queries"][qid]["description"],
                    "tags": list(sdata["queries"][qid]["t_q"]),
                }
                for qid in qids
            ]

        return self._rank_candidates(
            corpus_records=sample_cat,
            corpus_E=sdata["E"],
            corpus_tagsets=sdata["tagsets"],
            corpus_popular=sdata["popular_mask"],
            query_title=q_title,
            query_desc=q_desc,
            query_id=q_id,
            q_vec=q_vec,
            q_tags=q_tags,
            tag_source=tag_source,
            mode=mode,
            device=used_dev if mode == "bart_zeroshot" else "lookup",
            lam=lam,
            top_k=min(top_k, len(sample_cat)),
            pool_size=len(sample_cat),
            exclude_idxs=set(),
            t_stage1a_ms=t_stage1a_ms,
            t_stage1b_embed_ms=t_stage1b_embed_ms,
            eval_kind="sample",
            query_orig_tags=q_orig_tags,
            query_books=query_books,
        )

    def compute_query_eval(self, result: dict, min_shared: int = 5) -> dict:
        """Evaluate SBERT-Only, Trope-Only, and BookForYou on the active query."""
        ctx = result["eval_context"]
        pool = ctx["pool"]
        lam = float(result["config"]["lam"])
        k = min(int(result["config"]["top_k"]), len(pool))
        tq = set(result["query"]["tags"])
        kind = ctx["kind"]

        order_sbert = list(pool)
        order_ato = sorted(pool, key=lambda c: -c["ato"])
        order_hybrid = sorted(pool, key=lambda c: -(lam * c["sbert"] + (1.0 - lam) * c["ato"]))
        systems = [
            ("SBERT-Only (λ=1.0)", order_sbert),
            ("Trope-Only (λ=0.0)", order_ato),
            (f"BookForYou (λ={lam:.2f})", order_hybrid),
        ]

        if kind in ("catalog", "sample"):
            q_orig = set(ctx["query_orig_tags"])
            if kind == "catalog":
                q_mask = np.zeros(len(self.vocab), dtype=np.float32)
                for t in q_orig:
                    ix = self.tag_to_ix.get(t)
                    if ix is not None:
                        q_mask[ix] = 1.0
                shared_counts = (self.M @ q_mask).astype(np.int16)
                for ix in ctx["exclude_idxs"]:
                    shared_counts[int(ix)] = -1
                total_rel = int((shared_counts >= min_shared).sum())
            else:
                total_rel = sum(1 for c in pool if len(q_orig & c["tags"]) >= min_shared)

            idcg = _dcg([1] * min(total_rel, k))
            rows = []
            for sys_name, order in systems:
                top_c = order[:k]
                rels = [1 if len(q_orig & c["tags"]) >= min_shared else 0 for c in top_c]
                seen_tags = set().union(*(c["tags"] for c in top_c)) if top_c else set()
                preview = " -> ".join(c["id"] if kind == "sample" else c["title"][:22] for c in top_c[:3])
                if len(top_c) > 3:
                    preview += " ..."
                rows.append(
                    {
                        "Sistem": sys_name,
                        "Urutan": preview,
                        "Precision@K": round(sum(rels) / k, 4) if k else 0.0,
                        "MRR": round(next((1.0 / i for i, x in enumerate(rels, 1) if x), 0.0), 4),
                        "NDCG@K": round(_dcg(rels) / idcg, 4) if idcg else 0.0,
                        "Serendipity@K": round(
                            sum(1 for c, x in zip(top_c, rels) if x and not c["popular"]) / k, 4
                        )
                        if k
                        else 0.0,
                        "Trope Match": round(len(tq & seen_tags) / len(tq), 4) if tq else 0.0,
                    }
                )
            return {
                "ground_truth_available": True,
                "kind": kind,
                "min_shared": min_shared,
                "k": k,
                "total_relevant_in_corpus": total_rel,
                "n_query_orig_tags": len(q_orig),
                "rows": rows,
            }

        rows = []
        for sys_name, order in systems:
            top_c = order[:k]
            seen_tags = set().union(*(c["tags"] for c in top_c)) if top_c else set()
            preview = " -> ".join(c["title"][:22] for c in top_c[:3])
            if len(top_c) > 3:
                preview += " ..."
            rows.append(
                {
                    "Sistem": sys_name,
                    "Urutan": preview,
                    "Precision@K": None,
                    "MRR": None,
                    "NDCG@K": None,
                    "Serendipity@K": None,
                    "Trope Match": round(len(tq & seen_tags) / len(tq), 4) if tq else 0.0,
                }
            )
        return {
            "ground_truth_available": False,
            "kind": kind,
            "min_shared": min_shared,
            "k": k,
            "total_relevant_in_corpus": None,
            "n_query_orig_tags": 0,
            "rows": rows,
        }

    def search_catalog(self, query: str, limit: int = 30) -> list[dict]:
        """Search catalog by title or trope substring, sorted by Goodreads ratings descending."""
        q = (query or "").strip().lower()
        matches: list[tuple[int, int]] = []
        for idx, b in enumerate(self.catalog):
            if not q:
                matches.append((int(b.get("n_ratings", 0)), idx))
                continue
            if q in b["title"].lower() or any(q in t for t in b["tags"]):
                matches.append((int(b.get("n_ratings", 0)), idx))
        matches.sort(key=lambda pair: (-pair[0], pair[1]))
        results: list[dict] = []
        for _, idx in matches[:limit]:
            b = self.catalog[idx]
            results.append(
                {
                    "catalog_idx": idx,
                    "book_id": b["id"],
                    "title": b["title"],
                    "n_ratings": int(b.get("n_ratings", 0)),
                    "tags": b["tags"],
                }
            )
        return results
