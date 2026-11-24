"""Similar-failure search over past job failure logs.

Pipeline
--------
1. Noise removal. A log line is reduced to a template (digits -> #). Templates
   that appear in many different logs ("INFO scheduler: job # placed on node
   n-#", "WARN slow dataloader", "DEBUG heartbeat ok") carry no signal and are
   dropped. The threshold is learned from the corpus, not hard-coded per line.
2. Tokens: CamelCase is split but the joined form is kept too (OutOfMemoryError
   -> out, of, memory, error, outofmemoryerror). Lowercased, Porter-stemmed,
   stopwords and long numbers dropped. Short numbers are kept: 137, 401, 403
   carry meaning.
3. Concepts: glossary.py maps technical and everyday wording to failure
   concepts. Both logs and queries get concept tokens, which bridges "GPU memory
   exhausted" to "CUDA error: out of memory".
4. BM25 over log tokens, the recorded resolution, and concept tokens.
5. Cause propagation: logs that share a recorded resolution share a cause.
   Each log's score is raised toward the best score in its cause group, so one
   strong hit brings its siblings up. The labels define relevance as "shares
   the cause", so this matches the task. Logs with no recorded resolution join
   the group of their nearest neighbour, and are shown as "no fix recorded",
   with the neighbour's fix offered as a clearly labelled suggestion.
6. Abstention: if the query has no failure concept and no strong lexical
   match, return nothing rather than the least-bad guess.

Data quality, handled explicitly:
* F900 and F901 have identical logs but different resolutions. Both are
  returned, flagged "conflicting", so a human sees the disagreement instead of
  one arbitrary answer.
* F910 to F912 have an empty resolution ("no fix recorded").
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from nltk.stem.porter import PorterStemmer

from .glossary import CONCEPTS

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "data" / "01b_failure_logs.jsonl"

_stemmer = PorterStemmer()
_STOP = set("""a an the and or of to in on at for from by with is are was were be been it its this that
these those i my me we our you your he she they them do does did can could should would will how what
where when why which who whom please help hi get got has have had not no but if then so as into after
before while just only also very some any all one two three again keeps keep says said""".split())
# Words that describe every job here, so they cannot tell failures apart.
_DOMAIN_STOP = set("job jobs run runs running ran gpu gpus train training model team teams error".split())
_NOISE_DOC_FRACTION = 0.15
CONCEPT_WEIGHT = 3
RESOLUTION_WEIGHT = 1
LOG_WEIGHT = 2
GROUP_PULL = 0.9  # a sibling's score is lifted to at least 90% of its cause group's best
ABSTAIN_MIN_SCORE = 6.0  # used only when the query hits no concept


def _stem(w: str) -> str:
    return _stemmer.stem(w)


def tokenize(text: str) -> list[str]:
    out: list[str] = []
    for raw in re.findall(r"[A-Za-z][A-Za-z0-9]*|\d+", text):
        parts = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", raw)).split()
        words = [raw.lower()] + ([p.lower() for p in parts] if len(parts) > 1 else [])
        for w in words:
            if w.isdigit() and len(w) > 3:
                continue  # step counts, shard numbers, ids
            if w in _STOP:
                continue
            out.append(_stem(w))
    return out


_STEMMED_CONCEPTS = {c: [tuple(_stem(w.lower()) for w in trig) for trig in trigs]
                     for c, trigs in CONCEPTS.items()}


def concepts_of(text: str) -> set[str]:
    toks = set(tokenize(text)) | {_stem(w) for w in re.findall(r"[a-z]+", text.lower())}
    return {c for c, trigs in _STEMMED_CONCEPTS.items() if any(all(t in toks for t in trig) for trig in trigs)}


# Credentials that leak into logs (debug header dumps, env dumps). Values are masked
# before anything is indexed or returned, and such lines are never used for matching.
_SECRET_PATTERNS = [
    re.compile(r"(?i)(authorization\s*:\s*(?:bearer|basic|token)?\s*)[A-Za-z0-9\-._~+/=]{6,}"),
    re.compile(r"(?i)\b(bearer\s+)(?!token\b)[A-Za-z0-9\-._~+/]{12,}=*"),
    re.compile(r"(?i)\b([A-Z0-9_]*(?:password|passwd|secret|api_?key|access_?key)[A-Z0-9_]*\s*[=:]\s*)\S+"),
]
REDACTED = "[REDACTED]"


def redact(text: str) -> tuple[str, bool]:
    hit = False
    for pat in _SECRET_PATTERNS:
        text, n = pat.subn(lambda m: m.group(1) + REDACTED, text)
        hit |= n > 0
    return text, hit


def _template(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip().lower())


@dataclass
class Doc:
    id: str
    team: str
    log: str
    resolution: str
    signal_lines: list[str]
    concepts: set[str]
    bag: Counter = field(default_factory=Counter)
    group: str = ""
    resolution_status: str = "recorded"  # recorded | missing | conflicting
    suggested_from: Optional[str] = None


class FailureIndex:
    def __init__(self, records: list[dict]) -> None:
        self.issues: list[str] = []
        records = self._dedupe_ids(records)
        df = Counter()
        for r in records:
            df.update({_template(l) for l in r.get("log", "").splitlines() if l.strip()})
        cutoff = max(3, _NOISE_DOC_FRACTION * len(records))
        self.noise = {t for t, n in df.items() if n >= cutoff}

        self.docs: list[Doc] = []
        redacted = 0
        for r in records:
            sig = self.signal_lines(r.get("log", ""))
            res = (r.get("resolution") or "").strip()
            log, had_secret = redact(r.get("log", ""))
            redacted += had_secret
            d = Doc(r["id"], r.get("team", ""), log, res, sig, concepts_of("\n".join(sig)))
            d.bag = self._bag("\n".join(sig), res, d.concepts)
            self.docs.append(d)
        if redacted:
            self.issues.append(f"credentials found and redacted in {redacted} logs")
        self._build_bm25()
        self._assign_groups()

    @classmethod
    def from_jsonl(cls, path: Path = LOGS) -> "FailureIndex":
        records, bad = [], 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    bad += 1
        idx = cls(records)
        if bad:
            idx.issues.append(f"{bad} unparseable lines skipped")
        return idx

    # ------------------------------------------------------------------ building
    def _dedupe_ids(self, records: list[dict]) -> list[dict]:
        seen, out = set(), []
        for r in records:
            if not r.get("id") or r["id"] in seen:
                self.issues.append(f"skipped record with missing or duplicate id: {r.get('id')!r}")
                continue
            seen.add(r["id"])
            out.append(r)
        return out

    def signal_lines(self, log: str) -> list[str]:
        lines = []
        for line in log.splitlines():
            line, had_secret = redact(line.strip())
            if line and not had_secret:  # a credential dump is never the cause of a failure
                lines.append(line)
        sig = [l for l in lines if _template(l) not in self.noise]
        return sig or lines  # never throw away everything

    @staticmethod
    def _bag(log_text: str, resolution: str, concepts: set[str]) -> Counter:
        bag = Counter()
        for t in tokenize(log_text):
            if t not in _DOMAIN_STOP:
                bag[t] += LOG_WEIGHT
        for t in tokenize(resolution):
            if t not in _DOMAIN_STOP:
                bag[t] += RESOLUTION_WEIGHT
        for c in concepts:
            bag[f"__{c}"] += CONCEPT_WEIGHT
        return bag

    def _build_bm25(self, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        n = len(self.docs)
        df = Counter()
        for d in self.docs:
            df.update(d.bag.keys())
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.avgdl = sum(sum(d.bag.values()) for d in self.docs) / max(1, n)

    def _bm25(self, q: Counter, d: Doc) -> float:
        dl = sum(d.bag.values())
        s = 0.0
        for t, qtf in q.items():
            tf = d.bag.get(t, 0)
            if tf:
                s += qtf * self.idf[t] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return s

    def _assign_groups(self) -> None:
        # Identical evidence with different fixes = conflicting records.
        by_evidence = defaultdict(list)
        for d in self.docs:
            by_evidence[_template("\n".join(d.signal_lines))].append(d)
        for ds in by_evidence.values():
            if len({d.resolution for d in ds if d.resolution}) > 1:
                for d in ds:
                    d.resolution_status = "conflicting"
                self.issues.append("conflicting resolutions for identical logs: " + ", ".join(d.id for d in ds))
        for d in self.docs:
            if d.resolution_status == "conflicting":
                d.group = "conflict:" + _template("\n".join(d.signal_lines))
            elif d.resolution:
                d.group = d.resolution.lower()
        # No fix recorded: join the cause of the nearest neighbour that has one.
        for d in self.docs:
            if d.resolution:
                continue
            d.resolution_status = "missing"
            q = Counter({t: 1 for t in d.bag})
            best = max((o for o in self.docs if o.resolution and o.resolution_status == "recorded"),
                       key=lambda o: self._bm25(q, o), default=None)
            if best is not None and d.concepts & best.concepts:
                d.group, d.suggested_from = best.group, best.id
            else:
                d.group = f"unresolved:{d.id}"
        self.groups = defaultdict(list)
        for d in self.docs:
            self.groups[d.group].append(d)

    # -------------------------------------------------------------------- search
    def query_bag(self, text: str) -> tuple[Counter, set[str]]:
        # A pasted log gets the same noise removal as the corpus; a question passes through.
        text = "\n".join(self.signal_lines(text)) if "\n" in text else text
        cons = concepts_of(text)
        q = Counter(t for t in tokenize(text) if t not in _DOMAIN_STOP)
        for c in cons:
            q[f"__{c}"] += CONCEPT_WEIGHT
        return q, cons

    def search(self, text: str, k: int = 5, exclude: Optional[set[str]] = None) -> dict:
        q, cons = self.query_bag(text)
        docs = [d for d in self.docs if not exclude or d.id not in exclude]
        raw = {d.id: self._bm25(q, d) for d in docs}
        top_raw = max(raw.values(), default=0.0)
        if not q or (not cons and top_raw < ABSTAIN_MIN_SCORE):
            return {"query": text, "concepts": sorted(cons), "abstained": True,
                    "reason": "no failure-related signal in the query; nothing in the history is similar enough",
                    "results": []}
        group_best: dict[str, float] = defaultdict(float)
        for d in docs:
            group_best[d.group] = max(group_best[d.group], raw[d.id])
        final = {d.id: max(raw[d.id], GROUP_PULL * group_best[d.group]) for d in docs}
        ranked = sorted(docs, key=lambda d: (-final[d.id], -raw[d.id], d.id))
        ranked = [d for d in ranked if final[d.id] > 0][:k]
        return {"query": text, "concepts": sorted(cons), "abstained": False,
                "results": [self._result(d, final[d.id], raw[d.id]) for d in ranked]}

    def _result(self, d: Doc, score: float, own: float) -> dict:
        out = {"id": d.id, "team": d.team, "score": round(score, 3), "direct_match_score": round(own, 3),
               "evidence": d.signal_lines[:3], "resolution": d.resolution or None,
               "resolution_status": d.resolution_status}
        if d.resolution_status == "missing":
            out["note"] = "no fix was recorded for this failure"
            if d.suggested_from:
                sib = next(o for o in self.docs if o.id == d.suggested_from)
                out["suggested_resolution"] = sib.resolution
                out["suggested_from"] = sib.id
        elif d.resolution_status == "conflicting":
            alts = [o for o in self.groups[d.group] if o.id != d.id]
            out["note"] = "identical failures were resolved differently; verify before acting"
            out["conflicting_with"] = [{"id": o.id, "resolution": o.resolution} for o in alts]
        return out
