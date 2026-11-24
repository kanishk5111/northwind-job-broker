"""Domain glossary: maps technical and everyday wording to failure concepts.

The logs say "CUDA error: out of memory"; a user says "GPU memory exhausted" or
"container killed with exit code 137". Pure lexical search misses that, so both
documents and queries are tagged with concept tokens before BM25.

Each concept is a list of triggers. A trigger is a tuple of stemmed tokens that
must ALL appear in the text, in any order. A single-token tuple is a keyword.

How it was built, and the overfitting risk
------------------------------------------
I wrote the concepts from the failure categories visible in the logs. For each
one I listed the technical terms in the logs and the everyday phrasings an
engineer would plausibly use, including many that are NOT in the 24 labelled
questions (e.g. "preempted", "evicted", "quota", "sigkill", "exploding"). I did
read the labelled questions, so some triggers inevitably mirror them. That is
why evaluate.py also reports (a) leave-one-out retrieval using each log as the
query, which does not depend on the question wording, and (b) a separate probe
set of paraphrases I wrote after freezing the glossary.

"Timed out" is deliberately not a concept. It is a symptom of several causes
(NCCL collectives, slow provider APIs), and tagging it made an unrelated
timeout outrank the real cause in leave-one-out evaluation.

Ambiguous words are left out on purpose: "killed" (OOM vs reclaim), "access
denied" (registry vs token), "cuda" (OOM logs say "CUDA error"), "missing"
(dataset vs library), "checkpoint" (disk-full vs resolution advice). BM25 on the
surrounding words decides those.
"""

# Triggers are written in plain words; index.py stems them with the same stemmer
# it applies to text, so "diverged", "divergence" and "diverge" all match.
CONCEPTS: dict[str, list[tuple[str, ...]]] = {
    "oom": [
        ("oom",), ("oomkilled",), ("outofmemoryerror",), ("out", "memory"), ("memory",),
        ("137",), ("sigkill",), ("ram",), ("vram",), ("allocate", "tensor"), ("tried", "allocate"),
    ],
    "registry_auth": [
        ("image", "pull"), ("pull", "access"), ("pull", "secret"), ("registry",), ("docker",),
        ("imagepullbackoff",), ("container", "image"), ("download", "image"), ("fetch", "image"),
        ("repository", "exist"),
    ],
    "data_access": [
        ("permissionerror",), ("filenotfounderror",), ("permission",), ("no", "such", "file"),
        ("dataset",), ("training", "data"), ("mount",), ("parquet",), ("shard", "missing"),
        ("file", "missing"), ("data", "missing"), ("cannot", "read"), ("errno", "13"),
        ("errno", "2"), ("labels", "csv"),
    ],
    "divergence": [
        ("nan",), ("inf",), ("infinite",), ("diverged",), ("blew", "up"), ("blow", "up"),
        ("exploding",), ("loss", "increased"), ("loss", "spike"), ("gradient", "norm"),
        ("unstable",), ("value", "too", "large"),
    ],
    "multi_gpu_comm": [
        ("nccl",), ("allreduce",), ("all", "reduce"), ("collective",), ("communicator",),
        ("rank",), ("multi", "gpu"), ("interconnect",), ("distributed",), ("watchdog",),
        ("hangs",), ("hung",), ("stuck",),
    ],
    "disk_full": [
        ("no", "space"), ("space", "left"), ("disk",), ("enospc",), ("quota",),
        ("storage", "full"), ("scratch",), ("volume", "full"), ("out", "space"),
        ("error", "writing"),
    ],
    "node_reclaimed": [
        ("interruption",), ("interruptible",), ("termination", "notice"), ("reclaim",),
        ("preempted",), ("spot",), ("evicted",), ("taken", "back"), ("node", "lost"),
        ("node", "vanished"), ("node", "disappeared"), ("heartbeat", "missed"),
        ("node", "terminated"),
    ],
    "token_auth": [
        ("token",), ("jwt",), ("bearer",), ("autherror",), ("api", "scope"), ("403",),
        ("forbidden",), ("expired",), ("auth", "service"),
    ],
    "cuda_mismatch": [
        ("libcudnn",), ("cudnn",), ("cublas",), ("cublaslt",), ("undefined", "symbol"),
        ("shared", "object"), ("driver",), ("too", "old"), ("cuda", "version"),
        ("cuda", "mismatch"), ("requires", "cuda"), ("torch", "build"), ("incompatible",),
        ("library", "missing"), ("importerror",),
    ],
}
