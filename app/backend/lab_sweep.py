"""Lab only: score ranking variants on the dev split. Run after an ingest."""
import json, os, re, sys
os.environ["QUERY_EXPANSION_ENABLED"] = "false"; os.environ["LOG_TO_STDOUT"] = "0"
import numpy as np
from src.eval.metrics import evidence_coverage, full_coverage, reciprocal_rank, noise_share
from src.eval.visitor_set import load_set, load_chunks, chunk_label, SET_PATH
from src.rag.embedder import get_embedder
from src.rag.rerank import _get_colbert, _maxsim
from src.rag.retrieve_custom import _get_store
S = _get_store(); N = len(S.chunks); emb = get_embedder(); col = _get_colbert(); chunks = load_chunks()
V = np.array(S.vectors, dtype="float32"); V /= np.linalg.norm(V, axis=1, keepdims=True)
memo = {}
def comp(q):
    if q not in memo:
        d = np.array(emb.embed_query(q), dtype="float32"); d /= np.linalg.norm(d)
        b = np.zeros(N)
        for i, s in S.search_bm25(q, top_k=N): b[int(i)] = s
        qv = np.array(next(iter(col.query_embed([q]))), dtype="float32")
        c = np.array([_maxsim(qv, S.colbert_vectors[i]) for i in range(N)])
        cn = np.array([_maxsim(qv, S.colbert_vectors[i]) / (len(S.colbert_vectors[i]) ** 0.05) for i in range(N)])
        memo[q] = dict(d=V @ d, b=b, c=c, cn=cn)
    return memo[q]
def z(x): return (x - x.mean()) / (x.std() + 1e-9)
def rrf(*xs, k=20):
    s = np.zeros(N)
    for x in xs:
        r = np.empty(N); r[np.argsort(-x, kind="stable")] = np.arange(N); s += 1 / (k + r + 1)
    return s
NAME = re.compile(r"\brud\w{0,2}ra\w?(?:['’]?s)?\b|\bjoshi(?:['’]?s)?\b", re.I)
def strip(q):
    s = re.sub(r"\s+", " ", NAME.sub(" ", q)).strip(" ?.,!")
    return s if re.search(r"\w{2,}", s) else q
STOP = set("a an the who whos what whats is s are was be been am do does did done he hes his him himself she they them their this that these it so me my i you your u we us of for to in on at with from by and or as if can could would should shall will may tell say about give please pls hi hello hey know more some any all bit little just really actually exactly kind sort like how why when there here have has had got get let anything everything something someone".split())
BROAD = set("profile background summary summarise summarize summarised sum up introduce introduction intro bio biography story overview describe short version quick brief living guy person man candidate dude bloke one paragraph sentence words nutshell hire hiring good special professional career himself yourself".split())
def broad(q):
    w = re.findall(r"[a-z]+", strip(q).lower()) if NAME.sub("", q).strip(" ?.,!'s") else []
    return all(t in STOP or t in BROAD for t in w)
FACETS = {
 "A": ["professional summary, role sought and work rights", "about him in his own words", "master's degree at university", "work experience and internships", "main projects he has built", "best paper award and patent"],
 "B": ["summary: degree, work rights and the role he is seeking", "Master of Computer Science degree, university", "work experience: developer and intern jobs", "overview of his main projects", "awards and publications: best paper", "about him: AI engineer building LLM systems", "current work as an independent AI engineer"],
}
def order(s): return [int(i) for i in np.argsort(-s, kind="stable")]
def interleave(lists, k):
    out = []
    for depth in range(N):
        for l in lists:
            if len(out) >= k: return out
            for i in l[depth:depth + 1]:
                if i not in out: out.append(i)
    return out
def split(q):
    p = [x.strip(" ?.,") for x in re.split(r"\?|;|,?\s+and\s+(?=(?:what|is|does|did|has|how|where|which|who|whats)\b)|,\s*(?=(?:what|how|where)\b)", q)]
    return [x for x in p if len(x.split()) >= 2] or [q]
RANK = {
 "colbert": lambda q: comp(q)["c"], "colbert_strip": lambda q: comp(strip(q))["c"],
 "dense_strip": lambda q: comp(strip(q))["d"],
 "z_cd_strip": lambda q: z(comp(strip(q))["c"]) + z(comp(strip(q))["d"]),
 "z_c.5d_strip": lambda q: z(comp(strip(q))["c"]) + .5 * z(comp(strip(q))["d"]),
 "z_cdb_strip": lambda q: z(comp(strip(q))["c"]) + z(comp(strip(q))["d"]) + .5 * z(comp(strip(q))["b"]),
 "rrf_cdb_strip": lambda q: rrf(comp(strip(q))["c"], comp(strip(q))["d"], comp(strip(q))["b"]),
 "rrf_cd_strip": lambda q: rrf(comp(strip(q))["c"], comp(strip(q))["d"]),
}
def run(q, k, rk, facet=None, multi=False, cut=0.0):
    f = RANK[rk]
    if facet and broad(q): return interleave([order(f(x)) for x in FACETS[facet]], k)
    parts = split(q) if multi else [q]
    if len(parts) > 1: return interleave([order(f(q))] + [order(f(p)) for p in parts], k)
    s = f(q); o = order(s)
    if cut:
        c = comp(strip(q))["c"]; top = max(c[o[0]], c.max()); lo = np.median(c)
        o = [i for j, i in enumerate(o) if j < 3 or c[i] >= lo + cut * (top - lo)]
    return o[:k]
rows = [r for r in load_set(SET_PATH, "dev")]
ans = [r for r in rows if r["evidence"]]
def hit(i): return {"text": S.chunks[i].text, "metadata": S.chunks[i].metadata}
def score(name, sel=None, **kw):
    R = [(r, [hit(i) for i in run(r["question"], **kw)]) for r in ans if sel is None or r["category"] in sel]
    k = kw["k"]; m = lambda xs: float(np.mean(xs))
    ident = [evidence_coverage(r["evidence"], h, k) for r, h in R if r["category"] == "identity_overview"]
    print(f"{name:46} cov {m([evidence_coverage(r['evidence'],h,k) for r,h in R])*100:5.1f} full {m([full_coverage(r['evidence'],h,k) for r,h in R])*100:5.1f} mrr {m([reciprocal_rank(r['evidence'],h,k) for r,h in R]):.3f} noise {m([noise_share(r['evidence'],h,k) for r,h in R])*100:5.1f} n {m([len(h) for _,h in R]):.1f} | ident {m(ident)*100 if ident else 0:5.1f}")
    return R
print("N chunks", N, "dev answerable", len(ans))
print("BROAD dev:", [r["question"] for r in rows if broad(r["question"])])
print("NOT broad but identity:", [r["question"] for r in rows if r["category"] == "identity_overview" and not broad(r["question"])])
print("SPLIT dev:", [(r["question"], split(r["question"])) for r in rows if len(split(r["question"])) > 1])
RANK["z_c.5d"] = lambda q: z(comp(q)["c"]) + .5 * z(comp(q)["d"])
RANK["z_c.3d_strip"] = lambda q: z(comp(strip(q))["c"]) + .3 * z(comp(strip(q))["d"])
FACETS["C"] = ["summary: degree, work rights and the role he is seeking", "Master of Computer Science degree, university", "work experience at a glance: jobs and internships", "overview of his main projects", "awards and publications: best paper", "about him: AI engineer building LLM systems"]
for rk in ("colbert", "colbert_strip", "z_c.5d", "z_c.5d_strip", "z_c.3d_strip"):
    score(rk, k=8, rk=rk)
    for fc in ("B", "C"):
        for c in (0, .4): score(f"{rk} facet{fc} cut{c}", k=8, rk=rk, facet=fc, cut=c)
best = sys.argv[1] if len(sys.argv) > 1 else "colbert_strip"
print("\nDETAIL", best, "facetB multi k8")
for r in ans:
    h = [hit(i) for i in run(r["question"], 8, best, "C", False, .4)]
    c = evidence_coverage(r["evidence"], h, 8); rr = reciprocal_rank(r["evidence"], h, 8)
    if c < 1 or rr < .5 or r["category"] == "identity_overview": print(f"{r['id']} cov {c:.2f} rr {rr:.2f} {r['question']}\n     {[chunk_label(x) for x in h]}")
