#!/usr/bin/env python3
"""
Direction D: Peer-Matched 3-Family Powerhouse on Unsaturated Frontier Benchmarks + AIME Intervention
  - Models (Kevin's exact 3-family powerhouse from Artificial Analysis):
      * Meta Muse Glimmer 1.5 30B (node-1:18101, 8 slots)
      * Alibaba Qwen4 35B A3B     (node-3:18102, 8 slots)
      * Thinking Machines Inkling 2 Mini (node-4:18106, 8 slots)  <-- REPLACES weak Gemma 4!
  - Benchmarks:
      1. AIME 2025 Intervention (30/30): Adds Inkling 2 Mini to our already-scored Muse (26/30) & Qwen4 (19/30),
         testing whether replacing weak Gemma 4 (23.3%) with peer-strength Inkling 2 Mini unlocks orthogonal solves!
      2. HMMT Feb 2025 (30/30): Brand-new, brutal unsaturated Harvard-MIT Olympiad math!
      3. Omni-MATH Hard >= 7.0 (50/50, avg diff 7.82/10): Unsaturated Olympiad-level math!
  - Full Blinded 3-Family Evaluation (stripped model names, SHA-256 shuffled derivations, Muse + Qwen4 + Inkling judges,
    exact Wilson 95% CIs, exact two-sided McNemar p-values, and emergent solves!).
"""
import concurrent.futures, hashlib, json, math, os, re, sys, threading, time
from collections import Counter
sys.path.insert(0, "./work")
import spark_full_eval as ev

URLS = {
    "muse":    os.environ.get("MUSE_URL", "http://127.0.0.1:18101/v1/chat/completions"),
    "qwen4":   os.environ.get("QWEN4_URL", "http://127.0.0.1:18102/v1/chat/completions"),
    "inkling": os.environ.get("INKLING_URL", "http://127.0.0.1:18106/v1/chat/completions"),
}

OUT_JSON = "./work/dir_d_peer_swarm_results.json"

SYS_MATH = (
    "You are an International Mathematical Olympiad gold medalist. Solve the problem rigorously and concisely. "
    "At the very end, put your final simplified answer on its own line in the exact format:\n"
    "FINAL_ANSWER: <answer>\n"
    "For integers give just the integer (e.g. FINAL_ANSWER: 103). For fractions give a simplified fraction like \\frac{1}{576} or 1/576."
)

def norm_math(s):
    if s is None: return None
    s = str(s).strip()
    s = s.replace("$", "").replace("\\left", "").replace("\\right", "").replace(" ", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    # Convert \frac{a}{b} -> a/b
    m = re.match(r"^\\frac\{(-?\d+)\}\{(-?\d+)\}$", s)
    if m:
        num, den = int(m.group(1)), int(m.group(2))
        g = math.gcd(abs(num), abs(den)) or 1
        num //= g; den //= g
        if den < 0: num, den = -num, -den
        return str(num) if den == 1 else f"{num}/{den}"
    # Simplify a/b
    m2 = re.match(r"^(-?\d+)/(-?\d+)$", s)
    if m2:
        num, den = int(m2.group(1)), int(m2.group(2))
        g = math.gcd(abs(num), abs(den)) or 1
        num //= g; den //= g
        if den < 0: num, den = -num, -den
        return str(num) if den == 1 else f"{num}/{den}"
    # Pure integer
    if re.match(r"^-?\d+$", s):
        return str(int(s))
    return s.lower().rstrip(".")

def extract_math(content, full, is_int=False):
    if is_int:
        v = ev.extract_int(content, full)
        return str(v) if v is not None else None
    for txt in (content or "", full or ""):
        ms = re.findall(r"FINAL_ANSWER\s*:\s*([^\n]+)", txt, flags=re.I)
        if ms:
            ans = ms[-1].strip().strip("*` .")
            if ans:
                return norm_math(ans)
        mb = re.findall(r"\\boxed\{([^{}]+(?:\{[^{}]*\}[^{}]*)*)\}", txt)
        if mb:
            return norm_math(mb[-1])
    return None

def wilson_ci(k, n, z=1.96):
    p = k / n
    denom = 1 + z*z/n
    center = (p + z*z/(2*n)) / denom
    half = z * math.sqrt((p*(1-p) + z*z/(4*n)) / n) / denom
    return [round(100*(center - half), 2), round(100*(center + half), 2)]

def exact_mcnemar_p(wins, losses):
    n = wins + losses
    if n == 0: return 1.0
    k = min(wins, losses)
    cdf = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, round(2.0 * cdf, 6))

# Load benchmarks
aime_raw = json.load(open("./work/aime25.json"))
hmmt_raw = json.load(open("./work/benchmarks/hmmt_feb_2025.json"))
omni_raw = json.load(open("./work/benchmarks/omni_math_hard50.json"))
prev_m = json.load(open("./work/spark_muse_state.json"))["aime"]
prev_q = json.load(open("./work/spark_qwen4_state.json"))["aime"]

state = {"aime": [], "hmmt": [], "omni": [], "summary": {}}
if os.path.exists(OUT_JSON):
    state = json.load(open(OUT_JSON))

if not state["aime"]:
    for i, r in enumerate(aime_raw):
        pm_val = prev_m[i]["preds"].get("muse")
        pq_val = prev_q[i]["preds"].get("qwen4")
        state["aime"].append({
            "idx": i, "gold": str(int(r["answer"])), "is_int": True, "problem": r["problem"].strip(),
            "preds": {"muse": str(pm_val) if pm_val is not None else None, "qwen4": str(pq_val) if pq_val is not None else None},
            "tokens": {"muse": prev_m[i]["tokens"].get("muse", 0), "qwen4": prev_q[i]["tokens"].get("qwen4", 0)},
            "texts": {"muse": prev_m[i]["texts"].get("muse", ""), "qwen4": prev_q[i]["texts"].get("qwen4", "")},
            "swarm": {},
        })
if not state["hmmt"]:
    for i, r in enumerate(hmmt_raw):
        state["hmmt"].append({
            "idx": i, "gold": norm_math(r["answer"]), "is_int": False, "problem": r["problem"].strip(),
            "preds": {}, "tokens": {}, "texts": {}, "swarm": {},
        })
if not state["omni"]:
    for i, r in enumerate(omni_raw):
        state["omni"].append({
            "idx": i, "gold": norm_math(r["answer"]), "is_int": True, "difficulty": r["difficulty"],
            "problem": r["problem"].strip(), "preds": {}, "tokens": {}, "texts": {}, "swarm": {},
        })

lock = threading.Lock()
def save():
    tmp = OUT_JSON + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, OUT_JSON)

t0 = time.monotonic()

def run_model_bench(mkey, bname, max_workers=8, max_tokens=7168):
    items = state[bname]
    todo = [it for it in items if mkey not in it["preds"]]
    if not todo:
        ok = sum(1 for x in items if x["preds"].get(mkey) == x["gold"])
        print(f"  [Dir-D {bname:4s} {mkey:7s}] already complete: {ok}/{len(items)}", flush=True)
        return
    print(f"  [Dir-D {bname:4s} {mkey:7s}] launching {len(todo)}/{len(items)} items ({max_workers} slots)...", flush=True)
    url = URLS[mkey]
    def do_one(it):
        sys_m = ev.SYS_AIME if it["is_int"] else SYS_MATH
        for attempt in range(2):
            try:
                r = ev.ask_unclipped(url, sys_m, it["problem"], "aime", max_tokens=max_tokens, model_key=mkey)
                pred = extract_math(r["content"], r["full"], is_int=it["is_int"])
                with lock:
                    it["preds"][mkey] = pred
                    it["tokens"][mkey] = r["tokens"]
                    it["texts"][mkey] = (r["content"] or r["full"])[-2000:]
                    done = sum(1 for x in items if mkey in x["preds"])
                    ok = sum(1 for x in items if x["preds"].get(mkey) == x["gold"])
                    if done % 10 == 0 or done == len(items):
                        print(f"    [Dir-D {bname:4s} {mkey:7s}] {done:2d}/{len(items)} | acc={ok}/{done} ({100*ok/done:5.1f}%) | wall={time.monotonic()-t0:.0f}s", flush=True)
                        save()
                return
            except Exception as e:
                if attempt == 1:
                    with lock:
                        it["preds"][mkey] = None
                        it["tokens"][mkey] = 0
                        it["texts"][mkey] = ""
                        save()
                    print(f"    [Dir-D {bname:4s} {mkey:7s} #{it['idx']}] ERR: {e}", flush=True)
                else:
                    time.sleep(3)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        list(ex.map(do_one, todo))
    save()

# Phase 1: Run all 3 peer families in parallel across the 3 dedicated inference Sparks!
print("=== DIRECTION D PHASE 1: PEER-MATCHED 3-FAMILY POWERHOUSE (MUSE + QWEN4 + INKLING-2-MINI) ===", flush=True)
def family_pipeline(mkey):
    # AIME: only Inkling needs to run (Muse & Qwen4 already 100% done!)
    run_model_bench(mkey, "aime", max_workers=6 if mkey == "muse" else 8, max_tokens=7168)
    run_model_bench(mkey, "hmmt", max_workers=6 if mkey == "muse" else 8, max_tokens=7168)
    run_model_bench(mkey, "omni", max_workers=6 if mkey == "muse" else 8, max_tokens=6144)

with concurrent.futures.ThreadPoolExecutor(max_workers=3) as fam_ex:
    futs = [fam_ex.submit(family_pipeline, m) for m in ("muse", "qwen4", "inkling")]
    for f in futs:
        f.result()

# Phase 2: Blinded 3-Family Adjudication on all disagreements!
print("\n=== DIRECTION D PHASE 2: BLINDED 3-FAMILY COUNCIL (MUSE + QWEN4 + INKLING-2-MINI) ===", flush=True)
for bname in ("aime", "hmmt", "omni"):
    items = state[bname]
    dis = []
    for it in items:
        p = it["preds"]
        vals = [p[m] for m in ("muse", "qwen4", "inkling") if p.get(m) is not None]
        cnt = Counter(vals)
        top_v, top_c = cnt.most_common(1)[0] if vals else (None, 0)
        it["swarm"]["majority_3fam"] = top_v if top_c >= 2 else (p.get("muse") or p.get("inkling") or p.get("qwen4"))
        if len(cnt) == 1 and len(vals) == 3:
            for k_sw in ("judge_muse", "judge_qwen4", "judge_inkling", "council_3fam"):
                it["swarm"][k_sw] = top_v
        else:
            dis.append(it)
    print(f"  [{bname:4s}] Blinded judging {len(dis)}/{len(items)} disagreements across 3 families...", flush=True)

    def build_prompt(it):
        order = sorted(
            [m for m in ("muse", "qwen4", "inkling") if it["preds"].get(m) is not None],
            key=lambda m: hashlib.sha256(f"d:{bname}:{it['idx']}:{m}".encode()).hexdigest()
        )
        blocks = [f"Derivation {j} (concludes {it['preds'][m]}):\n{(it['texts'].get(m) or '')[-1400:]}" for j, m in enumerate(order, 1)]
        return (
            f"Problem:\n{it['problem']}\n\n"
            f"Below are independent anonymized candidate derivations that reached different answers. "
            f"Check every algebraic/logical step from first principles, identify which derivation is mathematically valid "
            f"(or derive the right answer yourself if all have errors), and end with: FINAL_ANSWER: <answer>.\n\n"
            + "\n\n---\n\n".join(blocks)
        )

    prompts = {it["idx"]: build_prompt(it) for it in dis}
    def run_judge(jkey):
        swk = f"judge_{jkey}"
        todo = [it for it in dis if swk not in it["swarm"]]
        if not todo: return
        def do_j(it):
            sys_m = ev.SYS_AIME if it["is_int"] else SYS_MATH
            val = None
            for attempt in range(2):
                try:
                    r = ev.ask_unclipped(URLS[jkey], sys_m, prompts[it["idx"]], "aime", max_tokens=5120, model_key=jkey)
                    val = extract_math(r["content"], r["full"], is_int=it["is_int"])
                    break
                except Exception:
                    time.sleep(2)
            with lock:
                it["swarm"][swk] = val if val is not None else it["swarm"]["majority_3fam"]
                save()
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            list(ex.map(do_j, todo))

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as jex:
        for fut in [jex.submit(run_judge, m) for m in ("muse", "qwen4", "inkling")]:
            fut.result()

    for it in dis:
        votes = [it["swarm"][f"judge_{m}"] for m in ("muse", "qwen4", "inkling") if it["swarm"].get(f"judge_{m}") is not None]
        vc = Counter(votes)
        tv, tc = vc.most_common(1)[0] if votes else (None, 0)
        maj = it["swarm"]["majority_3fam"]
        it["swarm"]["council_3fam"] = tv if tc >= 2 else (maj if maj in votes else it["swarm"]["judge_muse"])
    save()

# Full summary
summary = {}
for bname in ("aime", "hmmt", "omni"):
    items = state[bname]
    n = len(items)
    solos = {m: sum(1 for x in items if x["preds"].get(m) == x["gold"]) for m in ("muse", "qwen4", "inkling")}
    best_m = max(solos, key=solos.get)
    summary[bname] = {"n": n, "best_solo": best_m, "rows": {}}
    print(f"\n==================== DIRECTION D: {bname.upper()} (n={n}) ====================", flush=True)
    rows = [
        ("Solo Meta Muse 1.5 30B",        lambda x: x["preds"].get("muse")),
        ("Solo Alibaba Qwen4 35B A3B",    lambda x: x["preds"].get("qwen4")),
        ("Solo Thinking Inkling 2 Mini",  lambda x: x["preds"].get("inkling")),
        ("3-Family Majority Vote",        lambda x: x["swarm"]["majority_3fam"]),
        ("Blinded Muse Judge",            lambda x: x["swarm"]["judge_muse"]),
        ("Blinded Inkling Judge",         lambda x: x["swarm"]["judge_inkling"]),
        ("Blinded Qwen4 Judge",           lambda x: x["swarm"]["judge_qwen4"]),
        ("Blinded 3-Fam Peer Council",    lambda x: x["swarm"]["council_3fam"]),
    ]
    for label, fn in rows:
        k = sum(1 for x in items if fn(x) == x["gold"])
        ci = wilson_ci(k, n)
        w = sum(1 for x in items if fn(x) == x["gold"] and x["preds"].get(best_m) != x["gold"])
        l = sum(1 for x in items if fn(x) != x["gold"] and x["preds"].get(best_m) == x["gold"])
        p = exact_mcnemar_p(w, l)
        print(f"  {label:32s}: {k:2d}/{n} ({100*k/n:5.2f}%) CI={ci} | vs {best_m}: +{w}/-{l} (p={p:.4f})", flush=True)
        summary[bname]["rows"][label] = {"k": k, "n": n, "pct": round(100*k/n, 2), "ci95": ci, "wins": w, "losses": l, "mcnemar_p": p}
    u3 = sum(1 for x in items if x["gold"] in (x["preds"].get("muse"), x["preds"].get("qwen4"), x["preds"].get("inkling")))
    em = sum(1 for x in items if x["swarm"]["council_3fam"] == x["gold"] and x["gold"] not in (x["preds"].get("muse"), x["preds"].get("qwen4"), x["preds"].get("inkling")))
    unam = [x for x in items if len({x["preds"].get(m) for m in ("muse","qwen4","inkling") if x["preds"].get(m) is not None}) == 1 and all(x["preds"].get(m) is not None for m in ("muse","qwen4","inkling"))]
    unam_ok = sum(1 for x in unam if x["preds"]["muse"] == x["gold"])
    summary[bname]["meta"] = {"oracle_union": u3, "emergent_solves": em, "unanimous_ok": unam_ok, "unanimous_n": len(unam)}
    print(f"  3-Family Peer Oracle Union: {u3}/{n} ({100*u3/n:.2f}%) | Unanimous: {unam_ok}/{len(unam)} | Emergent: {em}", flush=True)

state["summary"] = summary
save()
print("\nSAVED DIRECTION D PEER SWARM RESULTS ->", OUT_JSON, flush=True)
