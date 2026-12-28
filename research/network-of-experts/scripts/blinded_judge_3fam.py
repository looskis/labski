#!/usr/bin/env python3
"""
Scientifically Rigorous Blinded 3-Family Judge Council & Full Official Leaderboard Scorer:
  - Merges 100% Official GPQA Diamond (198/198) + 100% Official AIME 2025 (30/30) across all 3 families:
      * Meta Muse Glimmer 1.5 30B
      * Alibaba Qwen4 35B A3B
      * Google Gemma 4 26B-A4B (merged from Part 1 + Part 2)
  - BLINDED judging: strips all model names and assigns deterministic SHA-256 shuffled anonymous labels
    ("Derivation 1", "Derivation 2", "Derivation 3") so no judge can exhibit brand or position bias.
  - Runs ALL THREE families in parallel as independent blinded judges on EVERY non-unanimous item:
      * Meta Muse Judge   (node-1 + node-2, 16 slots)
      * Alibaba Qwen4 Judge (node-3, 8 slots)
      * Google Gemma 4 Judge (node-4, 8 slots)
  - Computes exact Wilson 95% CIs, exact two-sided McNemar p-values vs best solo model (and vs every solo model),
    unanimous vs disagreement accuracy, and emergent solves (0/3 solo -> PASS).
"""
import concurrent.futures, hashlib, json, math, os, sys, threading, time
from collections import Counter
sys.path.insert(0, "./work")
import spark_full_eval as ev

M_PATH  = "./work/spark_muse_state.json"
Q_PATH  = "./work/spark_qwen4_state.json"
G1_PATH = "./work/spark_gemma4_state.json"
G2_PATH = "./work/spark_gemma4_p2.json"
OUT_ALL = "./work/spark_official_198_30_final.json"

sm = json.load(open(M_PATH))
sq = json.load(open(Q_PATH))
sg1 = json.load(open(G1_PATH))
sg2 = json.load(open(G2_PATH))

g2_map = {b: {it["idx"]: it for it in sg2[b]} for b in ["gpqa", "aime"]}

merged = {"gpqa": [], "aime": []}
for b in ["gpqa", "aime"]:
    n = len(sm[b])
    for i in range(n):
        im = sm[b][i]
        iq = sq[b][i]
        ig1 = sg1[b][i]
        ig2 = g2_map[b].get(i)
        # Prefer whichever Gemma 4 run completed item i with a non-null prediction
        if ig2 and ig2["preds"].get("gemma4") is not None:
            ig = ig2
        elif "gemma4" in ig1["preds"]:
            ig = ig1
        elif ig2 and "gemma4" in ig2["preds"]:
            ig = ig2
        else:
            ig = ig1
        # Verify complete coverage
        for fam_name, src_it in [("muse", im), ("qwen4", iq), ("gemma4", ig)]:
            if fam_name not in src_it["preds"]:
                raise RuntimeError(f"Missing Phase 1 result for {b} #{i} ({fam_name})!")
        rec = {
            "idx": i,
            "gold": im["gold"],
            "problem": im["problem"],
            "preds": {
                "muse":   im["preds"].get("muse"),
                "qwen4":  iq["preds"].get("qwen4"),
                "gemma4": ig["preds"].get("gemma4"),
            },
            "tokens": {
                "muse":   im["tokens"].get("muse", 0),
                "qwen4":  iq["tokens"].get("qwen4", 0),
                "gemma4": ig["tokens"].get("gemma4", 0),
            },
            "texts": {
                "muse":   im["texts"].get("muse", ""),
                "qwen4":  iq["texts"].get("qwen4", ""),
                "gemma4": ig["texts"].get("gemma4", ""),
            },
            "swarm": {},
        }
        merged[b].append(rec)

# Resume existing judge results if present
if os.path.exists(OUT_ALL):
    prev = json.load(open(OUT_ALL))
    for b in ["gpqa", "aime"]:
        for i, x in enumerate(prev.get("items", {}).get(b, [])):
            if i < len(merged[b]):
                merged[b][i]["swarm"].update(x.get("swarm", {}))

lock = threading.Lock()
def save(summary=None):
    obj = {
        "summary": summary or {},
        "items": {
            b: [{k: v for k, v in it.items() if k not in ("problem", "texts")} for it in merged[b]]
            for b in ["gpqa", "aime"]
        }
    }
    tmp = OUT_ALL + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, OUT_ALL)

def wilson_ci(k, n, z=1.96):
    p = k / n
    denom = 1 + z*z/n
    center = (p + z*z/(2*n)) / denom
    half = z * math.sqrt((p*(1-p) + z*z/(4*n)) / n) / denom
    return round(100*(center - half), 2), round(100*(center + half), 2)

def exact_mcnemar_p(wins, losses):
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    cdf = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, round(2.0 * cdf, 6))

def ask_with_retry(url, sys_m, prompt, bench, max_tokens, model_key):
    last_err = None
    for attempt in range(3):
        try:
            r = ev.ask_unclipped(url, sys_m, prompt, bench, max_tokens=max_tokens, model_key=model_key)
            val = ev.extract_choice(r["content"], r["full"]) if bench == "gpqa" else ev.extract_int(r["content"], r["full"])
            return val, r["tokens"]
        except Exception as e:
            last_err = e
            time.sleep(2 * (attempt + 1))
    print(f"  [WARN] {model_key} judge failed after 3 attempts: {last_err}", flush=True)
    return None, 0

def build_blinded_prompt(bench, it, model_keys):
    # Deterministically permute candidate order per question using SHA-256 (zero position/brand bias)
    order = sorted(
        [m for m in model_keys if it["preds"].get(m) is not None],
        key=lambda m: hashlib.sha256(f"{bench}:{it['idx']}:{m}".encode()).hexdigest()
    )
    blocks = []
    for idx_c, m in enumerate(order, 1):
        ans = it["preds"][m]
        txt = (it["texts"].get(m) or "")[-1400:]
        blocks.append(f"Derivation {idx_c} (concludes {ans}):\n{txt}")
    fmt = "letter A, B, C, or D" if bench == "gpqa" else "integer from 0 to 999"
    return (
        f"Problem:\n{it['problem']}\n\n"
        f"Below are independent anonymized candidate derivations that reached different conclusions. "
        f"Verify each derivation step-by-step from first principles, identify which reasoning is mathematically/scientifically sound "
        f"(or derive the correct answer yourself if all contain flaws), and end with: FINAL_ANSWER: <{fmt}>.\n\n"
        + "\n\n---\n\n".join(blocks)
    )

t0 = time.monotonic()
for b in ["gpqa", "aime"]:
    sys_m = ev.SYS_GPQA if b == "gpqa" else ev.SYS_AIME
    j_max_tok = 4096 if b == "gpqa" else 6144
    disagreements = []
    for it in merged[b]:
        p = it["preds"]
        non_null = {m: v for m, v in p.items() if v is not None}
        vals = list(non_null.values())
        cnt = Counter(vals)
        top_v, top_c = cnt.most_common(1)[0] if vals else (None, 0)
        # Pure 3-Family Majority Vote (tie breaks via Muse -> Qwen4 -> Gemma4)
        it["swarm"]["majority_3fam"] = top_v if top_c >= 2 else (
            p["muse"] if p["muse"] is not None else (p["qwen4"] if p["qwen4"] is not None else p["gemma4"])
        )
        it["swarm"]["mq_agree"] = (p["muse"] is not None and p["muse"] == p["qwen4"])
        if len(cnt) == 1 and len(vals) == 3:
            for k_sw in (
                "judge_muse_3fam", "judge_qwen4_3fam", "judge_gemma4_3fam",
                "judge_council_mq", "judge_council_3fam_sym",
                "mq_agree_or_judge_council", "mq_agree_or_sym_council",
            ):
                it["swarm"][k_sw] = top_v
        else:
            disagreements.append(it)

    print(f"\n=== {b.upper()}: BLINDED 3-FAMILY COUNCIL ON {len(disagreements)}/{len(merged[b])} NON-UNANIMOUS ITEMS (32 TOTAL SLOTS) ===", flush=True)

    prompts = {it["idx"]: build_blinded_prompt(b, it, ["muse", "qwen4", "gemma4"]) for it in disagreements}

    def run_judge_pool(judge_key, pool_urls, max_workers):
        sw_key = f"judge_{judge_key}_3fam"
        todo = [it for it in disagreements if sw_key not in it["swarm"]]
        if not todo:
            print(f"  [{b:4s} {judge_key:6s} judge] already complete ({len(disagreements)}/{len(disagreements)})", flush=True)
            return
        print(f"  [{b:4s} {judge_key:6s} judge] launching {len(todo)} items across {max_workers} slots...", flush=True)
        done_cnt = [0]
        def do_item(it):
            url = pool_urls[it["idx"] % len(pool_urls)]
            val, toks = ask_with_retry(url, sys_m, prompts[it["idx"]], b, j_max_tok, judge_key)
            with lock:
                it["swarm"][sw_key] = val if val is not None else it["swarm"]["majority_3fam"]
                it["swarm"][f"{sw_key}_raw_null"] = (val is None)
                done_cnt[0] += 1
                if done_cnt[0] % 10 == 0 or done_cnt[0] == len(todo):
                    ok_so_far = sum(1 for x in disagreements if x["swarm"].get(sw_key) == x["gold"])
                    tot_so_far = sum(1 for x in disagreements if sw_key in x["swarm"])
                    print(f"    [{b:4s} {judge_key:6s} judge] {done_cnt[0]:2d}/{len(todo)} | dis_acc={ok_so_far}/{tot_so_far} ({100*ok_so_far/max(1,tot_so_far):5.1f}%) | wall={time.monotonic()-t0:.0f}s", flush=True)
                    save()
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
            list(ex.map(do_item, todo))

    # Run all 3 judge families simultaneously across all 4 DGX Sparks!
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as fam_ex:
        futs = [
            fam_ex.submit(run_judge_pool, "muse",   ev.POOLS["muse"],   16),
            fam_ex.submit(run_judge_pool, "qwen4",  ev.POOLS["qwen4"],   8),
            fam_ex.submit(run_judge_pool, "gemma4", ev.POOLS["gemma4"],  8),
        ]
        for fut in futs:
            fut.result()

    # Aggregate council decisions cleanly
    for it in disagreements:
        jm = it["swarm"]["judge_muse_3fam"]
        jq = it["swarm"]["judge_qwen4_3fam"]
        jg = it["swarm"]["judge_gemma4_3fam"]
        maj = it["swarm"]["majority_3fam"]
        pm, pq = it["preds"]["muse"], it["preds"]["qwen4"]

        # 2-Strong-Judge Council (Muse + Qwen4 Judges, tiebreak by Phase-1 Majority)
        it["swarm"]["judge_council_mq"] = jm if jm == jq else (maj if maj in (jm, jq) else jm)

        # True Symmetric 3-Family Blinded Judge Council (majority of the 3 blinded judges; 3-way split -> Phase-1 majority)
        j_cnt = Counter([v for v in (jm, jq, jg) if v is not None])
        j_top_v, j_top_c = j_cnt.most_common(1)[0]
        it["swarm"]["judge_council_3fam_sym"] = j_top_v if j_top_c >= 2 else (maj if maj in (jm, jq, jg) else jm)

        # M==Q Fast-Path + Council fallback (only judge when Muse != Qwen4)
        it["swarm"]["mq_agree_or_judge_council"] = pm if (pm is not None and pm == pq) else it["swarm"]["judge_council_mq"]
        it["swarm"]["mq_agree_or_sym_council"]   = pm if (pm is not None and pm == pq) else it["swarm"]["judge_council_3fam_sym"]
    save()

# Compute complete scientific summary
summary = {}
for b in ["gpqa", "aime"]:
    items = merged[b]
    n = len(items)
    summary[b] = {}
    print(f"\n==================== OFFICIAL 100% {b.upper()} (n = {n}) ====================")
    solo_scores = {m: sum(1 for x in items if x["preds"].get(m) == x["gold"]) for m in ["muse", "qwen4", "gemma4"]}
    best_solo_m = max(solo_scores, key=solo_scores.get)

    rows = [
        ("Solo Google Gemma 4 26B-A4B",              lambda x: x["preds"]["gemma4"]),
        ("Solo Meta Muse Glimmer 1.5 30B",           lambda x: x["preds"]["muse"]),
        ("Solo Alibaba Qwen4 35B A3B",               lambda x: x["preds"]["qwen4"]),
        ("3-Family Majority Vote (Zero Judge)",      lambda x: x["swarm"]["majority_3fam"]),
        ("Blinded Cross-Family (Gemma 4 Judge)",     lambda x: x["swarm"]["judge_gemma4_3fam"]),
        ("Blinded Cross-Family (Qwen4 Judge)",       lambda x: x["swarm"]["judge_qwen4_3fam"]),
        ("Blinded Cross-Family (Muse Judge)",        lambda x: x["swarm"]["judge_muse_3fam"]),
        ("Blinded 2-Judge Council (M+Q+Maj)",        lambda x: x["swarm"]["judge_council_mq"]),
        ("Blinded 3-Family Symmetric Council",       lambda x: x["swarm"]["judge_council_3fam_sym"]),
        ("M==Q Fast-Path + Blinded 2-Judge Council", lambda x: x["swarm"]["mq_agree_or_judge_council"]),
        ("M==Q Fast-Path + Blinded 3-Judge Council", lambda x: x["swarm"]["mq_agree_or_sym_council"]),
    ]
    for label, fn in rows:
        k = sum(1 for x in items if fn(x) == x["gold"])
        lo, hi = wilson_ci(k, n)
        wins = sum(1 for x in items if fn(x) == x["gold"] and x["preds"][best_solo_m] != x["gold"])
        loss = sum(1 for x in items if fn(x) != x["gold"] and x["preds"][best_solo_m] == x["gold"])
        pval = exact_mcnemar_p(wins, loss)
        # Also compute vs EVERY solo model so we have complete significance matrix
        vs_all = {}
        for sm_k in ["muse", "qwen4", "gemma4"]:
            w_s = sum(1 for x in items if fn(x) == x["gold"] and x["preds"][sm_k] != x["gold"])
            l_s = sum(1 for x in items if fn(x) != x["gold"] and x["preds"][sm_k] == x["gold"])
            vs_all[sm_k] = {"wins": w_s, "losses": l_s, "mcnemar_p": exact_mcnemar_p(w_s, l_s)}
        print(f"  {label:42s}: {k:3d}/{n} ({100*k/n:6.2f}%) [95% CI: {lo:5.2f}-{hi:5.2f}%] | vs {best_solo_m}: +{wins}/-{loss} (p={pval:.4f})")
        summary[b][label] = {
            "k": k, "n": n, "pct": round(100*k/n, 2), "ci95": [lo, hi],
            "vs_best_solo": {"ref": best_solo_m, "wins": wins, "losses": loss, "mcnemar_p": pval},
            "vs_all_solo": vs_all,
        }

    u3 = sum(1 for x in items if any(x["preds"][m] == x["gold"] for m in ["muse", "qwen4", "gemma4"]))
    unam = [x for x in items if len(set(x["preds"][m] for m in ["muse", "qwen4", "gemma4"] if x["preds"][m] is not None)) == 1 and all(x["preds"][m] is not None for m in ["muse", "qwen4", "gemma4"])]
    unam_ok = sum(1 for x in unam if x["preds"]["muse"] == x["gold"])
    em_sym = sum(1 for x in items if x["swarm"]["judge_council_3fam_sym"] == x["gold"] and all(x["preds"][m] != x["gold"] for m in ["muse", "qwen4", "gemma4"]))
    em_mq  = sum(1 for x in items if x["swarm"]["judge_council_mq"] == x["gold"] and all(x["preds"][m] != x["gold"] for m in ["muse", "qwen4", "gemma4"]))
    print(f"  3-Family Oracle Union: {u3}/{n} ({100*u3/n:.2f}%) | 3-Family Unanimous: {unam_ok}/{len(unam)} ({100*unam_ok/max(1,len(unam)):.2f}%) | Emergent Solves (0/3 solo -> PASS): sym={em_sym}, mq={em_mq}")
    summary[b]["meta"] = {
        "oracle_union_3fam": u3, "unanimous_ok": unam_ok, "unanimous_n": len(unam),
        "emergent_solves_sym": em_sym, "emergent_solves_mq": em_mq,
    }

save(summary)
print(f"\nSAVED FINAL OFFICIAL RESULTS -> {OUT_ALL}", flush=True)
