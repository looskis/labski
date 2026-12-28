#!/usr/bin/env python3
"""
Direction A: Uncertainty-Gated Cascade & Selective Wakeup (Zero Training)
  - Extracts real token-level logprobs & Shannon entropy from our cheapest MoE (Qwen4 35B A3B, 3B active)
    across all 198/198 Official GPQA Diamond items + 30/30 Official AIME 2025 items.
  - Combines live Qwen4 uncertainty signals (answer-token entropy, tail-reasoning entropy,
    top-1 vs top-2 logprob margin, token-length ratio) with our verified Phase 1 + Phase 2 results
    to map the exact Accuracy vs Compute (Tokens & Active FLOPs) Pareto frontier:
      * Solo Qwen4 (1.0x)
      * Uncertainty-Gated Cascade (wake Muse ONLY when Qwen4 uncertain -> judge ONLY when M!=Q)
      * Unconditional M==Q Fast-Path (2.1x)
      * Full 3-Family Blinded Council (3.3x+)
"""
import concurrent.futures, json, math, os, sys, threading, time, urllib.request
sys.path.insert(0, "./work")
import spark_full_eval as ev

QWEN_URL = os.environ.get("QWEN4_URL", "http://127.0.0.1:18102/v1/chat/completions")
FINAL_JSON = "./work/spark_official_198_30_final.json"
OUT_JSON = "./work/dir_a_cascade_results.json"

gpqa_raw = json.load(open("./work/gpqa_diamond.json"))
aime_raw = json.load(open("./work/aime25.json"))
prev = json.load(open(FINAL_JSON))

state = {"gpqa": {}, "aime": {}}
if os.path.exists(OUT_JSON):
    old = json.load(open(OUT_JSON))
    state["gpqa"] = old.get("gpqa", {})
    state["aime"] = old.get("aime", {})

lock = threading.Lock()
def save(summary=None):
    tmp = OUT_JSON + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"gpqa": state["gpqa"], "aime": state["aime"], "summary": summary or {}}, f, indent=2)
    os.replace(tmp, OUT_JSON)

def ask_logprobs(sys_m, prompt, max_tokens):
    body = {
        "model": "qwen4",
        "messages": [
            {"role": "system", "content": sys_m},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "logprobs": True,
        "top_logprobs": 5,
    }
    req = urllib.request.Request(
        QWEN_URL, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=1800) as r:
        res = json.loads(r.read())
    dt = time.monotonic() - t0
    ch = res["choices"][0]
    msg = ch["message"]
    content = msg.get("content") or ""
    rc = msg.get("reasoning_content") or ""
    full = (rc + "\n" + content).strip() if rc else content
    toks = res.get("usage", {}).get("completion_tokens", 0)
    lp_items = (ch.get("logprobs") or {}).get("content") or []

    # Compute exact token-level Shannon entropies (bits) and top1-top2 margins
    entropies = []
    margins = []
    ans_ent = None
    ans_margin = None
    for idx_t, tok in enumerate(lp_items):
        tops = tok.get("top_logprobs") or []
        if not tops:
            continue
        probs = [math.exp(max(-30.0, float(x["logprob"]))) for x in tops]
        z = sum(probs)
        if z <= 0:
            continue
        p_norm = [p / z for p in probs]
        h = -sum(p * math.log2(max(p, 1e-12)) for p in p_norm)
        m = (float(tops[0]["logprob"]) - float(tops[1]["logprob"])) if len(tops) >= 2 else 10.0
        entropies.append(h)
        margins.append(m)
        # Track the last token containing A/B/C/D or digit near end of response
        t_str = (tok.get("token") or "").strip()
        if idx_t >= max(0, len(lp_items) - 16) and t_str in ("A", "B", "C", "D"):
            ans_ent = h
            ans_margin = m

    mean_h = sum(entropies) / len(entropies) if entropies else 1.5
    p90_h = sorted(entropies)[int(0.9 * len(entropies))] if entropies else 1.5
    max_h = max(entropies) if entropies else 2.5
    high_h_frac = sum(1 for h in entropies if h > 1.0) / max(1, len(entropies))
    mean_margin = sum(margins) / len(margins) if margins else 0.0
    return {
        "content": content, "full": full, "tokens": toks, "dt": round(dt, 2),
        "n_lp": len(entropies),
        "mean_h": round(mean_h, 4), "p90_h": round(p90_h, 4), "max_h": round(max_h, 4),
        "high_h_frac": round(high_h_frac, 4),
        "mean_margin": round(mean_margin, 4),
        "ans_ent": round(ans_ent, 4) if ans_ent is not None else round(mean_h, 4),
        "ans_margin": round(ans_margin, 4) if ans_margin is not None else round(mean_margin, 4),
    }

t_start = time.monotonic()
for b, raw, max_t in [("gpqa", gpqa_raw, 5120), ("aime", aime_raw, 7168)]:
    sys_m = ev.SYS_GPQA if b == "gpqa" else ev.SYS_AIME
    todo = [i for i in range(len(raw)) if str(i) not in state[b]]
    print(f"[Dir-A {b}] Extracting real Qwen4 logprobs/entropy for {len(todo)}/{len(raw)} items across 8 slots...", flush=True)
    def do_one(i):
        prob = raw[i]["question"].strip() if b == "gpqa" else raw[i]["problem"].strip()
        for attempt in range(2):
            try:
                r = ask_logprobs(sys_m, prob, max_t)
                pred = ev.extract_choice(r["content"], r["full"]) if b == "gpqa" else ev.extract_int(r["content"], r["full"])
                gold = raw[i]["answer"].strip().upper() if b == "gpqa" else int(raw[i]["answer"])
                with lock:
                    state[b][str(i)] = {
                        "idx": i, "gold": gold, "pred": pred, "correct": (pred == gold),
                        "tokens": r["tokens"], "dt": r["dt"], "n_lp": r["n_lp"],
                        "mean_h": r["mean_h"], "p90_h": r["p90_h"], "max_h": r["max_h"],
                        "high_h_frac": r["high_h_frac"], "mean_margin": r["mean_margin"],
                        "ans_ent": r["ans_ent"], "ans_margin": r["ans_margin"],
                    }
                    done = len(state[b])
                    if done % 20 == 0 or done == len(raw):
                        ok = sum(1 for x in state[b].values() if x["correct"])
                        print(f"  [Dir-A {b}] {done:3d}/{len(raw)} | acc={ok}/{done} ({100*ok/done:.1f}%) | wall={time.monotonic()-t_start:.0f}s", flush=True)
                        save()
                return
            except Exception as e:
                if attempt == 1:
                    print(f"  [Dir-A {b} #{i}] ERR: {e}", flush=True)
                else:
                    time.sleep(2)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(do_one, todo))
    save()

# Compute exact Pareto Frontier on GPQA (198/198) and AIME (30/30)!
summary = {}
for b in ["gpqa", "aime"]:
    its = prev["items"][b]
    n = len(its)
    # Build composite uncertainty score strictly from Qwen4's own unsupervised generation signals (zero labels!):
    # z_unc = normalized(tokens) + normalized(mean_h) + normalized(high_h_frac) + (1.0 if pred is None else 0)
    recs = []
    for x in its:
        lp = state[b][str(x["idx"])]
        recs.append((x, lp))

    toks_all = [lp["tokens"] for _, lp in recs]
    hs_all   = [lp["mean_h"] for _, lp in recs]
    hf_all   = [lp["high_h_frac"] for _, lp in recs]
    def zscore(val, arr):
        mu = sum(arr) / len(arr)
        sd = math.sqrt(sum((v - mu)**2 for v in arr) / len(arr)) or 1.0
        return (val - mu) / sd

    scored = []
    for x, lp in recs:
        # Pure unsupervised uncertainty signal from Qwen4 alone:
        # Longer reasoning + higher token entropy + higher fraction of >1-bit uncertain tokens + null answer
        u_tok_h = zscore(lp["tokens"], toks_all) + zscore(lp["mean_h"], hs_all) + zscore(lp["high_h_frac"], hf_all)
        if lp["pred"] is None:
            u_tok_h += 5.0
        scored.append({"item": x, "lp": lp, "u_score": u_tok_h})

    # AUROC of uncertainty score predicting Qwen4 errors!
    errs = [r["u_score"] for r in scored if not r["lp"]["correct"]]
    ok_s = [r["u_score"] for r in scored if r["lp"]["correct"]]
    auroc = sum(1.0 if e > o else (0.5 if e == o else 0.0) for e in errs for o in ok_s) / max(1, len(errs)*len(ok_s))
    # Also AUROC of raw token length alone vs mean_h alone
    def calc_auroc(key_fn):
        e_v = [key_fn(r) for r in scored if not r["lp"]["correct"]]
        o_v = [key_fn(r) for r in scored if r["lp"]["correct"]]
        return sum(1.0 if e > o else (0.5 if e == o else 0.0) for e in e_v for o in o_v) / max(1, len(e_v)*len(o_v))

    auroc_tok = calc_auroc(lambda r: r["lp"]["tokens"])
    auroc_h   = calc_auroc(lambda r: r["lp"]["mean_h"])
    auroc_hf  = calc_auroc(lambda r: r["lp"]["high_h_frac"])

    # Sort descending by uncertainty and sweep escalation fraction f in [0%, 10%, ..., 100%]
    ranked = sorted(scored, key=lambda r: r["u_score"], reverse=True)
    pareto = []
    avg_q_tok = sum(r["lp"]["tokens"] for r in scored) / n
    avg_m_tok = sum(r["item"]["tokens"]["muse"] for r in scored) / n
    avg_g_tok = sum(r["item"]["tokens"]["gemma4"] for r in scored) / n

    for frac_pct in [0, 10, 20, 30, 40, 50, 60, 70, 80, 100]:
        k_esc = round(n * frac_pct / 100.0)
        esc_ids = {r["item"]["idx"] for r in ranked[:k_esc]}
        correct_c = 0
        total_toks = 0
        judge_calls = 0
        for r in scored:
            x, lp = r["item"], r["lp"]
            total_toks += lp["tokens"]
            if x["idx"] not in esc_ids:
                pred = x["preds"]["qwen4"]
            else:
                total_toks += x["tokens"]["muse"]
                pm, pq = x["preds"]["muse"], x["preds"]["qwen4"]
                if pm is not None and pm == pq:
                    pred = pm
                else:
                    judge_calls += 1
                    total_toks += 1400  # avg blinded Muse judge completion tokens
                    pred = x["swarm"]["judge_muse_3fam"]
            if pred == x["gold"]:
                correct_c += 1
        pareto.append({
            "esc_pct": frac_pct,
            "k_esc": k_esc,
            "judge_calls": judge_calls,
            "correct": correct_c,
            "acc_pct": round(100 * correct_c / n, 2),
            "avg_tok_per_q": round(total_toks / n, 0),
            "compute_vs_3fam": round((total_toks / n) / (avg_q_tok + avg_m_tok + avg_g_tok + 0.43 * 3600), 3),
            "compute_vs_qwen_solo": round((total_toks / n) / avg_q_tok, 2),
        })

    print(f"\n=== DIRECTION A PARETO ({b.upper()}, n={n}) | AUROC(error): composite={auroc:.3f}, tok={auroc_tok:.3f}, mean_H={auroc_h:.3f}, high_H_frac={auroc_hf:.3f} ===")
    for p in pareto:
        print(f"  Wake Muse on top {p['esc_pct']:3d}% uncertain ({p['k_esc']:3d}q, judge {p['judge_calls']:2d}q): acc={p['correct']:3d}/{n} ({p['acc_pct']:5.2f}%) | avg_tok={p['avg_tok_per_q']:5.0f} ({p['compute_vs_qwen_solo']:.2f}x Qwen4, {100*p['compute_vs_3fam']:.0f}% of 3-fam)")

    summary[b] = {
        "auroc": {"composite": round(auroc, 4), "tokens": round(auroc_tok, 4), "mean_h": round(auroc_h, 4), "high_h_frac": round(auroc_hf, 4)},
        "avg_tokens_solo": {"qwen4": round(avg_q_tok, 1), "muse": round(avg_m_tok, 1), "gemma4": round(avg_g_tok, 1)},
        "pareto": pareto,
    }

save(summary)
print("\nSAVED DIRECTION A RESULTS ->", OUT_JSON, flush=True)
