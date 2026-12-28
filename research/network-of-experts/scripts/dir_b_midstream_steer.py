#!/usr/bin/env python3
"""
Direction B: Mid-Stream "Interrupt & Steer" Collaborative Co-Solving (Zero Training)
  - Targets the 58 hardest Official GPQA Diamond items:
      * All 42 Muse != Qwen4 disagreement items
      * All 16 0/3-solo-fail items (testing whether mid-stream co-solving breaks the 91.92% solo oracle ceiling!)
  - Protocol (Interleaved Mid-Thought Steering):
      1. Stage 1 (Checkpoint @ 512 tokens): Qwen4 begins solving from scratch for ONLY 512 tokens
         (stopping early if it already reaches FINAL_ANSWER).
      2. Entropy / Mid-Stream Trigger: If Qwen4 hasn't concluded OR shows elevated token entropy (mean_h > 0.25
         or p90_h > 0.90), we immediately send ONLY its compact 512-token partial derivation to Muse 30B!
      3. Stage 2 (Surgical Peer Critique @ <= 220 tokens): Muse inspects Qwen4's partial derivation mid-flight
         and emits a tight <=220-token critique: confirming valid steps OR flagging the exact flawed equation/premise
         and stating the right physical/mathematical direction (WITHOUT writing a full 3,500-token essay!).
      4. Stage 3 (Steered Completion): Qwen4 resumes from its checkpoint with Muse's surgical 220-token hint
         injected into context, completing the solution cleanly (max 2048 tokens) with FINAL_ANSWER.
      5. Also runs symmetric direction (Muse 512-tok checkpoint -> Qwen4 220-tok surgical steer -> Muse completion)
         on the 16 0/3-solo-fail items to measure true bidirectional emergent solving!
  - Directly compares Accuracy, Total Tokens Burned, and Emergent Solves (0/3 solo -> PASS) against:
      * Solo Qwen4 / Solo Muse (no help)
      * Late-Stage Full-Text Blinded Debate (11,307 tok/q baseline)
"""
import concurrent.futures, json, math, os, sys, threading, time, urllib.request
sys.path.insert(0, "./work")
import spark_full_eval as ev

MUSE_URL = os.environ.get("MUSE_URL", "http://127.0.0.1:18101/v1/chat/completions")
QWEN_URL = os.environ.get("QWEN4_URL", "http://127.0.0.1:18102/v1/chat/completions")
FINAL_JSON = "./work/spark_official_198_30_final.json"
OUT_JSON = "./work/dir_b_midstream_results.json"

gpqa_raw = json.load(open("./work/gpqa_diamond.json"))
prev = json.load(open(FINAL_JSON))

# Select all 42 Muse != Qwen4 disagreements + all 16 0/3-solo-fail items (unique union)
target_ids = []
id_tags = {}
for x in prev["items"]["gpqa"]:
    i = x["idx"]
    is_mq_dis = not (x["preds"]["muse"] is not None and x["preds"]["muse"] == x["preds"]["qwen4"])
    is_0of3 = all(x["preds"][m] != x["gold"] for m in ("muse", "qwen4", "gemma4"))
    if is_mq_dis or is_0of3:
        target_ids.append(i)
        id_tags[i] = {"mq_dis": is_mq_dis, "zero_of_3": is_0of3}

print(f"[Dir-B] Target set: {len(target_ids)} hardest GPQA items (mq_dis={sum(1 for t in id_tags.values() if t['mq_dis'])}, zero_of_3={sum(1 for t in id_tags.values() if t['zero_of_3'])})", flush=True)

state = {}
if os.path.exists(OUT_JSON):
    state = json.load(open(OUT_JSON)).get("items", {})

lock = threading.Lock()
def save(summary=None):
    tmp = OUT_JSON + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"summary": summary or {}, "items": state}, f, indent=2)
    os.replace(tmp, OUT_JSON)

def chat_call(url, msgs, max_tokens, logprobs=False):
    body = {
        "model": "m",
        "messages": msgs,
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    if logprobs:
        body["logprobs"] = True
        body["top_logprobs"] = 5
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=1200) as r:
        res = json.loads(r.read())
    dt = time.monotonic() - t0
    ch = res["choices"][0]
    msg = ch["message"]
    content = msg.get("content") or ""
    rc = msg.get("reasoning_content") or ""
    full = (rc + "\n" + content).strip() if rc else content
    toks = res.get("usage", {}).get("completion_tokens", 0)
    mean_h = 0.0
    if logprobs:
        lp_items = (ch.get("logprobs") or {}).get("content") or []
        hs = []
        for tok in lp_items:
            tops = tok.get("top_logprobs") or []
            if not tops: continue
            ps = [math.exp(max(-30.0, float(x["logprob"]))) for x in tops]
            z = sum(ps)
            if z <= 0: continue
            hs.append(-sum((p/z)*math.log2(max(p/z, 1e-12)) for p in ps))
        mean_h = sum(hs)/len(hs) if hs else 0.0
    return {"content": content, "full": full, "tokens": toks, "dt": round(dt, 2), "mean_h": round(mean_h, 4)}

def run_midstream_pair(prob, primary_url, peer_url):
    """Primary starts for 640 tok -> Peer gives compact <=280 tok mid-stream critique -> Primary completes."""
    # Step 1: Compact initial reasoning checkpoint (capped at 640 tokens!)
    sys_s1 = (
        "You are an expert PhD scientist. Lay out the key governing equations, assumptions, and initial "
        "calculation steps concisely. If completely certain, end with FINAL_ANSWER: <A|B|C|D>."
    )
    r1 = chat_call(primary_url, [
        {"role": "system", "content": sys_s1},
        {"role": "user", "content": prob},
    ], max_tokens=640, logprobs=True)

    pred1 = ev.extract_choice(r1["content"], r1["full"])
    # Trigger mid-stream peer steering if primary didn't finish OR entropy is elevated (>0.22 bits)
    steered = (pred1 is None) or (r1["mean_h"] > 0.22)
    peer_toks = 0
    s3_toks = 0
    critique_txt = ""

    if not steered:
        return {
            "pred": pred1, "steered": False, "s1_tok": r1["tokens"], "peer_tok": 0, "s3_tok": 0,
            "total_tok": r1["tokens"], "s1_h": r1["mean_h"],
        }

    # Step 2: Peer mid-stream surgical critique (compact! <=384 tokens total including reasoning)
    partial = r1["full"][-1800:]
    sys_peer = (
        "You are a terse peer-review scientist interrupting a colleague mid-derivation. "
        "In <=120 words, audit ONLY their key equations/assumptions below: confirm what is right, "
        "immediately flag any sign error, missing factor, or wrong physical assumption, and give "
        "the exact corrected step needed to reach the right answer."
    )
    peer_prompt = f"Problem:\n{prob}\n\nColleague's partial derivation (stopped mid-stream):\n{partial}\n\nGive your terse mid-stream correction/guidance:"
    r2 = chat_call(peer_url, [
        {"role": "system", "content": sys_peer},
        {"role": "user", "content": peer_prompt},
    ], max_tokens=512, logprobs=False)
    peer_toks = r2["tokens"]
    critique_txt = (r2["content"] or r2["full"])[-900:]

    # Step 3: Steered completion by primary (incorporating surgical peer hint, bounded to 1536 tokens!)
    sys_s3 = (
        "You are an expert PhD scientist completing your solution after receiving a brief peer check. "
        "Critically evaluate the peer's check, fix any flaw it caught (or reject it if it is mistaken), "
        "finish the calculation concisely, and end with FINAL_ANSWER: <A|B|C|D>."
    )
    s3_prompt = (
        f"Problem:\n{prob}\n\n"
        f"Your partial work so far:\n{partial}\n\n"
        f"Mid-stream peer check:\n{critique_txt}\n\n"
        f"Now resolve the check concisely and finish with FINAL_ANSWER: <A|B|C|D>."
    )
    r3 = chat_call(primary_url, [
        {"role": "system", "content": sys_s3},
        {"role": "user", "content": s3_prompt},
    ], max_tokens=1792, logprobs=False)
    s3_toks = r3["tokens"]
    pred3 = ev.extract_choice(r3["content"], r3["full"])
    if pred3 is None:
        # Tiny 128-token forced extraction if primary was near completion
        r4 = chat_call(primary_url, [
            {"role": "system", "content": "Output ONLY: FINAL_ANSWER: <A|B|C|D>"},
            {"role": "user", "content": f"Problem:\n{prob}\n\nWork:\n{r3['full'][-1200:]}\n\nState FINAL_ANSWER:"},
        ], max_tokens=128)
        s3_toks += r4["tokens"]
        pred3 = ev.extract_choice(r4["content"], r4["full"]) or pred1

    return {
        "pred": pred3, "steered": True,
        "s1_tok": r1["tokens"], "peer_tok": peer_toks, "s3_tok": s3_toks,
        "total_tok": r1["tokens"] + peer_toks + s3_toks,
        "s1_h": r1["mean_h"],
    }

t0 = time.monotonic()
todo = [i for i in target_ids if str(i) not in state]
print(f"[Dir-B] Running mid-stream steering on {len(todo)}/{len(target_ids)} items (4 concurrent workers)...", flush=True)

def do_one(i):
    prob = gpqa_raw[i]["question"].strip()
    gold = gpqa_raw[i]["answer"].strip().upper()
    try:
        # Direction 1: Qwen4 primary <-> Muse mid-stream steer (fast cheap primary!)
        q_m = run_midstream_pair(prob, QWEN_URL, MUSE_URL)
        # Direction 2: Muse primary <-> Qwen4 mid-stream steer (strong primary!)
        m_q = run_midstream_pair(prob, MUSE_URL, QWEN_URL)
        with lock:
            state[str(i)] = {
                "idx": i, "gold": gold, "tags": id_tags[i],
                "qwen_steered_by_muse": q_m,
                "muse_steered_by_qwen": m_q,
            }
            done = len(state)
            if done % 6 == 0 or done == len(target_ids):
                ok_qm = sum(1 for v in state.values() if v["qwen_steered_by_muse"]["pred"] == v["gold"])
                ok_mq = sum(1 for v in state.values() if v["muse_steered_by_qwen"]["pred"] == v["gold"])
                avg_t_qm = sum(v["qwen_steered_by_muse"]["total_tok"] for v in state.values()) / done
                avg_t_mq = sum(v["muse_steered_by_qwen"]["total_tok"] for v in state.values()) / done
                print(f"  [Dir-B] {done:2d}/{len(target_ids)} | Q<-M: {ok_qm}/{done} ({100*ok_qm/done:5.1f}%, {avg_t_qm:.0f} tok) | M<-Q: {ok_mq}/{done} ({100*ok_mq/done:5.1f}%, {avg_t_mq:.0f} tok) | wall={time.monotonic()-t0:.0f}s", flush=True)
                save()
    except Exception as e:
        print(f"  [Dir-B #{i}] ERR: {e}", flush=True)

with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    list(ex.map(do_one, todo))

# Compute complete head-to-head comparison against Solo & Late-Stage Text Debate!
items_198 = prev["items"]["gpqa"]
# Full-198 spliced score: on M==Q (156 items) take M==Q; on the 42 M!=Q disagreements take mid-stream steered!
def eval_198(field):
    ok, toks = 0, 0
    emergent_0of3 = 0
    for x in items_198:
        i = str(x["idx"])
        is_mq_agree = (x["preds"]["muse"] is not None and x["preds"]["muse"] == x["preds"]["qwen4"])
        if not is_mq_agree and i in state:
            pred = state[i][field]["pred"]
            toks += state[i][field]["total_tok"]
        else:
            pred = x["preds"]["muse"] if is_mq_agree else x["preds"]["qwen4"]
            toks += x["tokens"]["qwen4"] + x["tokens"]["muse"]
        if pred == x["gold"]:
            ok += 1
    for i_s, v in state.items():
        if v["tags"]["zero_of_3"] and v[field]["pred"] == v["gold"]:
            emergent_0of3 += 1
    return ok, round(100*ok/198, 2), round(toks/198, 0), emergent_0of3

# Also compute standalone accuracy on the 58 hardest items vs Solo Muse, Solo Qwen4, Late Blinded Muse Judge
sub_n = len(state)
s_muse = sum(1 for i_s, v in state.items() if items_198[int(i_s)]["preds"]["muse"] == v["gold"])
s_qwen = sum(1 for i_s, v in state.items() if items_198[int(i_s)]["preds"]["qwen4"] == v["gold"])
s_late = sum(1 for i_s, v in state.items() if items_198[int(i_s)]["swarm"]["judge_muse_3fam"] == v["gold"])
s_qm   = sum(1 for v in state.values() if v["qwen_steered_by_muse"]["pred"] == v["gold"])
s_mq   = sum(1 for v in state.values() if v["muse_steered_by_qwen"]["pred"] == v["gold"])
t_qm   = round(sum(v["qwen_steered_by_muse"]["total_tok"] for v in state.values()) / max(1, sub_n), 0)
t_mq   = round(sum(v["muse_steered_by_qwen"]["total_tok"] for v in state.values()) / max(1, sub_n), 0)
t_late = round(sum(items_198[int(i_s)]["tokens"]["muse"] + items_198[int(i_s)]["tokens"]["qwen4"] + items_198[int(i_s)]["tokens"]["gemma4"] + 1800 for i_s in state) / max(1, sub_n), 0)

em_qm = sum(1 for v in state.values() if v["tags"]["zero_of_3"] and v["qwen_steered_by_muse"]["pred"] == v["gold"])
em_mq = sum(1 for v in state.values() if v["tags"]["zero_of_3"] and v["muse_steered_by_qwen"]["pred"] == v["gold"])
em_union = sum(1 for v in state.values() if v["tags"]["zero_of_3"] and (v["qwen_steered_by_muse"]["pred"] == v["gold"] or v["muse_steered_by_qwen"]["pred"] == v["gold"]))

ok198_qm, pct198_qm, _, _ = eval_198("qwen_steered_by_muse")
ok198_mq, pct198_mq, _, _ = eval_198("muse_steered_by_qwen")

summary = {
    "hard_subset_n": sub_n,
    "hard_subset_acc": {
        "solo_muse": f"{s_muse}/{sub_n} ({100*s_muse/max(1,sub_n):.1f}%)",
        "solo_qwen4": f"{s_qwen}/{sub_n} ({100*s_qwen/max(1,sub_n):.1f}%)",
        "late_blinded_muse_judge": f"{s_late}/{sub_n} ({100*s_late/max(1,sub_n):.1f}%)",
        "midstream_qwen_steered_by_muse": f"{s_qm}/{sub_n} ({100*s_qm/max(1,sub_n):.1f}%)",
        "midstream_muse_steered_by_qwen": f"{s_mq}/{sub_n} ({100*s_mq/max(1,sub_n):.1f}%)",
    },
    "hard_subset_avg_tokens": {
        "late_3fam_debate": t_late,
        "midstream_qwen_steered_by_muse": t_qm,
        "midstream_muse_steered_by_qwen": t_mq,
        "token_savings_vs_late_qm": f"{round(100*(1 - t_qm/max(1,t_late)), 1)}%",
        "token_savings_vs_late_mq": f"{round(100*(1 - t_mq/max(1,t_late)), 1)}%",
    },
    "emergent_solves_from_16_zero_of_3_solo": {
        "qwen_steered_by_muse": em_qm,
        "muse_steered_by_qwen": em_mq,
        "either_midstream": em_union,
    },
    "full_198_with_midstream_on_disagreements": {
        "qwen_steered_by_muse": f"{ok198_qm}/198 ({pct198_qm}%)",
        "muse_steered_by_qwen": f"{ok198_mq}/198 ({pct198_mq}%)",
    },
}
print("\n=== DIRECTION B MID-STREAM STEERING SUMMARY ===")
print(json.dumps(summary, indent=2), flush=True)
save(summary)
