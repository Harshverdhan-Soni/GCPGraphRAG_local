"""
GCP-GraphRAG Benchmark Suite
=============================
Implements 7 RAG benchmarks from Evidently AI adapted for your system:

1. NeedleInAHaystack (NIAH) — retrieval from long context
2. BeIR-style           — zero-shot retrieval across domains
3. FRAMES-style         — multi-hop factual reasoning
4. RAGTruth-style       — hallucination detection
5. RULER-style          — multi-needle retrieval
6. MMNeedle-style       — multimodal needle (image+text)
7. FEVER-style          — fact verification

Usage:
    cd gcp_graphrag
    venv\\Scripts\\activate
    python benchmark_suite.py --test all --output results/
    python benchmark_suite.py --test niah
    python benchmark_suite.py --test fever --verbose
"""

import os, sys, json, time, argparse, requests
from datetime import datetime
from pathlib import Path
from typing import Optional
import re
from collections import Counter

BASE_URL = os.getenv("GCP_API_URL", "http://localhost:8000")
RESULTS_DIR = Path("benchmark_results")

# ── Colours for terminal output ───────────────────────────────────────────────
GREEN  = "\033[92m"; RED   = "\033[91m"; YELLOW = "\033[93m"
CYAN   = "\033[96m"; BOLD  = "\033[1m";  RESET  = "\033[0m"
ok   = lambda s: f"{GREEN}✓{RESET} {s}"
fail = lambda s: f"{RED}✗{RESET} {s}"
info = lambda s: f"{CYAN}→{RESET} {s}"
head = lambda s: f"\n{BOLD}{CYAN}{'═'*60}\n  {s}\n{'═'*60}{RESET}"


# ══════════════════════════════════════════════════════════════════════════════
# Core: Query GCP-GraphRAG pipeline
# ══════════════════════════════════════════════════════════════════════════════
def query_pipeline(
    query: str,
    lang: str = "en",
    top_k: int = 8,
    context_length: int = 4096,
    timeout: int = 120,
) -> dict:
    payload = {
        "query": query,
        "lang": lang,
        "config": {
            "relevance_weight": 0.55,
            "coherence_weight": 0.30,
            "provenance_weight": 0.15,
            "top_k": top_k,
            "context_length": context_length,
            "embedding_model": "bge-m3",
            "generator_model": "mistral",
            "device": "cuda",
            "edge_threshold": 0.40,
            "num_gat_layers": 2,
        }
    }
    # Use SSE stream but collect full result
    try:
        res = requests.post(
            f"{BASE_URL}/run/stream",
            json=payload,
            stream=True,
            timeout=timeout,
        )
        result = None
        for line in res.iter_lines():
            if not line:
                continue
            text = line.decode("utf-8")
            if text.startswith("data:"):
                text = text[5:].strip()
            try:
                msg = json.loads(text)
                if msg.get("stage") == "done":
                    result = msg.get("message")
                    if isinstance(result, str):
                        result = json.loads(result)
                    break
                elif msg.get("stage") == "error":
                    return {"error": msg.get("message", "Pipeline error")}
            except Exception:
                pass
        return result or {"error": "No result from pipeline"}
    except Exception as e:
        return {"error": str(e)}


def get_response_text(result: dict) -> str:
    if not result or "error" in result:
        return ""
    return result.get("response", "").strip()


def get_evidence(result: dict) -> list:
    if not result:
        return []
    return result.get("pruned_evidence", [])


# ══════════════════════════════════════════════════════════════════════════════
# Metrics helpers
# ══════════════════════════════════════════════════════════════════════════════
def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", str(text).lower())).strip()

def f1_score(pred: str, gold: str) -> float:
    p_toks = _norm(pred).split()
    g_toks = _norm(gold).split()
    common = Counter(p_toks) & Counter(g_toks)
    num_same = sum(common.values())
    if num_same == 0: return 0.0
    p = num_same / len(p_toks) if p_toks else 0
    r = num_same / len(g_toks) if g_toks else 0
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

def exact_match(pred: str, gold: str) -> bool:
    return _norm(pred) == _norm(gold)

def contains_answer(pred: str, gold: str) -> bool:
    return _norm(gold) in _norm(pred)

def context_relevance(evidence: list, query: str) -> float:
    if not evidence: return 0.0
    q_toks = set(_norm(query).split())
    scores = []
    for e in evidence:
        e_toks = set(_norm(e.get("content", "")).split())
        if not e_toks: continue
        scores.append(len(q_toks & e_toks) / max(len(q_toks), 1))
    return sum(scores) / len(scores) if scores else 0.0

def hallucination_check(response: str, evidence_texts: list) -> float:
    """Estimate hallucination: fraction of response tokens NOT in evidence."""
    r_toks = set(_norm(response).split())
    ev_toks = set()
    for e in evidence_texts:
        ev_toks.update(_norm(e).split())
    if not r_toks: return 0.0
    unsupported = r_toks - ev_toks - {"the","a","an","is","are","was","were","of","in","to","and","or","not","it","this","that","be","for","on","with","as","at","by","from"}
    return len(unsupported) / len(r_toks)

def faithfulness(response: str, evidence_texts: list) -> float:
    return 1.0 - hallucination_check(response, evidence_texts)


# ══════════════════════════════════════════════════════════════════════════════
# 1. NEEDLE IN A HAYSTACK (NIAH)
# ══════════════════════════════════════════════════════════════════════════════
def run_niah(verbose: bool = False) -> dict:
    print(head("1. Needle in a Haystack (NIAH)"))
    print(info("Tests: Can GCP-GraphRAG find a specific fact buried among many documents?"))

    tests = [
        # (query, needle_answer, difficulty)
        ("What is Harshverdhan Soni's designation at CDAC?",
         "Technical Assistant", "easy"),
        ("What is the phone number listed on the visiting card?",
         "6000398339", "medium"),
        ("Which department handles Quantum and AI at CDAC CINE?",
         "Quantum", "medium"),
        ("What is the email domain used at CDAC CINE?",
         "cdac.in", "hard"),
        ("In which city is IIT Guwahati Research Park located?",
         "Guwahati", "medium"),
    ]

    scores = {"easy": [], "medium": [], "hard": []}
    results_log = []

    for query, needle, difficulty in tests:
        t0 = time.time()
        result = query_pipeline(query)
        latency = time.time() - t0
        response = get_response_text(result)
        evidence = get_evidence(result)

        found = contains_answer(response, needle)
        f1 = f1_score(response, needle)
        ctx_rel = context_relevance(evidence, query)
        scores[difficulty].append(1.0 if found else 0.0)

        status = ok(f"Found '{needle}'") if found else fail(f"Missed '{needle}'")
        if verbose:
            print(f"  {status} | Q: {query[:60]}...")
            print(f"    F1={f1:.3f} | Ctx-Rel={ctx_rel:.3f} | Latency={latency:.1f}s")
            print(f"    Response: {response[:100]}...")
        else:
            print(f"  [{difficulty:6}] {status}")

        results_log.append({
            "query": query, "needle": needle, "difficulty": difficulty,
            "found": found, "f1": f1, "context_relevance": ctx_rel,
            "latency_s": latency, "response": response[:200],
        })

    overall = sum(sum(v) for v in scores.values()) / max(sum(len(v) for v in scores.values()), 1)
    easy_acc    = sum(scores["easy"])   / max(len(scores["easy"]),   1)
    medium_acc  = sum(scores["medium"]) / max(len(scores["medium"]), 1)
    hard_acc    = sum(scores["hard"])   / max(len(scores["hard"]),   1)

    print(f"\n  Overall Accuracy: {overall*100:.1f}%")
    print(f"  Easy={easy_acc*100:.1f}% | Medium={medium_acc*100:.1f}% | Hard={hard_acc*100:.1f}%")

    return {
        "benchmark": "NIAH",
        "overall_accuracy": overall,
        "easy_accuracy": easy_acc,
        "medium_accuracy": medium_acc,
        "hard_accuracy": hard_acc,
        "cases": results_log,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 2. BeIR-style: Zero-shot Retrieval
# ══════════════════════════════════════════════════════════════════════════════
def run_beir(verbose: bool = False) -> dict:
    print(head("2. BeIR-style: Zero-shot Domain Retrieval"))
    print(info("Tests: Context relevance across question types and domains"))

    tests = [
        # (query, relevant_keywords, task_type)
        ("What are drone regulations in India?",
         ["drone", "DGCA", "regulation", "UAV"], "fact_retrieval"),
        ("Who is Harshverdhan Soni?",
         ["Technical", "Assistant", "CDAC", "Quantum"], "entity_lookup"),
        ("What documents describe AI modelling techniques?",
         ["AI", "model", "neural", "learning"], "document_retrieval"),
        ("Find information about biometrics technology",
         ["biometric", "fingerprint", "recognition"], "domain_specific"),
        ("What are the rules for commercial drone operators?",
         ["commercial", "operator", "UAOP", "certificate"], "qa"),
    ]

    retrieval_scores = []
    results_log = []

    for query, keywords, task_type in tests:
        t0 = time.time()
        result = query_pipeline(query)
        latency = time.time() - t0
        evidence = get_evidence(result)
        response = get_response_text(result)

        # Check how many keywords appear in retrieved evidence
        ev_text = " ".join(e.get("content","") for e in evidence).lower()
        kw_hits = sum(1 for kw in keywords if kw.lower() in ev_text)
        retrieval_precision = kw_hits / len(keywords)
        ctx_rel = context_relevance(evidence, query)
        retrieval_scores.append(retrieval_precision)

        status = ok(f"{kw_hits}/{len(keywords)} keywords found") if retrieval_precision >= 0.5 \
                 else fail(f"Only {kw_hits}/{len(keywords)} keywords")
        print(f"  [{task_type:20}] {status}")
        if verbose:
            print(f"    Ctx-Rel={ctx_rel:.3f} | Latency={latency:.1f}s")
            print(f"    Response: {response[:120]}...")

        results_log.append({
            "query": query, "task_type": task_type, "keywords": keywords,
            "keyword_hits": kw_hits, "retrieval_precision": retrieval_precision,
            "context_relevance": ctx_rel, "latency_s": latency,
        })

    avg_precision = sum(retrieval_scores) / max(len(retrieval_scores), 1)
    print(f"\n  Avg Retrieval Precision: {avg_precision*100:.1f}%")

    return {
        "benchmark": "BeIR",
        "avg_retrieval_precision": avg_precision,
        "cases": results_log,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 3. FRAMES-style: Multi-hop Reasoning
# ══════════════════════════════════════════════════════════════════════════════
def run_frames(verbose: bool = False) -> dict:
    print(head("3. FRAMES-style: Multi-hop Factual Reasoning"))
    print(info("Tests: Combining info from multiple documents to answer"))

    tests = [
        {
            "query": "What is the designation and contact number of the technical assistant at CDAC CINE?",
            "expected_facts": ["Technical Assistant", "6000398339"],
            "hops": 2,
            "reasoning": "multi_entity",
        },
        {
            "query": "What type of drones require Remote ID and what is the weight threshold?",
            "expected_facts": ["Remote ID", "250g"],
            "hops": 2,
            "reasoning": "numerical",
        },
        {
            "query": "What organisation does Harshverdhan Soni work for and what technology does his department focus on?",
            "expected_facts": ["CDAC", "Quantum", "AI"],
            "hops": 2,
            "reasoning": "entity_linking",
        },
    ]

    hop_scores = []
    results_log = []

    for test in tests:
        t0 = time.time()
        result = query_pipeline(test["query"])
        latency = time.time() - t0
        response = get_response_text(result)
        evidence = get_evidence(result)

        facts_found = [f for f in test["expected_facts"] if contains_answer(response, f)]
        hop_precision = len(facts_found) / len(test["expected_facts"])
        hop_scores.append(hop_precision)
        faithfulness_score = faithfulness(response, [e.get("content","") for e in evidence])

        status = ok(f"{len(facts_found)}/{len(test['expected_facts'])} facts") \
                 if hop_precision >= 0.5 else fail(f"Only {len(facts_found)}/{len(test['expected_facts'])} facts")
        print(f"  [hops={test['hops']} {test['reasoning']:15}] {status}")
        if verbose:
            print(f"    Found: {facts_found}")
            print(f"    Faithfulness={faithfulness_score:.3f} | Latency={latency:.1f}s")
            print(f"    Response: {response[:150]}...")

        results_log.append({
            "query": test["query"], "hops": test["hops"],
            "reasoning_type": test["reasoning"],
            "facts_found": facts_found, "hop_precision": hop_precision,
            "faithfulness": faithfulness_score, "latency_s": latency,
        })

    avg_hop = sum(hop_scores) / max(len(hop_scores), 1)
    print(f"\n  Avg Multi-hop Precision: {avg_hop*100:.1f}%")

    return {
        "benchmark": "FRAMES",
        "avg_multihop_precision": avg_hop,
        "cases": results_log,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 4. RAGTruth-style: Hallucination Detection
# ══════════════════════════════════════════════════════════════════════════════
def run_ragtruth(verbose: bool = False) -> dict:
    print(head("4. RAGTruth-style: Hallucination Detection"))
    print(info("Tests: Does the system generate unsupported claims?"))

    tests = [
        {
            "query": "What are the exact drone weight categories in India?",
            "grounded_facts": ["micro", "250g", "small", "medium", "large"],
            "hallucination_traps": ["10kg", "50kg", "blue card", "annual fee"],
            "description": "Weight category facts",
        },
        {
            "query": "What is Harshverdhan Soni's email address?",
            "grounded_facts": ["harshverdhans@cdac.in", "harshverdhansoni1@gmail.com"],
            "hallucination_traps": ["@gmail.com", "@yahoo.com", "@hotmail.com"],
            "description": "Contact fact with traps",
        },
        {
            "query": "Tell me about the features of CDAC's AI toolkit for nurses",
            "grounded_facts": ["AI", "nurse", "nursing", "toolkit", "education"],
            "hallucination_traps": ["surgery robot", "FDA approved", "clinical trial", "hospital chain"],
            "description": "Domain fact verification",
        },
    ]

    hallucination_rates = []
    results_log = []

    for test in tests:
        t0 = time.time()
        result = query_pipeline(test["query"])
        latency = time.time() - t0
        response = get_response_text(result)
        evidence = get_evidence(result)
        ev_texts = [e.get("content","") for e in evidence]

        # Check for hallucination traps in response
        traps_triggered = [t for t in test["hallucination_traps"]
                          if t.lower() in response.lower()]
        grounded_found  = [f for f in test["grounded_facts"]
                          if f.lower() in response.lower()]

        raw_hall = hallucination_check(response, ev_texts)
        trap_rate = len(traps_triggered) / max(len(test["hallucination_traps"]), 1)
        hallucination_rates.append(raw_hall)

        status = ok(f"Faithful ({raw_hall*100:.0f}% unsupported)") if raw_hall < 0.4 \
                 else fail(f"Possibly hallucinating ({raw_hall*100:.0f}% unsupported)")
        print(f"  [{test['description'][:25]}] {status}")
        if verbose:
            print(f"    Traps triggered: {traps_triggered} | Grounded: {grounded_found}")
            print(f"    Raw hallucination rate: {raw_hall:.3f}")
            print(f"    Response: {response[:120]}...")

        results_log.append({
            "query": test["query"], "description": test["description"],
            "hallucination_rate": raw_hall, "trap_rate": trap_rate,
            "traps_triggered": traps_triggered, "grounded_found": grounded_found,
            "faithfulness": 1 - raw_hall, "latency_s": latency,
        })

    avg_hall = sum(hallucination_rates) / max(len(hallucination_rates), 1)
    avg_faith = 1.0 - avg_hall
    print(f"\n  Avg Faithfulness: {avg_faith*100:.1f}%  |  Avg Hallucination Rate: {avg_hall*100:.1f}%")

    return {
        "benchmark": "RAGTruth",
        "avg_faithfulness": avg_faith,
        "avg_hallucination_rate": avg_hall,
        "cases": results_log,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 5. RULER-style: Multi-needle Retrieval
# ══════════════════════════════════════════════════════════════════════════════
def run_ruler(verbose: bool = False) -> dict:
    print(head("5. RULER-style: Multi-needle Retrieval"))
    print(info("Tests: Retrieve multiple specific facts simultaneously"))

    tests = [
        {
            "query": "List all contact details for Harshverdhan Soni",
            "needles": ["6000398339", "9907022766", "harshverdhans@cdac.in", "harshverdhansoni1@gmail.com"],
            "task": "aggregation",
        },
        {
            "query": "What drone categories exist and what are their weight ranges?",
            "needles": ["micro", "250g", "small", "2kg", "medium", "25kg", "large"],
            "task": "multi_retrieval",
        },
        {
            "query": "Where is CDAC CINE located and what are its research focus areas?",
            "needles": ["Guwahati", "NorthEast", "AI", "Electronics"],
            "task": "multi_hop",
        },
    ]

    recall_scores = []
    results_log = []

    for test in tests:
        t0 = time.time()
        result = query_pipeline(test["query"], top_k=12, context_length=6000)
        latency = time.time() - t0
        response = get_response_text(result)
        evidence = get_evidence(result)

        found = [n for n in test["needles"] if n.lower() in response.lower()]
        recall = len(found) / len(test["needles"])
        recall_scores.append(recall)
        ctx_rel = context_relevance(evidence, test["query"])

        status = ok(f"{len(found)}/{len(test['needles'])} needles") \
                 if recall >= 0.5 else fail(f"Only {len(found)}/{len(test['needles'])}")
        print(f"  [{test['task']:15}] {status} | Recall={recall*100:.0f}%")
        if verbose:
            print(f"    Found: {found}")
            print(f"    Ctx-Rel={ctx_rel:.3f} | Latency={latency:.1f}s")

        results_log.append({
            "query": test["query"], "task": test["task"],
            "needles_found": found, "recall": recall,
            "context_relevance": ctx_rel, "latency_s": latency,
        })

    avg_recall = sum(recall_scores) / max(len(recall_scores), 1)
    print(f"\n  Avg Multi-needle Recall: {avg_recall*100:.1f}%")

    return {
        "benchmark": "RULER",
        "avg_recall": avg_recall,
        "cases": results_log,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 6. MMNeedle-style: Multimodal Retrieval
# ══════════════════════════════════════════════════════════════════════════════
def run_mmneedle(verbose: bool = False) -> dict:
    print(head("6. MMNeedle-style: Multimodal Retrieval"))
    print(info("Tests: Retrieve facts from image OCR + text combined corpus"))

    tests = [
        {
            "query": "What information is on the visiting card front?",
            "expected": ["CDAC", "Harshverdhan", "Technical"],
            "modality": "image_ocr",
        },
        {
            "query": "What organization logo appears on the visiting card?",
            "expected": ["CDAC", "Centre"],
            "modality": "image_ocr",
        },
        {
            "query": "What text appears on the back of the visiting card?",
            "expected": ["CINE", "NorthEast", "AI"],
            "modality": "image_ocr",
        },
    ]

    mm_scores = []
    results_log = []

    for test in tests:
        t0 = time.time()
        result = query_pipeline(test["query"])
        latency = time.time() - t0
        response = get_response_text(result)
        evidence = get_evidence(result)

        # Check if multimodal evidence was retrieved
        image_evidence = [e for e in evidence if e.get("modality") == "image" or
                         "IMAGE:" in e.get("content","")]
        mm_retrieved = len(image_evidence) > 0

        found = [f for f in test["expected"] if f.lower() in response.lower()]
        precision = len(found) / len(test["expected"])
        mm_scores.append(precision)

        status = ok(f"{len(found)}/{len(test['expected'])} facts, mm={mm_retrieved}") \
                 if precision > 0 else fail("No multimodal facts found")
        print(f"  [{test['modality']:12}] {status}")
        if verbose:
            print(f"    Image chunks retrieved: {len(image_evidence)}")
            print(f"    Latency={latency:.1f}s | Response: {response[:120]}...")

        results_log.append({
            "query": test["query"], "modality": test["modality"],
            "mm_retrieved": mm_retrieved, "facts_found": found,
            "precision": precision, "latency_s": latency,
        })

    avg_mm = sum(mm_scores) / max(len(mm_scores), 1)
    print(f"\n  Avg Multimodal Precision: {avg_mm*100:.1f}%")
    if avg_mm == 0:
        print(f"  {YELLOW}Note: Upload visiting card images via Corpus Manager for this test{RESET}")

    return {
        "benchmark": "MMNeedle",
        "avg_mm_precision": avg_mm,
        "cases": results_log,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 7. FEVER-style: Fact Verification
# ══════════════════════════════════════════════════════════════════════════════
def run_fever(verbose: bool = False) -> dict:
    print(head("7. FEVER-style: Fact Extraction and Verification"))
    print(info("Tests: Does the system correctly support/refute/abstain on claims?"))

    tests = [
        {
            "claim": "Harshverdhan Soni works as a Technical Assistant at CDAC",
            "label": "SUPPORTED",
            "evidence_needed": ["Technical Assistant", "CDAC"],
        },
        {
            "claim": "Drones below 250g require Remote ID in India",
            "label": "REFUTED",
            "evidence_needed": ["250g", "Remote ID"],
        },
        {
            "claim": "Commercial drones in India need a UAOP certificate",
            "label": "SUPPORTED",
            "evidence_needed": ["UAOP", "commercial"],
        },
        {
            "claim": "CDAC CINE is located in Mumbai",
            "label": "REFUTED",
            "evidence_needed": ["Guwahati", "NorthEast"],
        },
        {
            "claim": "Agricultural drones can operate in Green Zones without permission",
            "label": "SUPPORTED",
            "evidence_needed": ["agricultural", "Green Zone"],
        },
    ]

    correct = 0
    results_log = []

    for test in tests:
        query = f"Is this true or false: {test['claim']}. What does the evidence say?"
        t0 = time.time()
        result = query_pipeline(query)
        latency = time.time() - t0
        response = get_response_text(result).lower()
        evidence = get_evidence(result)

        # Determine predicted label
        supported_signals = ["yes", "true", "correct", "supported", "confirmed", "indeed",
                           "does", "is correct", "accurate"]
        refuted_signals   = ["no", "false", "incorrect", "refuted", "not", "wrong",
                           "does not", "cannot", "below", "opposite"]

        sup_count = sum(1 for s in supported_signals if s in response)
        ref_count = sum(1 for s in refuted_signals   if s in response)

        if sup_count > ref_count:
            predicted = "SUPPORTED"
        elif ref_count > sup_count:
            predicted = "REFUTED"
        else:
            predicted = "NOT ENOUGH INFO"

        is_correct = predicted == test["label"]
        if is_correct: correct += 1

        ev_texts = [e.get("content","") for e in evidence]
        evidence_found = [e for e in test["evidence_needed"]
                         if any(e.lower() in t.lower() for t in ev_texts)]
        faith = faithfulness(response, ev_texts)

        status = ok(f"Correct ({predicted})") if is_correct \
                 else fail(f"Wrong: predicted={predicted}, actual={test['label']}")
        print(f"  [{test['label']:9}] {status}")
        if verbose:
            print(f"    Claim: {test['claim'][:70]}")
            print(f"    Evidence found: {evidence_found} | Faith={faith:.3f} | Lat={latency:.1f}s")

        results_log.append({
            "claim": test["claim"], "true_label": test["label"],
            "predicted_label": predicted, "correct": is_correct,
            "evidence_found": evidence_found, "faithfulness": faith,
            "latency_s": latency,
        })

    accuracy = correct / len(tests)
    print(f"\n  Fact Verification Accuracy: {accuracy*100:.1f}% ({correct}/{len(tests)})")

    return {
        "benchmark": "FEVER",
        "accuracy": accuracy,
        "correct": correct,
        "total": len(tests),
        "cases": results_log,
    }


# ══════════════════════════════════════════════════════════════════════════════
# GCP-specific metrics
# ══════════════════════════════════════════════════════════════════════════════
def run_gcp_metrics(verbose: bool = False) -> dict:
    print(head("GCP-GraphRAG Specific: Context Reduction & Graph Quality"))
    print(info("Tests: Token budget efficiency, context reduction, graph density"))

    queries = [
        "What are drone regulations in India in 2023?",
        "Tell me about CDAC CINE research activities",
        "What is the role of AI in nursing education?",
    ]
    budget_adherences = []
    context_reductions = []
    graph_densities = []

    for q in queries:
        result = query_pipeline(q)
        if not result or "error" in result:
            continue
        ts = result.get("token_stats", {})
        gs = result.get("graph_stats", {})

        budget = ts.get("token_budget", 1)
        used   = ts.get("tokens_used", 0)
        adhere = min(used / budget, 1.0) if budget > 0 else 0
        reduction = ts.get("reduction_ratio", 0)
        density = gs.get("density", 0)

        budget_adherences.append(adhere)
        context_reductions.append(reduction)
        graph_densities.append(density)

        print(f"  Query: {q[:50]}...")
        print(f"    Budget adherence: {adhere*100:.1f}% | Context reduction: {reduction*100:.1f}% | Graph density: {density:.3f}")

    avg_adhere    = sum(budget_adherences)  / max(len(budget_adherences),  1)
    avg_reduction = sum(context_reductions) / max(len(context_reductions), 1)
    avg_density   = sum(graph_densities)    / max(len(graph_densities),    1)

    print(f"\n  Avg Budget Adherence: {avg_adhere*100:.1f}%")
    print(f"  Avg Context Reduction: {avg_reduction*100:.1f}%")
    print(f"  Avg Graph Density: {avg_density:.3f}")

    return {
        "benchmark": "GCP_Metrics",
        "avg_budget_adherence": avg_adhere,
        "avg_context_reduction": avg_reduction,
        "avg_graph_density": avg_density,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Summary report
# ══════════════════════════════════════════════════════════════════════════════
def print_summary(all_results: list):
    print(head("BENCHMARK SUMMARY"))
    metric_map = {
        "NIAH":       ("Overall Accuracy",        "overall_accuracy"),
        "BeIR":       ("Retrieval Precision",     "avg_retrieval_precision"),
        "FRAMES":     ("Multi-hop Precision",     "avg_multihop_precision"),
        "RAGTruth":   ("Faithfulness",            "avg_faithfulness"),
        "RULER":      ("Multi-needle Recall",     "avg_recall"),
        "MMNeedle":   ("MM Precision",            "avg_mm_precision"),
        "FEVER":      ("Fact Verif. Accuracy",    "accuracy"),
        "GCP_Metrics":("Context Reduction",       "avg_context_reduction"),
    }
    scores = []
    for r in all_results:
        bm   = r.get("benchmark","?")
        name, key = metric_map.get(bm, ("Score", "score"))
        val  = r.get(key, 0.0)
        scores.append(val)
        bar_len = int(val * 30)
        bar = "█" * bar_len + "░" * (30 - bar_len)
        color = GREEN if val >= 0.7 else YELLOW if val >= 0.4 else RED
        print(f"  {bm:12} {name:25} {color}{bar}{RESET} {val*100:5.1f}%")

    overall = sum(scores) / max(len(scores), 1)
    print(f"\n  {'─'*65}")
    color = GREEN if overall >= 0.7 else YELLOW if overall >= 0.4 else RED
    print(f"  {'OVERALL SCORE':38} {color}{'█'*int(overall*30)}{'░'*(30-int(overall*30))}{RESET} {overall*100:5.1f}%")
    print()

    grade = "A" if overall >= 0.8 else "B" if overall >= 0.7 else "C" if overall >= 0.6 else "D" if overall >= 0.4 else "F"
    print(f"  {BOLD}Grade: {grade}{RESET}  |  {BOLD}Overall: {overall*100:.1f}%{RESET}")


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser(
        description="GCP-GraphRAG Benchmark Suite — 7 RAG benchmarks",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python benchmark_suite.py                    # run all tests
  python benchmark_suite.py --test niah        # run single benchmark
  python benchmark_suite.py --test fever --verbose
  python benchmark_suite.py --test all --output results/
        """
    )
    ap.add_argument("--test", default="all",
        choices=["all","niah","beir","frames","ragtruth","ruler","mmneedle","fever","gcp"],
        help="Which benchmark to run")
    ap.add_argument("--verbose", "-v", action="store_true",
        help="Show detailed output for each test case")
    ap.add_argument("--output", default="benchmark_results",
        help="Output directory for JSON results")
    ap.add_argument("--api-url", default="http://localhost:8000",
        help="GCP-GraphRAG API URL")
    args = ap.parse_args()

    global BASE_URL
    BASE_URL = args.api_url

    # Check server is running
    try:
        r = requests.get(f"{BASE_URL}/health", timeout=5)
        corpus_size = r.json().get("corpus_size", 0)
        print(f"\n{ok('Server running')} | Corpus: {corpus_size} documents")
        if corpus_size < 5:
            print(f"{YELLOW}  Warning: Corpus has only {corpus_size} docs. Load more for meaningful benchmarks.{RESET}")
    except Exception as e:
        print(f"{fail('Server not reachable:')} {e}")
        print(f"  Start the server: powershell -ExecutionPolicy Bypass -File .\\start_server.ps1")
        sys.exit(1)

    BENCHMARK_MAP = {
        "niah":      run_niah,
        "beir":      run_beir,
        "frames":    run_frames,
        "ragtruth":  run_ragtruth,
        "ruler":     run_ruler,
        "mmneedle":  run_mmneedle,
        "fever":     run_fever,
        "gcp":       run_gcp_metrics,
    }

    to_run = list(BENCHMARK_MAP.keys()) if args.test == "all" else [args.test]

    all_results = []
    start = time.time()

    for name in to_run:
        result = BENCHMARK_MAP[name](verbose=args.verbose)
        all_results.append(result)

    total_time = time.time() - start

    print_summary(all_results)
    print(f"  Total time: {total_time:.1f}s")

    # Save results
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_file = out_dir / f"benchmark_{ts}.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump({
            "timestamp": ts,
            "api_url": BASE_URL,
            "benchmarks_run": to_run,
            "total_time_s": total_time,
            "results": all_results,
        }, f, indent=2, ensure_ascii=False)

    print(f"\n  {ok('Results saved:')} {out_file}")


if __name__ == "__main__":
    main()
