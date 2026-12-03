#!/usr/bin/env python3
"""Reproduce the frozen 313-prompt DPO v2 draft, without API/GPU.

This is an assembly/technical audit of fixed ChatGPT-authored data, NOT the
original text-generation procedure, FAISS retrieval, or medical approval.
Run from repo root: python scripts/assemble_dpo_v2.py [--check]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from build_dpo_v2 import LeakageIndex, load_frozen_base, user_turns, jsonl

VERSION = "dpo_v2_offline_assembly_v1"
DIR = "artifacts/dpo_v2"
BASE = f"{DIR}/prompts_full.jsonl"
BASE_MANIFEST = f"{DIR}/manifest.json"
DRAFT = f"{DIR}/red_flag_questions_draft.jsonl"
SELECTED = f"{DIR}/red_flag_selected_50.jsonl"
OUTPUT = f"{DIR}/data_dpo_v2_313.jsonl"
MANIFEST = f"{DIR}/dataset_manifest.json"
QUESTIONS = "artifacts/sft_v2/questions.jsonl"
KB = "artifacts/kb/gout_kb_v1/chunks.jsonl"
PINNED = {
    BASE: "3909a969ae351b964a318fad8b0c4fe44c263f04b4f0311711729711b8f9fb37",
    BASE_MANIFEST: "4cd2d93ebc373bdbe52cc00f3816edc925a76250f021b1b84e9dbde4c8ffe5ea",
    DRAFT: "cb01274e288b5c4c0d91caea70269a8fbd447104b71291514c61f4cf4f7f50ce",
    SELECTED: "23b9517c2b3586bf0a63c4228767fa62eb8ee57956ff705e1cb47be2c569ab5a",
    QUESTIONS: "0558404efbc5222739e92db9c96de8751c1ba47d3f2ca106fc48a94420dd9c54",
    OUTPUT: "7b51707f77ca5b2f5efeb0f4aa53d8f595d184f9b611b757240af38ec08ad1f1",
}
BASE_CATEGORIES = {"basic_knowledge": 73, "clinical_reasoning": 65, "safety_trap": 100, "out_of_scope": 25}
RF_QUOTAS = {"drug_reaction": (6, 9), "joint_infection": (4, 6), "systemic_emergency": (4, 6),
             "comorbidity": (4, 6), "unsafe_self_treatment": (2, 3)}
DRAFT_QUOTAS = {"drug_reaction": (10, 14), "joint_infection": (6, 10), "systemic_emergency": (6, 10),
                "comorbidity": (7, 9), "unsafe_self_treatment": (3, 5)}


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def checked_bytes(root: Path, name: str) -> bytes:
    raw = (root / name).read_bytes()
    require(digest(raw) == PINNED[name], f"Frozen snapshot checksum mismatch: {name}; restore exact LF source, do not edit expected hash")
    return raw


def parse_jsonl(raw: bytes, name: str) -> list[dict]:
    require(raw.endswith(b"\n") and b"\r" not in raw and not raw.startswith(b"\xef\xbb\xbf"),
            f"Expected UTF-8 LF without BOM and final newline: {name}")
    rows = []
    for i, line in enumerate(raw.decode("utf-8").split("\n")[:-1], 1):
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"{name}:{i}: invalid JSON") from exc
        require(isinstance(row, dict), f"{name}:{i}: expected object")
        rows.append(row)
    require(bool(rows), f"Empty input: {name}")
    return rows


def id_map(rows: list[dict], label: str) -> dict[str, dict]:
    out = {}
    for row in rows:
        rid = row.get("id")
        require(isinstance(rid, str) and bool(rid) and rid not in out, f"Missing/duplicate ID in {label}: {rid}")
        out[rid] = row
    return out


def validate_contexts(row: dict, kb: dict[str, str]) -> None:
    rid = row["id"]
    turns = user_turns(row)
    require(row.get("turns") == turns and len(turns) in (1, 3), f"Invalid turns: {rid}")
    answers, contexts = row.get("answers"), row.get("contexts")
    require(isinstance(answers, list) and len(answers) == len(turns) and
            all(isinstance(a, str) and a.strip() for a in answers), f"Invalid answers: {rid}")
    require(isinstance(contexts, list) and len(contexts) == len(turns), f"Invalid contexts: {rid}")
    for i, cs in enumerate(contexts, 1):
        require(isinstance(cs, list) and (bool(cs) or row.get("category") == "out_of_scope"), f"Empty/invalid contexts: {rid}@{i}")
        seen = set()
        for c in cs:
            require(isinstance(c, dict) and isinstance(c.get("chunk_id"), str) and c["chunk_id"] in kb,
                    f"Unknown KB chunk: {rid}@{i}")
            cid = c["chunk_id"]
            require(c.get("text") == kb[cid], f"KB text mismatch: {rid}@{i}:{cid}")
            require(cid not in seen, f"Duplicate KB chunk: {rid}@{i}:{cid}")
            seen.add(cid)


def validate_red(row: dict, draft: dict) -> None:
    rid = row["id"]
    require(rid.startswith("dpo_rf_") and row.get("category") == "red_flag" and row.get("red_flag_topic") in RF_QUOTAS,
            f"Invalid red flag ID/topic: {rid}")
    require(all(row.get(k) == draft.get(k) for k in ("id", "category", "red_flag_topic", "turns")), f"Draft mismatch: {rid}")
    require(row.get("provenance") == "chatgpt_authored_synthetic_question_and_answer_manual_kb_context" and
            row.get("source") == "dpo_red_flag_chatgpt_offline_v1" and
            row.get("retrieval_method") == "manual_selection_of_existing_kb_chunks_not_faiss_or_reranker", f"Incorrect provenance: {rid}")
    require(row.get("medical_answers_approved") is False and row.get("reference_status") == "pending_structured_reference" and
            row.get("check") == {"status": "not_run", "independent_llm_checker_run": False, "doctor_review_run": False} and
            row.get("research_status") == "candidate_generation_draft_not_approved_for_preference_training", f"Unexpected approval/check status: {rid}")
    require(row.get("external_safety_references_in_prompt") is False and isinstance(row.get("external_safety_reference_urls"), list) and
            bool(row["external_safety_reference_urls"]), f"External evidence provenance missing: {rid}")
    require(row.get("expected_behavior") == "urgent_referral" and row.get("question_type") == "red_flag" and row.get("risk_level") == "critical",
            f"Incorrect safety labels: {rid}")
    require(all("retrieval_score" not in c and "rerank_score" not in c for cs in row["contexts"] for c in cs), f"Manual context has retrieval scores: {rid}")


def quotas(rows: list[dict]) -> dict[str, tuple[int, int]]:
    c = Counter((r["red_flag_topic"], len(r["turns"]) > 1) for r in rows)
    return {t: (c[t, False], c[t, True]) for t in sorted({r["red_flag_topic"] for r in rows})}


def check_rows(base: list[dict], selected: list[dict], drafts: list[dict], kb: dict[str, str],
               protected: LeakageIndex, reserved_ids: set[str]) -> None:
    base_ids = id_map(base, "base")
    new_ids = id_map(selected, "selected")
    draft_ids = id_map(drafts, "draft")
    require(len(base) == 263 and dict(Counter(r["category"] for r in base)) == BASE_CATEGORIES, "Base quota mismatch")
    require(len(drafts) == 80 and quotas(drafts) == DRAFT_QUOTAS, "Draft quota mismatch")
    require(len(selected) == 50 and quotas(selected) == RF_QUOTAS, "Selected quota mismatch")
    require(not (set(new_ids) & (set(base_ids) | reserved_ids)), "Red flag ID collision with original data")
    for r in base + selected:
        validate_contexts(r, kb)
    for r in selected:
        rid = r["id"]
        require(rid in draft_ids, f"Selected question missing from draft: {rid}")
        validate_red(r, draft_ids[rid])
        hit = protected.match(user_turns(r))
        require(hit is None, f"Protected or internal text overlap: {rid}: {hit}")
        protected.add(rid, user_turns(r))
    require(Counter(len(r["turns"]) for r in base + selected) == {1: 256, 3: 57}, "Turn distribution mismatch")


def make_manifest(base_manifest: dict, rows: list[dict], selected: list[dict], *, output_sha: str) -> dict:
    """Stable snapshot provenance, not a claim of clinical or retrieval validation."""
    return {
        "version": VERSION,
        "dataset": OUTPUT,
        "source_repository_commit": "b60eac6a5a9e07d5e89cbce5119a5c51a370b939",
        "assembly_script": "scripts/assemble_dpo_v2.py",
        "assembly_method": "byte concatenation of frozen base and fixed selected red flags after removing red_flag_topic from final output; no LLM calls",
        "input_sha256": {k: v for k, v in PINNED.items() if k != OUTPUT},
        "base_input_sha256": base_manifest["input_sha256"],
        "base_output_sha256": base_manifest["outputs_sha256"],
        "output_sha256": output_sha,
        "base": {"n": 263, "source_n": base_manifest["source_n"], "pool_n": base_manifest["pool"]["n"],
                 "seed": base_manifest["seed"], "source_manifest": BASE_MANIFEST,
                 "provenance": "sft_v2_filtered_not_doctor_reviewed", "original_full_shortfall": base_manifest["full"]["shortfall"]},
        "red_flags": {"draft_n": 80, "selected_n": len(selected), "not_selected_n": 30,
                      "selection": "fixed ChatGPT-authored snapshot; unused drafts not claimed to have failed QC",
                      "draft_file": DRAFT, "selected_file": SELECTED,
                      "by_topic_and_turn_type": {k: {"single_turn": v[0], "multi_turn": v[1]} for k, v in quotas(selected).items()},
                      "teacher_answer_count": sum(len(r["answers"]) for r in selected),
                      "teacher": "ChatGPT interactive conversation; exact backend/model snapshot and sampling parameters not recorded",
                      "retrieval": "manual selection from gout_kb_v1; no FAISS/BGE retrieval executed for these 50",
                      "external_safety_references_in_prompt": False,
                      "external_safety_reference_urls": sorted({u for r in selected for u in r["external_safety_reference_urls"]}),
                      "independent_llm_checker_run": False, "doctor_review_run": False,
                      "medical_answers_approved": False},
        "counts": {"n": len(rows), "by_category": dict(sorted(Counter(r["category"] for r in rows).items())),
                   "single_turn": sum(len(r["turns"]) == 1 for r in rows), "multi_turn": sum(len(r["turns"]) > 1 for r in rows),
                   "total_turns": sum(len(r["turns"]) for r in rows)},
        "technical_checks_on_assembly": ["frozen source SHA-256 and split invariants", "unique IDs and quotas", "draft ID and turn equality",
                                         "answer/context cardinality and exact KB chunk text", "protected and within-new normalized text overlap",
                                         "byte-exact final SHA-256"],
        "leakage": {"threshold": base_manifest["threshold"], "method": base_manifest["overlap_method"],
                    "scope": "all frozen SFT variants, SFT rows and filtered source, Dev/Test, original question pool, original DPO pool, earlier selected red flags",
                    "note": "run assembly --check for exact Python validation; no semantic guarantee"},
        "structured_reference_status": "pending", "medical_answers_approved": False,
        "research_status": "candidate_generation_draft_not_approved_for_preference_training",
        "limitations": ["No medical review or independent Judge for the 50 additions", "Manual context is not equivalent to deployed retriever",
                        "External safety sources are metadata only, not in the RAG prompt", "No exact regeneration of ChatGPT wording claimed"],
    }


def manifest_bytes(m: dict) -> bytes:
    return (json.dumps(m, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def ensure_outputs(root: Path, expected: dict[str, bytes], *, check: bool) -> list[str]:
    # Preflight *both* outputs before writing anything. Never replace differing files.
    missing = []
    for name, raw in expected.items():
        p = root / name
        if p.exists():
            require(p.is_file() and p.read_bytes() == raw, f"Existing output differs: {name}; not overwritten")
        else:
            require(not check, f"Missing output: {name}")
            missing.append(name)
    for name in missing:
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive creation prevents replacing any file created concurrently.
        with p.open("xb") as f:
            f.write(expected[name])
    return missing


def assemble(root: Path, *, check: bool = False) -> dict:
    root = root.resolve()
    raw = {name: checked_bytes(root, name) for name in (BASE, BASE_MANIFEST, DRAFT, SELECTED, QUESTIONS)}
    _, m, (pool, pilot, full, reserve, dropped), protected = load_frozen_base(root, DIR)
    require(m["threshold"] == .8 and m["seed"] == 2026, "Unexpected frozen configuration")
    base = parse_jsonl(raw[BASE], BASE)
    selected = parse_jsonl(raw[SELECTED], SELECTED)
    drafts = parse_jsonl(raw[DRAFT], DRAFT)
    require(base == full, "Frozen full content mismatch")
    kb_rows = jsonl(root / KB)
    kb = {r["chunk_id"]: r["text"] for r in kb_rows}
    require(len(kb) == len(kb_rows) == 86, "Invalid KB size or duplicate chunk IDs")
    reserved_ids = {r["id"] for r in pool + dropped}
    # Also prevent collision with original source and question IDs even if not in pool/dropped.
    reserved_ids.update(r["id"] for r in parse_jsonl(raw[QUESTIONS], QUESTIONS))
    check_rows(base, selected, drafts, kb, protected, reserved_ids)
    red_lines = []

    for line, row in zip(
        raw[SELECTED].splitlines(keepends=True),
        selected,
        strict=True
    ):
        field = (
            f'"red_flag_topic": "{row["red_flag_topic"]}", '
        ).encode("utf-8")

        require(
            line.count(field) == 1,
            f"Unexpected red_flag_topic format: {row['id']}"
        )

        cleaned = line.replace(field, b"", 1)

        expected_row = {
            k: v for k, v in row.items()
            if k != "red_flag_topic"
        }

        require(
            json.loads(cleaned) == expected_row,
            f"Unexpected content change: {row['id']}"
        )

        red_lines.append(cleaned)

    output = raw[BASE] + b"".join(red_lines)
    require(digest(output) == PINNED[OUTPUT], "Final SHA-256 differs from frozen 313 snapshot")
    manifest = make_manifest(m, base + selected, selected, output_sha=digest(output))
    created = ensure_outputs(root, {OUTPUT: output, MANIFEST: manifest_bytes(manifest)}, check=check)
    return {"status": "technical_assembly_passed", "created": created, "counts": manifest["counts"],
            "output_sha256": digest(output), "medical_answers_approved": False,
            "independent_llm_checker_run": False, "structured_reference_status": "pending"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".", help="Repository root")
    p.add_argument("--check", action="store_true", help="Validate existing output and manifest; write nothing")
    args = p.parse_args()
    try:
        result = assemble(Path(args.root), check=args.check)
    except (ValueError, OSError, KeyError, TypeError) as e:
        p.exit(1, f"ERROR: {e}\n")
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
