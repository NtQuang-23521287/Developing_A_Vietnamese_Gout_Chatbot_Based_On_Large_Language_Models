"""CPU-only tests of orchestration. No actual FAISS, model, Judge API or DPO training.
Run from repository root: python -m unittest discover -s scripts -p test_dpo_pipeline_v2.py -v
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import os
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import dpo_pipeline_v2 as p


def messages(system, question, history, contexts, max_pairs):
    return [{"role": "system", "content": system + "|" + "|".join(c["text"] for c in contexts)},
            *history[-2 * max_pairs:], {"role": "user", "content": question}]


def labels(category):
    return category, "critical" if category == "red_flag" else "low", "test_behavior"


class DpoV2Tests(unittest.TestCase):
    def test_live_retrieval_per_turn_and_no_teacher(self):
        calls, prompts = [], []
        def retrieve(q):
            calls.append(q)
            return [{"chunk_id": q, "text": "LIVE_" + q}]
        def generate(ms, n, greedy, seed):
            prompts.append((ms, n, greedy, seed))
            return ([{"idx": i, "text": f"MODEL_{ms[-1]['content']}_{i}", "truncated": False}
                     for i in range(n)], 10)
        r = {"id": "case1", "category": "red_flag", "turns": ["q1", "q2", "q3"],
             "answers": ["TEACHER_LEAK"] * 3, "contexts": ["OLD_CONTEXT"] * 3}
        out = p.build_case(r, retrieve, generate, messages, labels, system_prompt="sys",
                           max_history_pairs=2, k=4, include_greedy=False, seed=2026)
        self.assertEqual(calls, ["q1", "q2", "q3"])
        self.assertEqual([x[1] for x in prompts], [1, 1, 4])
        self.assertEqual([x[2] for x in prompts], [True, True, False])
        self.assertEqual(out["history"][1]["content"], "MODEL_q1_0")
        self.assertEqual(out["history"][3]["content"], "MODEL_q2_0")
        self.assertEqual(out["prompt"], prompts[-1][0])
        self.assertEqual(out["final_contexts"][0]["chunk_id"], "q3")
        self.assertNotIn("TEACHER_LEAK", str(out))
        self.assertNotIn("OLD_CONTEXT", str(out))
        self.assertNotIn("teacher_answers", out)

    def test_prefix_failure_blocks_candidate(self):
        r = {"id": "case", "category": "red_flag", "turns": ["1", "2", "3"]}
        with self.assertRaisesRegex(ValueError, "history answer"):
            p.build_case(r, lambda q: [], lambda *a: ([{"idx": 0, "text": "", "truncated": False}], 1),
                         messages, labels, system_prompt="s", max_history_pairs=2, k=4,
                         include_greedy=False, seed=1)

    def test_judge_sees_same_history_and_context_but_no_reference(self):
        r = p.build_case({"id": "c", "category": "red_flag", "turns": ["1", "2", "3"]},
                         p.MockPolicy().retrieve, p.MockPolicy().generate, messages, labels,
                         system_prompt="s", max_history_pairs=2, k=4, include_greedy=False, seed=1)
        ui = p.make_judge_input(r, r["candidates"][0], lambda **kw: kw)
        self.assertEqual(ui["reference"], {})
        self.assertEqual(ui["contexts"], r["final_contexts"])
        self.assertEqual(ui["history"][0], ("1", r["history"][1]["content"]))
        self.assertEqual(ui["question"], "3")

    def test_paths_isolate_models_and_mock(self):
        real = p.Paths("qwen3_8b", "full")
        fake = p.Paths("qwen3_8b", "full", True)
        gemma = p.Paths("gemma3_4b", "full")
        self.assertNotEqual(real.cands, fake.cands)
        self.assertNotEqual(real.cands, gemma.cands)
        self.assertTrue(real.pref.is_relative_to(Path("data/dpo_v2")))
        with self.assertRaises(ValueError):
            p.Paths("qwen3_8b", "../bad")

    def test_stable_selection_and_seeds(self):
        rows = [{"id": f"{cat}_{i}", "category": cat, "turns": ["q"] if i else ["1", "2", "3"]}
                for cat in p.COUNTS for i in range(4)]
        a = p.select_cases(rows, 10, 2026)
        self.assertEqual(a, p.select_cases(rows, 10, 2026))
        self.assertEqual({r["category"] for r in a}, set(p.COUNTS))
        self.assertEqual(p.select_cases(rows, len(rows), 2026), rows)
        self.assertEqual(p.case_seed(2026, "id", 2), p.case_seed(2026, "id", 2))
        self.assertNotEqual(p.case_seed(2026, "id", 2), p.case_seed(2026, "id", 1))

    def test_invalid_reference_lists_and_missing_metrics_rejected(self):
        row = {"question_type": "red_flag", "risk_level": "critical", "expected_behavior": "urgent_referral",
               "turns": ["q"], "history": [], "final_contexts": []}
        c = {"idx": 0, "text": "answer"}
        judge = types.SimpleNamespace(score=lambda ui: {})
        base_result = {"reward": .7, "fatal": False, "quality_component": .7, "risk_penalty": 0,
                       "missing_applicable": []}
        def score(raw, result):
            return p.score_candidate(row, c, judge, lambda **kw: kw, lambda *a, **kw: raw,
                                     lambda *a, **kw: result, {})
        self.assertEqual(score({"covered_points": [0]}, base_result)["status"], "judge_error")
        self.assertEqual(score({}, {**base_result, "missing_applicable": ["completeness"]})["status"], "judge_error")
        self.assertEqual(score({}, base_result)["status"], "ok")

    def test_atomic_judge_cache_survives_new_instance(self):
        with tempfile.TemporaryDirectory() as d:
            key = "a" * 64
            first = p.AtomicJudgeCache(d)
            self.assertIsNone(first.get(key))
            first.put(key, {"reward": 1})
            # An incomplete temporary write must not replace the committed response.
            first.path(key).with_suffix(".json.tmp").write_bytes(b"{")
            later = p.AtomicJudgeCache(d)
            self.assertEqual(later.get(key), {"reward": 1})
            later.invalidate(key)
            self.assertIsNone(first.get(key))

    def test_mock_end_to_end_and_resume_on_fixture(self):
        # Stub the repo dependencies to test orchestration without model/API installs.
        modules = {}
        def mod(name, **attrs):
            obj = types.ModuleType(name)
            obj.__dict__.update(attrs)
            modules[name] = obj
        def load_yaml(path):
            return p.read_json(path)  # fixtures are JSON (valid YAML subset)
        class Judge:
            usage = {"calls": 0}
            def score(self, ui):
                return {"good": "đi khám" in ui["answer"], "covered_points": [0]}
        def compute(raw, **kwargs):
            v = .8 if raw["good"] else .2
            return {"reward": v, "fatal": False, "quality_component": v, "risk_penalty": 0,
                    "missing_applicable": []}
        def mine(row, rule):
            if rule["teacher_fallback"] or "teacher_answers" in row:
                raise AssertionError("Teacher fallback not allowed")
            c = row["candidates"]
            chosen, rejected = max(c, key=lambda x: x["reward"]), min(c, key=lambda x: x["reward"])
            return {"source": "on_policy", "chosen": chosen["text"], "rejected": rejected["text"],
                    "margin": chosen["reward"] - rejected["reward"]}, "ok"
        mod("gout_llmops.core.config", load_yaml=load_yaml)
        mod("gout_llmops.chat.prompt_builder", build_messages=messages)
        mod("gout_llmops.training.preference", labels_for=labels, DEFAULT_RULE={}, RULE_VERSION="fixture", mine_pair=mine)
        mod("gout_llmops.evaluation.judge_v2", MockJudge=Judge, OpenAIJudgeV2=None,
            build_judge_input=lambda **kw: kw, validate_judge_output=lambda raw, **kw: raw)
        mod("gout_llmops.evaluation.reward_v2", compute_reward_v2=compute, validate_config=lambda cfg: None)
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as temp, patch.dict("sys.modules", modules):
            try:
                os.chdir(temp)
                rows = []
                i = 0
                for cat, n in p.COUNTS.items():
                    for j in range(n):
                        rows.append({"id": str(i), "category": cat, "turns": ["q1", "q2", "q3"] if i < 57 else ["q"],
                                     "answers": ["TEACHER"], "contexts": ["STORED"]})
                        i += 1
                p.write_jsonl(p.PROMPTS, rows)
                dataset_sha = p.sha(p.PROMPTS)
                p.write_json(p.PROTOCOL, {"rag": {"config": "rag.yaml", "index_dir": "index"},
                    "prompt": {"system": "sys.txt"}, "input": {"max_input_tokens": 4096},
                    "generation": {"max_new_tokens": 512}, "conversation": {"max_history_pairs": 2}})
                p.write_json("rag.yaml", {"retrieval": {"query_policy": "current_question_only"}})
                Path("sys.txt").write_text("system", encoding="utf-8")
                Path(p.JUDGE_PROMPT).parent.mkdir(parents=True)
                Path(p.JUDGE_PROMPT).write_text("judge", encoding="utf-8")
                model_cfg = {"name": "fixture", "model_id": "fake"}
                p.write_json("model.yaml", model_cfg)
                p.write_json("reward.yaml", {})
                args = argparse.Namespace(mock=True, model_config="model.yaml", run_name="smoke", rag_config=None,
                    index_dir=None, policy_adapter=None, k=4, max_prompts=10, include_greedy=False, seed=2026,
                    temperature=.8, top_p=.95, top_k=50, max_new_tokens=None, reward_config="reward.yaml",
                    judge_model="mock", workers=1, min_chosen_reward=.5, min_margin=.15, max_chosen_risk=1)
                paths = p.Paths("fixture", "smoke", True)
                with patch.object(p, "PROMPTS_SHA", dataset_sha), contextlib.redirect_stdout(io.StringIO()):
                    p.stage_generate(args, paths, model_cfg)
                    before = p.sha(paths.cands)
                    # Simulate interruption before candidate consolidation. Saved cases must be reused.
                    paths.cands.unlink()
                    with patch.object(p.MockPolicy, "generate", side_effect=AssertionError("regeneration")):
                        p.stage_generate(args, paths, model_cfg)
                    self.assertEqual(p.sha(paths.cands), before)
                    self.assertEqual(len(p.read_jsonl(paths.cands)), 10)
                    self.assertEqual(sum(len(r["candidates"]) for r in p.read_jsonl(paths.cands)), 40)
                    p.stage_score(args, paths, model_cfg)
                    self.assertEqual(p.read_json(paths.score_meta)["statuses"], {"ok": 40})
                    # Disconnect before consolidated scores/manifest, with one unfinished candidate.
                    expected_scored = p.sha(paths.scored)
                    paths.scored.unlink()
                    paths.score_meta.unlink()
                    first = p.read_jsonl(paths.cands)[0]
                    paths.score_part(first["id"], 0).unlink()
                    calls = []
                    old_score = Judge.score
                    def counted(judge, ui):
                        calls.append(ui)
                        return old_score(judge, ui)
                    with patch.object(Judge, "score", counted):
                        p.stage_score(args, paths, model_cfg)
                    self.assertEqual(len(calls), 1)
                    self.assertEqual(p.sha(paths.scored), expected_scored)
                    self.assertEqual(p.read_json(paths.score_meta)["resumed_candidates"], 39)
                    p.stage_mine(args, paths, model_cfg)
                    pref = p.read_jsonl(paths.pref)
                    self.assertEqual(len(pref), 10)
                    prompt_map = {r["id"]: r["prompt"] for r in p.read_jsonl(paths.cands)}
                    self.assertTrue(all(r["prompt"] == prompt_map[r["id"]] for r in pref))
                    self.assertTrue(p.read_json(paths.manifest)["mock"])
                    manifest_before = p.sha(paths.manifest)
                    paths.manifest.unlink()
                    p.stage_mine(args, paths, model_cfg)
                    self.assertEqual(p.sha(paths.manifest), manifest_before)
                    p.stage_score(args, paths, model_cfg)
                    p.stage_mine(args, paths, model_cfg)
                    self.assertEqual(p.sha(paths.manifest), manifest_before)
                    args.k = 5
                    with self.assertRaisesRegex(ValueError, "Run configuration differs"):
                        p.stage_generate(args, paths, model_cfg)
                    self.assertEqual(p.sha(paths.cands), before)
                self.assertEqual(p.sha(p.PROMPTS), dataset_sha)
                self.assertFalse(Path("artifacts/dpo_v1").exists())
                self.assertFalse(Path("data/dpo").exists())
            finally:
                os.chdir(cwd)


if __name__ == "__main__":
    unittest.main()
