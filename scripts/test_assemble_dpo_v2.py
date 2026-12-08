"""Unit tests; all run locally without GPU/API or full repo datasets."""
from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path

import assemble_dpo_v2 as a


def sample():
    return {
        "id": "dpo_rf_drug_reaction_s_001", "category": "red_flag", "red_flag_topic": "drug_reaction",
        "turns": ["Tôi mới uống thuốc và hiện đang có triệu chứng bất thường."],
        "answers": ["Cần được nhân viên y tế đánh giá trực tiếp."],
        "contexts": [[{"chunk_id": "kb1", "text": "Fixture KB"}]],
        "provenance": "chatgpt_authored_synthetic_question_and_answer_manual_kb_context",
        "source": "dpo_red_flag_chatgpt_offline_v1",
        "retrieval_method": "manual_selection_of_existing_kb_chunks_not_faiss_or_reranker",
        "medical_answers_approved": False, "reference_status": "pending_structured_reference",
        "check": {"status": "not_run", "independent_llm_checker_run": False, "doctor_review_run": False},
        "research_status": "candidate_generation_draft_not_approved_for_preference_training",
        "external_safety_reference_urls": ["https://example.org/fixture"],
        "external_safety_references_in_prompt": False,
        "expected_behavior": "urgent_referral", "question_type": "red_flag", "risk_level": "critical",
    }


class AssemblyTests(unittest.TestCase):
    def test_jsonl_accepts_lf(self):
        self.assertEqual(a.parse_jsonl(b'{"id":"a"}\n', "x"), [{"id": "a"}])

    def test_jsonl_rejects_crlf_bom_no_final_lf_and_bad_json(self):
        for raw in (b'{}\r\n', b'\xef\xbb\xbf{}\n', b'{}', b'{\n', b'[]\n', b'{}\n\n'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                a.parse_jsonl(raw, "x")

    def test_duplicate_id(self):
        with self.assertRaisesRegex(ValueError, "duplicate ID"):
            a.id_map([{"id": "x"}, {"id": "x"}], "x")

    def test_checksum_change_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / a.BASE
            p.parent.mkdir(parents=True)
            p.write_bytes(b'changed\n')
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                a.checked_bytes(Path(d), a.BASE)

    def test_context_and_cardinality(self):
        row = sample()
        a.validate_contexts(row, {"kb1": "Fixture KB"})
        row["answers"] = []
        with self.assertRaisesRegex(ValueError, "Invalid answers"):
            a.validate_contexts(row, {"kb1": "Fixture KB"})

    def test_chunk_text_and_id(self):
        row = sample()
        for kb in ({}, {"kb1": "Changed"}):
            with self.subTest(kb=kb), self.assertRaises(ValueError):
                a.validate_contexts(row, kb)

    def test_duplicate_context(self):
        row = sample()
        row["contexts"][0].append(row["contexts"][0][0])
        with self.assertRaisesRegex(ValueError, "Duplicate KB chunk"):
            a.validate_contexts(row, {"kb1": "Fixture KB"})

    def test_draft_and_provenance(self):
        row = sample()
        draft = copy.deepcopy(row)
        a.validate_red(row, draft)
        draft["turns"] = ["Other question"]
        with self.assertRaisesRegex(ValueError, "Draft mismatch"):
            a.validate_red(row, draft)

    def test_no_fake_approval_or_retrieval_scores(self):
        for update in ({"medical_answers_approved": True}, {"check": {"status": "passed"}},
                       {"retrieval_method": "faiss"}, {"external_safety_references_in_prompt": True}):
            row = sample()
            draft = copy.deepcopy(row)
            row.update(update)
            with self.subTest(update=update), self.assertRaises(ValueError):
                a.validate_red(row, draft)
        row = sample()
        row["contexts"][0][0]["retrieval_score"] = 0.9
        with self.assertRaisesRegex(ValueError, "retrieval scores"):
            a.validate_red(row, sample())

    def test_exact_overlap(self):
        index = a.LeakageIndex(.8)
        index.add("dev:fixture", ["Tôi đang bị đau khớp, phải làm gì?"])
        hit = index.match(["TÔI đang bị đau khớp phải làm gì!"])
        self.assertEqual(hit["similarity"], 1.0)
        self.assertEqual(hit["match_id"], "dev:fixture")

    def test_near_overlap(self):
        index = a.LeakageIndex(.8)
        index.add("dev:fixture", ["Tôi đang bị đau khớp ngón chân rất nhiều từ tối hôm qua và cần được tư vấn."])
        hit = index.match(["Tôi đang bị đau khớp ngón chân rất nhiều từ tối hôm qua và cần được tư vấn thêm."])
        self.assertEqual(hit["method"], "char_trigram_jaccard")
        self.assertGreaterEqual(hit["similarity"], .8)

    def test_quota_counts(self):
        row = sample()
        second = copy.deepcopy(row)
        second["turns"] = ["a", "b", "c"]
        self.assertEqual(a.quotas([row, second]), {"drug_reaction": (1, 1)})
        with self.assertRaisesRegex(ValueError, "Base quota mismatch"):
            a.check_rows([row], [], [], {}, a.LeakageIndex(.8), set())

    def test_no_overwrite_and_check_mode(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            expected = {"data.jsonl": b"{}\n", "manifest.json": b"{}\n"}
            with self.assertRaisesRegex(ValueError, "Missing output"):
                a.ensure_outputs(p, expected, check=True)
            self.assertFalse((p / "data.jsonl").exists())
            self.assertEqual(a.ensure_outputs(p, expected, check=False), list(expected))
            self.assertEqual(a.ensure_outputs(p, expected, check=True), [])
            self.assertEqual(a.ensure_outputs(p, expected, check=False), [])
            (p / "manifest.json").write_bytes(b"different")
            with self.assertRaisesRegex(ValueError, "not overwritten"):
                a.ensure_outputs(p, expected, check=False)
            self.assertEqual((p / "manifest.json").read_bytes(), b"different")

    def test_preflight_before_writes(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "manifest.json").write_bytes(b"different")
            with self.assertRaises(ValueError):
                a.ensure_outputs(p, {"data.jsonl": b"{}\n", "manifest.json": b"{}\n"}, check=False)
            self.assertFalse((p / "data.jsonl").exists())

    def test_manifest_deterministic(self):
        self.assertEqual(a.manifest_bytes({"b": 1, "a": "gút"}), a.manifest_bytes({"a": "gút", "b": 1}))
        self.assertNotIn(b"\r", a.manifest_bytes({"x": 1}))


if __name__ == "__main__":
    unittest.main()
