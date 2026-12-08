"""Offline tests; the doctor-rule stub tests orchestration, not clinical correctness.
Copy beside build_dpo_v2.py or run: python -m unittest discover -s scripts -p test_build_dpo_v2.py
"""
import argparse
import json
import tempfile
import unittest
from pathlib import Path
import build_dpo_v2 as b


def sample(rid, turns, category="clinical_reasoning", answers=None):
    return {"id":rid,"source":"fixture","category":category,"turns":turns,
            "answers":answers or ["Fixture answer"]*len(turns),
            "contexts":[[{"chunk_id":"chunk1","text":"Fixture KB"}]]*len(turns),
            "check":{"unsupported_claims":[],"unsafe":False,"misses_urgent":False,"ignores_history":False,"answers_question":True,"role_ok":True},"drop_reasons":[]}


class BuildTests(unittest.TestCase):
    def test_normalized_overlap(self):
        i = b.LeakageIndex(.8)
        i.add("protected", ["Bệnh gút có liên quan đến suy thận mạn tính hay không?"])
        self.assertEqual(i.match(["  BỆNH GÚT có liên quan đến suy thận mạn tính hay không!!!"])["method"], "exact")
        self.assertEqual(i.match(["Bệnh gút có liên quan đến suy thận mạn tính hay không ạ?"])["method"], "char_trigram_jaccard")
        self.assertIsNone(i.match(["Một chủ đề khác."]))

    def test_extract_formats(self):
        self.assertEqual(b.user_turns({"messages":[{"role":"system","content":"IGNORE"},{"role":"user","content":"Q"},{"role":"assistant","content":"A"}]}),["Q"])
        self.assertEqual(b.user_turns({"turns":[{"turn_id":1,"user":"Q"}]}),["Q"])

    def test_reference_validation(self):
        r=sample("x",["question"],"safety_trap")
        ref={"reference_answer":"draft","required_points":["point"],"mandatory_warnings":["warning"],"forbidden_content":["forbidden"],"evidence_chunk_ids":["chunk1"],"needs_review":True,"review_note":"fixture"}
        self.assertTrue(b.validate_reference(ref,r)["needs_review"])
        with self.assertRaises(ValueError): b.validate_reference({**ref,"evidence_chunk_ids":["hallucinated_chunk"]},r)
        with self.assertRaises(ValueError): b.validate_reference({**ref,"mandatory_warnings":[]},r)

    def test_full_cpu_pipeline_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            p=lambda x: root/x
            reviewed=sample("reviewed",["Original physician reviewed question"])
            rows=[reviewed,sample("removed",["Discarded physician item"]),
                  sample("legacy_duplicate",["Old training question"]),
                  sample("test_duplicate",["Blind test question"]),
                  sample("safe_multi",["Unique history alpha","Unique followup beta"],"safety_trap"),
                  sample("bad_prefix",["Different early issue","Different late issue"], answers=["BAD","ok"]),
                  sample("good_clinical",["Unique clinical issue omega"]),
                  sample("copy_clinical",["UNIQUE CLINICAL ISSUE OMEGA!"])]
            b.write(p(b.DEFAULT_SOURCE),rows,lines=True)
            b.write(p(b.DEFAULT_ROWS),[reviewed],lines=True)
            b.write(p(b.DEFAULT_FIXES),{"fixes":[{"id":"removed","action":"drop"}]})
            b.write(p(b.DEFAULT_KB),[{"chunk_id":"chunk1","text":"Fixture KB"}],lines=True)
            for f in b.SFT_FILES:
                b.write(p(f),[{"messages":[{"role":"user","content":"Old training question"}]}],lines=True)
            for split,q in [("dev","Other dev case"),("test","Blind test question")]:
                b.write(p(f"data/testset_v03/{split}.jsonl"),[{"case_id":split,"turns":[{"user":q}]}],lines=True)
            sentinel=p("artifacts/dpo_v1/candidates.jsonl")
            b.write(sentinel,[{"old":"keep"}],lines=True)
            before=b.sha(sentinel)
            args=argparse.Namespace(root=tmp,out=b.DEFAULT_OUT,source=b.DEFAULT_SOURCE,sft_rows=b.DEFAULT_ROWS,fixes=b.DEFAULT_FIXES,kb=b.DEFAULT_KB,seed=2026,threshold=.8)
            def lint(ts,ans):
                return [{"rule":"fixture_rule","where":"answer[0]"}] if ans[-1]=="BAD" else []
            m=b.build(args,lint=lint)
            self.assertEqual(m["source_n"],8)
            self.assertEqual(m["excluded_ids_in_source"],2)
            self.assertEqual(m["pool"]["n"],2)
            self.assertEqual(m["drop_reasons"],{"sft_or_doctor_review_id":2,"protected_text_overlap":2,"doctor_rule_violation":1,"within_pool_overlap":1})
            self.assertEqual(m["pilot"]["n"],2)
            self.assertEqual(m["pilot"]["multi_turn"],1)
            self.assertTrue(m["pilot_subset_of_full"])
            self.assertEqual(b.sha(sentinel),before)
            self.assertFalse(m["medical_answers_approved"])
            self.assertTrue(m["pilot"]["shortfall"])
            with self.assertRaises(ValueError): b.build(args,lint=lint)
            args.out="artifacts/dpo_v1"
            with self.assertRaises(ValueError): b.build(args,lint=lint)


if __name__=="__main__": unittest.main()
