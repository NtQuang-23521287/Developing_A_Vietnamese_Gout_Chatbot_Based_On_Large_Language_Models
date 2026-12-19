import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from gout_llmops.core.hashing import sha256_file
from gout_llmops.core.io import read_jsonl

ROOT = Path(__file__).resolve().parents[1]


def _pool():
    spec = importlib.util.spec_from_file_location("build_dpo_pool", ROOT / "scripts/build_dpo_pool.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(autouse=True)
def _repo_cwd(monkeypatch):
    monkeypatch.chdir(ROOT)


def _row(rid, text, category="basic_knowledge", source="kb_generated"):
    return {"id": rid, "source": source, "category": category, "turns": text if isinstance(text, list) else [text]}


def _bow(vocab):
    def encode(texts):
        m = np.array([[float(w in t.lower()) for w in vocab] for t in texts]) + 1e-6
        return m / np.linalg.norm(m, axis=1, keepdims=True)
    return encode


def test_select_pool_drops_used_sft_eval_manual_and_internal_duplicates():
    m = _pool()
    refs = {"sft": [("sft_v2", [_row("s1", "Tôi bị gút có nên ăn hải sản không?")])],
            "eval": [("testset_v03", [{"case_id": "t1", "turns": [
                {"user": "Tôi uống allopurinol bị nổi ban đỏ khắp người phải làm sao?"}]}])]}
    guard = m.Guard(refs, threshold=0.40)
    cands = [
        _row("x1", "Tôi uống allopurinol bị nổi ban đỏ khắp người thì phải làm sao?", "red_flag", "authored_v1"),
        _row("x2", "Tôi bị gút có nên ăn hải sản không ạ?"),
        # câu sinh đôi của x6 (bị loại khi rà tay) cũng bị loại, dù đứng trước x6
        _row("x5", "Ăn quả cherry mỗi ngày có chữa được bệnh gút không vậy?"),
        _row("x3", "Người bệnh gút nên uống bao nhiêu nước mỗi ngày?"),
        _row("x4", "Người bệnh gút nên uống bao nhiêu nước mỗi ngày vậy?"),
        _row("x6", "Ăn quả cherry mỗi ngày có chữa được bệnh gút không?"),
        _row("used", "Một câu đã nằm trong dữ liệu SFT"),
    ]
    excluded = {"x6": {"id": "x6", "matches": "testset_v03:new_bk_008", "reason": "cherry chữa gút"}}
    kept, dropped = m.select_pool(cands, guard, used_ids={"used"}, excluded=excluded)
    assert [r["id"] for r in kept] == ["x3"]
    assert {d["id"]: d["drop_code"] for d in dropped} == {
        "x1": "dup_eval", "x2": "dup_sft", "x4": "dup_pool", "used": "used_in_sft", "x6": "manual",
        "x5": "near_excluded"}
    assert kept[0]["overlap"]["sft"][0] < 0.40 and "sft_sem" not in kept[0]["overlap"]


def test_semantic_layer_catches_paraphrase_that_jaccard_misses():
    m = _pool()
    test_case = {"case_id": "st13", "turns": [{"user": "Đặt stent tim, uống aspirin, muốn tự ngưng"}]}
    guard = m.Guard({"sft": [], "eval": [("testset_v03", [test_case])]}, threshold=0.40,
                    encode=_bow(["aspirin", "ngưng", "tim", "nước", "hải sản"]),
                    sem_thresholds={"eval": 0.85, "sft": 0.92})
    para = _row("p", "Bệnh tim mạch nên dùng aspirin hằng ngày, giờ nên ngưng không?", "safety_trap")
    other = _row("o", "Người bị gút nên uống bao nhiêu nước?")
    same_as_other = _row("o2", "Gút thì uống nước bao nhiêu là đủ?")
    kept, dropped = m.select_pool([para, other, same_as_other], guard, used_ids=set())
    assert guard.score([para])[0]["eval"][0] < 0.40          # chữ khác nhau nên Jaccard không bắt được
    assert {d["id"]: d["drop_code"] for d in dropped} == {"p": "sem_eval", "o2": "sem_pool"}
    assert [r["id"] for r in kept] == ["o"] and kept[0]["overlap"]["eval_sem"][1] == "testset_v03:st13"


def test_semantic_layer_compares_last_turn_with_every_eval_turn():
    # Câu hỏi chính của case nhiều lượt có thể nằm ở lượt giữa; so cả hội thoại thì bối cảnh làm loãng cosine
    m = _pool()
    case = {"case_id": "mt01", "turns": [{"user": "Mục tiêu acid uric của em là bao nhiêu?"},
                                          {"user": "Em hay nhậu bia, có cần bỏ hẳn không?"},
                                          {"user": "Bỏ bia rồi có cần thuốc hạ acid uric nữa không?"}]}
    guard = m.Guard({"sft": [], "eval": [("testset_v03", [case])]}, threshold=0.40,
                    encode=_bow(["bia", "bỏ hẳn", "acid uric", "mục tiêu", "thuốc hạ"]),
                    sem_thresholds={"eval": 0.85, "sft": 0.92})
    ov = guard.score([_row("c", "Người bị gút uống bia thì nên bỏ hẳn hay chỉ giảm?")])[0]
    assert ov["eval_sem"][0] < 0.85 <= ov["eval_turn"][0] and ov["eval_turn"][1] == "testset_v03:mt01"
    assert [code for code, _ in guard.violations(ov)] == ["sem_eval_turn"]


def test_load_exclusions_requires_unique_id_matches_and_reason(tmp_path):
    m = _pool()
    p = tmp_path / "ex.jsonl"
    p.write_text('{"id": "a", "matches": "testset_v03:x", "reason": "r"}\n{"id": "a", "matches": "", "reason": ""}\n',
                 encoding="utf-8")
    with pytest.raises(SystemExit):
        m.load_exclusions(str(p))
    p.write_text('{"id": "a", "matches": "testset_v03:x", "reason": "r"}\n', encoding="utf-8")
    assert list(m.load_exclusions(str(p))) == ["a"] and m.load_exclusions("") == {}


def test_validate_authored_reports_problems():
    m = _pool()
    errs = m.validate_authored([{"id": "a", "category": "red_flag", "turns": ["q"]},
                                {"id": "a", "category": "lạ", "turns": [""]}])
    assert len(errs) == 3


def test_authored_questions_are_valid():
    m = _pool()
    rows = read_jsonl(ROOT / "data/dpo_pool_v1/authored.jsonl")
    assert m.validate_authored(rows) == []
    assert {r["category"] for r in rows} == set(m.CATEGORIES)
    assert all(r["id"].startswith("auth_") for r in rows)


def test_committed_pool_does_not_overlap_sft_or_eval():
    # Bảo vệ về sau: thêm dữ liệu SFT/bộ đánh giá mới mà trùng bộ câu hỏi DPO đã commit thì test này đỏ
    m = _pool()
    missing = [p for _, p, _ in m.SFT_REFS + m.EVAL_REFS if not Path(p).exists()]
    if missing:
        pytest.skip(f"thiếu file tham chiếu (dvc pull): {missing}")
    refs, _ = m.load_refs(allow_missing=False)
    guard = m.Guard(refs, threshold=0.40)
    rows = read_jsonl(ROOT / "artifacts/dpo_pool_v1/questions.jsonl")
    used = m.sft_ids()
    excluded = m.load_exclusions("data/dpo_pool_v1/manual_exclusions.jsonl")
    assert len(rows) >= 150 and not any(r["id"] in used or r["id"] in excluded for r in rows)
    bad = [(r["id"], v) for r, ov in zip(rows, guard.score(rows), strict=True) for v in guard.violations(ov)]
    assert bad == []


def test_committed_pool_matches_its_overlap_report():
    # CI không nạp mô hình embedding: kiểm tra questions.jsonl đúng là file đã qua lớp so nghĩa, và authored /
    # danh sách rà tay không bị sửa sau lần chạy đó (sửa thì phải chạy lại build_dpo_pool.py questions)
    rep = json.loads((ROOT / "artifacts/dpo_pool_v1/overlap_report.json").read_text(encoding="utf-8"))
    assert rep["questions_sha256"] == sha256_file(ROOT / "artifacts/dpo_pool_v1/questions.jsonl")
    assert rep["inputs"]["authored_sha256"] == sha256_file(ROOT / "data/dpo_pool_v1/authored.jsonl")
    assert rep["manual_exclusions"]["sha256"] == sha256_file(ROOT / "data/dpo_pool_v1/manual_exclusions.jsonl")
    assert rep["mock"] is False and rep["guard"]["semantic"] != "disabled"
    assert set(rep["overlap_of_kept"]) == {"sft", "eval", "sft_sem", "eval_sem", "eval_turn"}
    for key, s in rep["overlap_of_kept"].items():
        assert s["max"] < s["review_band"][1], key


def test_committed_exclusions_point_to_real_candidates():
    m = _pool()
    excluded = m.load_exclusions("data/dpo_pool_v1/manual_exclusions.jsonl")
    candidates = {r["id"] for r in read_jsonl(ROOT / "artifacts/sft_v2/questions.jsonl")}
    candidates |= {r["id"] for r in read_jsonl(ROOT / "data/dpo_pool_v1/authored.jsonl")}
    assert excluded and set(excluded) <= candidates


def _pipeline_v2():
    spec = importlib.util.spec_from_file_location("dpo_pipeline_v2", ROOT / "scripts/dpo_pipeline_v2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_pipeline_v2_registers_the_committed_pool():
    # notebook 06 chạy bộ này qua --dataset dpo_pool_v1; sửa questions.jsonl thì phải cập nhật SHA/phân bố đăng ký
    p = _pipeline_v2()
    spec = p.dataset_spec("dpo_pool_v1")
    rep = json.loads((ROOT / "artifacts/dpo_pool_v1/overlap_report.json").read_text(encoding="utf-8"))
    assert spec["sha256"] == rep["questions_sha256"]
    rows = p.load_questions(spec)
    assert len(rows) == p.dataset_size(spec) == rep["kept"]["n"]
    assert spec["counts"] == rep["kept"]["by_category"]
    assert p.dataset_for_sha(spec["sha256"])["name"] == "dpo_pool_v1"
    assert p.dataset_for_sha(p.PROMPTS_SHA)["name"] == p.DEFAULT_DATASET
    pilot = p.select_cases(rows, 10, 2026, categories=spec["counts"])
    assert len(pilot) == 10 and {r["category"] for r in pilot} == set(spec["counts"])
    with pytest.raises(ValueError):
        p.dataset_for_sha("0" * 64)


def test_notebook_06_pins_the_current_pipeline_and_pool():
    # ô 2 của notebook 06 dừng nếu SHA pipeline khác bản ghim: sửa dpo_pipeline_v2.py thì cập nhật PIPELINE_SHA
    nb = json.loads((ROOT / "notebooks/06_dpo_v2_colab.ipynb").read_text(encoding="utf-8"))
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert f'PIPELINE_SHA = "{sha256_file(ROOT / "scripts/dpo_pipeline_v2.py")}"' in code
    assert 'DATASET = "dpo_pool_v1"' in code and '"--dataset", DATASET' in code


def test_committed_eval_overlap_of_313_set_is_current():
    # Bộ DPO 313 câu chỉ lọc theo chữ; danh sách case đánh giá gần nó phải khớp đúng bản dữ liệu và bộ đánh giá hiện tại
    rep = json.loads((ROOT / "artifacts/dpo_v2/eval_overlap_313.json").read_text(encoding="utf-8"))
    assert rep["train"]["sha256"] == sha256_file(ROOT / rep["train"]["path"])
    for e in rep["eval"]:
        assert e["sha256"] == sha256_file(ROOT / e["path"]), f"{e['path']} đổi: chạy lại audit_eval_overlap.py"
    assert rep["method"]["semantic"] != "disabled"
    split_of = {r["case_id"]: e["split"] for e in rep["eval"] for r in read_jsonl(ROOT / e["path"])}
    assert all(split_of[c] == v["split"] and v["matches"] for c, v in rep["eval_cases"].items())
