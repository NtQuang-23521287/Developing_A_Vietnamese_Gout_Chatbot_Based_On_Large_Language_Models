import importlib.util
from pathlib import Path

import numpy as np
import pytest

from gout_llmops.data.overlap import (
    NearDupIndex,
    SemanticIndex,
    char_grams,
    dialog_text,
    jaccard,
    last_turn,
    near_pairs,
    normalize,
    user_turns,
)

ROOT = Path(__file__).resolve().parents[1]


def _sft_script():
    spec = importlib.util.spec_from_file_location("build_sft_v2", ROOT / "scripts/build_sft_v2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_same_metric_as_sft_v2_leak_guard():
    # Ngưỡng 0.40 của bộ câu hỏi DPO phải có cùng ý nghĩa với LeakGuard đã dùng cho SFT v2
    grams = _sft_script()._grams
    for text in ["Bác sĩ Meddies ơi, tôi bị GÚT!!  có sao không?", "Tôi uống allopurinol 2 tuần.", "a", ""]:
        assert set(char_grams(text)) == grams(text)


def test_user_turns_reads_every_format_in_repo():
    assert user_turns({"turns": ["a", "b"]}) == ["a", "b"]
    assert user_turns({"turns": [{"turn_id": 1, "user": "a"}]}) == ["a"]
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "x"}, {"role": "user", "content": "q2"}]
    assert user_turns({"messages": msgs}) == ["q1", "q2"]
    assert dialog_text({"messages": msgs}) == "q1 q2"
    with pytest.raises(ValueError):
        user_turns({"question": "a"})


def test_near_duplicate_found_in_any_turn_and_unrelated_ignored():
    idx = NearDupIndex(0.40)
    q = "Tôi bị gút, uống colchicine bị tiêu chảy nhiều có sao không?"
    idx.add_rows("test", [{"case_id": "c1", "turns": [{"user": q}]}])
    j, ref = idx.best("Tôi bị gút, uống colchicine bị tiêu chảy nhiều thì có sao không ạ?")
    assert j >= 0.40 and ref == "test:c1"
    assert idx.best("Giá xăng hôm nay bao nhiêu?")[0] < 0.2
    assert idx.is_dup({"turns": ["Chào bác sĩ.", q]})
    assert not idx.is_dup({"turns": ["Chào bác sĩ."]})


def test_jaccard_and_normalize_edge_cases():
    assert jaccard(frozenset(), frozenset({"abcd"})) == 0.0
    assert normalize("  Gút,  GÚT! ") == "gút gút"


def _bow(vocab):
    def encode(texts):   # bag-of-words chuẩn hóa: đủ để kiểm tra phần tính toán, không cần mô hình thật
        m = np.array([[float(w in t.lower()) for w in vocab] for t in texts]) + 1e-6
        return m / np.linalg.norm(m, axis=1, keepdims=True)
    return encode


def test_semantic_index_returns_closest_reference():
    encode = _bow(["aspirin", "ngưng", "tim", "xăng"])
    idx = SemanticIndex(encode)
    assert idx.best_for(encode(["x"])) == [(0.0, None)]
    idx.add_rows("test", [{"case_id": "a", "turns": [{"user": "Đặt stent tim, muốn ngưng aspirin"}]},
                          {"case_id": "b", "turns": [{"user": "Giá xăng hôm nay"}]}])
    (c1, r1), (c2, r2) = idx.best_for(encode(["Uống aspirin vì bệnh tim, có nên ngưng?", "xăng tăng giá"]))
    assert r1 == "test:a" and c1 > 0.99
    assert r2 == "test:b" and c2 > 0.99


def test_semantic_index_add_turns_indexes_every_turn_under_the_case_id():
    encode = _bow(["bia", "nước", "xăng"])
    idx = SemanticIndex(encode)
    idx.add_turns("test", [{"case_id": "m1", "turns": [{"user": "Tôi bị gút."}, {"user": "Có cần bỏ bia không?"}]}])
    assert idx.refs == ["test:m1", "test:m1"]
    ((c, ref),) = idx.best_for(encode(["Bỏ bia được không"]))
    assert ref == "test:m1" and c > 0.99
    assert last_turn({"turns": ["a", "b"]}) == "b" and last_turn({"turns": []}) == ""


def _bow(vocab):
    def encode(texts):
        m = np.array([[float(w in t.lower()) for w in vocab] for t in texts]) + 1e-6
        return m / np.linalg.norm(m, axis=1, keepdims=True)
    return encode


def test_near_pairs_lists_every_eval_case_a_train_row_touches():
    # Guard.score chỉ giữ case gần nhất; near_pairs phải liệt kê đủ để loại đúng mọi case đánh giá bị chạm tới
    train = [{"id": "t1", "turns": ["Tôi tự tăng liều allopurinol được không?"]},
             {"id": "t2", "turns": ["Ăn gì tốt cho thận?"]}]
    ev = [{"case_id": "e1", "turns": [{"user": "Tôi tự tăng liều allopurinol được không ạ?"}]},     # trùng chữ
          {"case_id": "e2", "turns": [{"user": "Uống allopurinol 1 năm."}, {"user": "Tự nâng liều có sao?"}]},
          {"case_id": "e3", "turns": [{"user": "Bị sốt cao, khớp gối sưng nóng."}]}]
    enc = _bow(["allopurinol", "liều", "thận", "sốt"])
    pairs = near_pairs(train, ev, encode=enc)
    got = {(p["train_id"], p["eval_id"], p["kind"]) for p in pairs}
    assert ("t1", "e1", "chữ") in got and ("t1", "e1", "nghĩa") in got
    assert ("t1", "e2", "nghĩa") in got                        # cùng ý nhưng chữ khác: lớp chữ bỏ sót
    assert ("t1", "e2", "chữ") not in got
    assert not any(p["eval_id"] == "e3" or p["train_id"] == "t2" for p in pairs)
    assert {p["kind"] for p in near_pairs(train, ev)} == {"chữ"}   # không có encoder: chỉ lớp chữ


def test_near_pairs_last_turn_rule_matches_pool_filter():
    # Câu hỏi cuối của dòng train trùng ý một lượt giữa của case đánh giá; cả hội thoại thì khác bối cảnh
    train = [{"id": "t", "turns": ["Tôi 60 tuổi, bị tiểu đường, huyết áp.", "Có nên bỏ bia hẳn không?"]}]
    ev = [{"case_id": "e", "turns": [{"user": "Nên bỏ bia hẳn không?"}, {"user": "Acid uric mục tiêu là bao nhiêu?"},
                                     {"user": "Thuốc hạ acid uric uống bao lâu?"}]}]
    enc = _bow(["bia", "bỏ hẳn", "tiểu đường", "huyết áp", "acid uric", "thuốc"])
    kinds = {p["kind"] for p in near_pairs(train, ev, encode=enc)}
    assert "lượt cuối" in kinds and "nghĩa" not in kinds
