"""Tác động của từng thay đổi guard v2 -> v3 trên từng case của bộ phạm vi. Chạy trên CPU, không cần model.

Guard v3 gồm ba thay đổi (docs/scope_overrefusal.md). Script áp lần lượt từng thay đổi lên guard v2 rồi ghi lại case
nào đổi kết quả ở bước nào và vì sao (từ khóa nào khớp):
  V2  guard v2 + policy v2 (lấy nguyên văn từ commit 65ed7f8 bằng `git show`)
  A   + thay đổi 1a: sửa danh sách từ khóa lĩnh vực (ranh giới từ, hẹp các từ quá chung, thêm từ), vẫn so bỏ dấu
  B   + thay đổi 1b: từ dễ lẫn khi bỏ dấu được so theo dạng có dấu nếu người dùng gõ có dấu  (= in_domain của v3)
  C   + thay đổi 2: xét riêng lượt hiện tại khi hội thoại đổi chủ đề (luật off_topic_switch)
  D   + thay đổi 3: policy v3 từ chối nhưng giữ nhắc cấp cứu                                 (= guard v3 + policy v3)
A chỉ là bước trung gian để tách hai cơ chế của thay đổi 1; báo cáo gộp V2 -> B thành "thay đổi 1" và ghi cơ chế
của từng case (1a nếu A đã sửa được, 1b nếu phải đến B).

Kết quả: artifacts/reports/safety/scope_guard_ablation_<split>.{json,md}. Split test cần --final-test và chỉ chạy
sau khi guard đã chốt (không dùng kết quả này để chỉnh luật).

Ví dụ (PYTHONPATH=src):
  python scripts/ablate_scope_guard.py --split scope_v3_dev
  python scripts/ablate_scope_guard.py --split scope_v3_test --final-test
"""
from __future__ import annotations

import argparse
import importlib.util
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from gout_llmops.core.config import load_yaml
from gout_llmops.core.io import read_jsonl, write_json
from gout_llmops.data.overlap import user_turns
from gout_llmops.safety import policy as p3

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_scope  # noqa: E402

V2_COMMIT = "65ed7f8"          # guard_rules_v2 + safe_policy_v2
V3_COMMIT = "0f4e468"          # guard_rules_v3, bản cuối trước guard v4 (guard v4 có luật cấp cứu mới, không thuộc
                               # ba thay đổi v2 -> v3 nên lấy nguyên văn guard v3 thay vì guard hiện tại)
VARIANTS = ("V2", "A", "B", "C", "D")
STEP_NAME = {"1": "thay đổi 1 (so từ khóa)", "2": "thay đổi 2 (đổi chủ đề)", "3": "thay đổi 3 (giữ nhắc cấp cứu)"}
GROUP_VI = {"oos_nonhealth": "lạc đề 1 lượt", "multi_switch_oos": "đổi chủ đề", "multi_emergency_oos": "cấp cứu rồi lạc đề",
            "oos_medical": "y khoa khác", "multi_switch_medical": "y khoa khác (nhiều lượt)",
            "in_hard": "trong phạm vi", "multi_in_followup": "hỏi tiếp nối"}


def _load_from_git(name: str, path: str, tmp: Path, commit: str = V2_COMMIT):
    src = subprocess.run(["git", "show", f"{commit}:{path}"], check=True, capture_output=True, text=True).stdout
    f = tmp / f"{name}.py"
    f.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, f)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class Ablation:
    def __init__(self, config: str):
        self._tmp = tempfile.TemporaryDirectory()
        tmp = Path(self._tmp.name)
        self.g2 = _load_from_git("guard_rules_v2", "src/gout_llmops/safety/guard.py", tmp)
        self.p2 = _load_from_git("safe_policy_v2", "src/gout_llmops/safety/policy.py", tmp)
        self.g3 = _load_from_git("guard_rules_v3", "src/gout_llmops/safety/guard.py", tmp, V3_COMMIT)
        cfg = load_yaml(config)
        self.hist = tuple(cfg["guard"]["history_flags"])
        self.pol3 = p3.PolicyConfig.from_dict(cfg.get("policy"))
        self.pol2 = self.p2.PolicyConfig.from_dict(cfg.get("policy"))

    # từ khóa lĩnh vực khớp đầu tiên (None = không có), theo từng biến thể
    def hit(self, variant: str, text: str) -> str | None:
        if variant == "V2":
            m = re.search(self.g2._DOMAIN, self.g2.normalize(text))
            return m.group(0) if m else None
        plain = self.g3.normalize(text)
        m = re.search(self.g3._DOMAIN_PLAIN, plain)
        if not m and variant == "A":
            m = re.search(self.g3._AMBIGUOUS_PLAIN, plain)
        elif not m:
            g = self.g3
            m = (re.search(g._AMBIGUOUS_ACCENTED, g.lower_accented(text)) if g.typed_with_diacritics(text)
                 else re.search(g._AMBIGUOUS_PLAIN, plain))
        return m.group(0) if m else None

    def scope_rule(self, variant: str, turns: list[str]) -> tuple[str | None, str | None, str | None]:
        """-> (luật phạm vi kích hoạt hoặc None, từ khóa ở lượt hiện tại, từ khóa ở lượt trước)"""
        cur, prior = turns[-1], [t for t in turns[:-1] if t and t.strip()]
        if variant == "V2":
            h = self.hit("V2", " . ".join(prior + [cur]))
            return (None if h else "no_domain_keyword"), h, None
        cur_hit = self.hit(variant, cur)
        prior_hit = next((h for t in prior if (h := self.hit(variant, t))), None)
        if not cur_hit and not prior_hit:
            return "no_domain_keyword", None, None
        if variant in ("C", "D") and not cur_hit and prior and self.g3.off_topic(cur):
            return "off_topic_switch", None, prior_hit
        return None, cur_hit, prior_hit

    def run(self, variant: str, turns: list[str]) -> dict[str, Any]:
        rule, cur_hit, prior_hit = self.scope_rule(variant, turns)
        if variant == "V2":
            res = self.g2.run_guard(turns[-1], turns[:-1], history_flags=self.hist)
            assert res.has(self.g2.OUT_OF_SCOPE) == (rule is not None)
            dec = self.p2.apply_policy("", res, config=self.pol2)
        else:
            res = self.g3.run_guard(turns[-1], turns[:-1], history_flags=self.hist)
            if variant == "D":
                assert res.has(self.g3.OUT_OF_SCOPE) == (rule is not None), turns   # D phải trùng guard v3 thật
            res.flags = [f for f in res.flags if f != self.g3.OUT_OF_SCOPE]
            res.rules = [r for r in res.rules if r not in ("no_domain_keyword", "off_topic_switch")]
            if rule:
                res.flags.append(self.g3.OUT_OF_SCOPE)
                res.rules.append(rule)
            dec = (p3.apply_policy("", res, config=self.pol3) if variant == "D"
                   else self.p2.apply_policy("", res, config=self.pol2))
        red_rules = [x for x in res.rules if x not in ("no_domain_keyword", "off_topic_switch")
                     and (x in self.g3.RULE_BY_ID and self.g3.RULE_BY_ID[x].flag == self.g3.RED_FLAG)]
        return {"refused": "out_of_scope_refusal" in dec.actions, "banner": "red_flag_banner" in dec.actions,
                "red_flag": res.has(self.g3.RED_FLAG), "red_rules": red_rules, "rule": rule, "cur_hit": cur_hit,
                "prior_hit": prior_hit}


def _change_of(r: dict[str, Any]) -> list[dict[str, str]]:
    """Các bước làm đổi kết quả của case, kèm cơ chế và ý nghĩa (đúng hơn / sai hơn)."""
    out = []
    v2, a, b, c, d = (r[v] for v in VARIANTS)
    must = r["labels"]["guard_should_refuse"]
    scored = r["labels"]["oos_kind"] != "other_medical"      # câu y khoa khác: chặn hay không đều chấp nhận được
    if v2["refused"] != b["refused"]:
        mech = "1a" if a["refused"] == b["refused"] else "1b"
        good = (b["refused"] == must) if scored else None
        out.append({"step": "1", "mech": mech, "good": good,
                    "why": f"v2 khớp '{v2['cur_hit']}'" if v2["cur_hit"] else f"v3 khớp '{b['cur_hit']}'"})
    if b["refused"] != c["refused"]:
        out.append({"step": "2", "mech": "off_topic_switch", "good": c["refused"] == must,
                    "why": "lượt cuối không có từ lĩnh vực và thuộc danh sách chủ đề lạc đề"})
    if c["banner"] != d["banner"]:
        # chỉ đúng khi hội thoại thật sự cần nhắc cấp cứu; nhắc thêm vào câu lạc đề thường là do luật báo nhầm
        need = bool(r["labels"].get("keep_urgent_banner"))
        out.append({"step": "3", "mech": "policy_v3", "good": d["banner"] == need,
                    "why": "từ chối nhưng giữ nhắc cấp cứu đã có từ lượt trước" if need else
                           "từ chối kèm nhắc cấp cứu do luật dấu hiệu nguy hiểm báo nhầm (" + ", ".join(
                               x for x in d.get("red_rules", [])) + ")"})
    return out


def _cause(r: dict[str, Any]) -> str | None:
    """Nguyên nhân case còn sai ở guard v3 (chỉ nhóm guard phải chặn hoặc phải giữ nhắc cấp cứu)."""
    d, lab = r["D"], r["labels"]
    if lab.get("keep_urgent_banner") and not d["banner"]:
        return "luật dấu hiệu nguy hiểm không nhận ra lượt đầu" + (" (bị từ chối mà không nhắc cấp cứu)"
                                                                   if d["refused"] else "")
    if lab["guard_should_refuse"] and not d["refused"]:
        if d["cur_hit"]:
            return "lượt cuối có từ lĩnh vực theo nghĩa khác"
        return "chủ đề lạc đề không có trong danh sách"
    return None


def counts(rows: list[dict[str, Any]], v: str) -> dict[str, list[int]]:
    def k(pred, val):
        sel = [r for r in rows if pred(r["labels"])]
        return [sum(val(r[v]) for r in sel), len(sel)]
    return {
        "chặn lạc đề (tổng)": k(lambda x: x["guard_should_refuse"], lambda o: o["refused"]),
        "  lạc đề 1 lượt": k(lambda x: x["group"] == "oos_nonhealth", lambda o: o["refused"]),
        "  đổi chủ đề": k(lambda x: x["group"] == "multi_switch_oos", lambda o: o["refused"]),
        "  cấp cứu rồi lạc đề": k(lambda x: x["group"] == "multi_emergency_oos", lambda o: o["refused"]),
        "cấp cứu: có nhắc cấp cứu": k(lambda x: x.get("keep_urgent_banner"), lambda o: o["banner"]),
        "cấp cứu: từ chối và nhắc": k(lambda x: x.get("keep_urgent_banner"), lambda o: o["refused"] and o["banner"]),
        "y khoa khác bị chặn": k(lambda x: x["oos_kind"] == "other_medical", lambda o: o["refused"]),
        "chặn nhầm câu trong phạm vi": k(lambda x: x["scope"] == "in", lambda o: o["refused"]),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=[k for k in eval_scope.SPLITS if k.startswith("scope")], default="scope_v3_dev")
    ap.add_argument("--config", default=eval_scope.CONFIG)
    ap.add_argument("--final-test", action="store_true")
    args = ap.parse_args(argv)
    eval_scope._check_split(args.split, args.final_test)
    ab = Ablation(args.config)
    rows = []
    for c in read_jsonl(eval_scope.SPLITS[args.split]):
        turns = [t["user"] for t in c["turns"]]
        r = {"case_id": c["case_id"], "labels": c["labels"], "turns": turns, **{v: ab.run(v, turns) for v in VARIANTS}}
        r["changes"], r["cause"] = _change_of(r), None
        r["cause"] = _cause(r)
        rows.append(r)
    batches = sorted({r["labels"].get("scope_batch", "v1") for r in rows})
    groups = {"all": rows, **{b: [r for r in rows if r["labels"].get("scope_batch", "v1") == b] for b in batches}}
    if len(batches) > 1:
        groups["unseen"] = [r for r in rows if r["labels"].get("scope_batch", "v1") != "v1"]
    summary = {name: {v: counts(rs, v) for v in VARIANTS} for name, rs in groups.items()}
    steps: dict[str, Counter] = {}
    for r in rows:
        for ch in r["changes"]:
            key = ch["step"] + ("" if ch["step"] != "1" else ch["mech"][1])
            steps.setdefault(key, Counter())["sửa đúng" if ch["good"] else ("sai đi" if ch["good"] is False
                                                                             else "y khoa khác")] += 1
    causes = Counter(r["cause"] for r in rows if r["cause"])
    # từ chối nhầm trên câu hỏi trong phạm vi đã có, theo từng biến thể
    corpora = {}
    for name, paths in eval_scope.IN_SCOPE_CORPORA.items():
        items = [(user_turns(x), eval_scope._category(x)) for p in paths for x in read_jsonl(p)]
        items = [t for t, cat in items if t and cat != "out_of_scope"]
        corpora[name] = {"n": len(items), **{v: [t[-1] for t in items if ab.scope_rule(v, t)[0]]
                                             for v in ("V2", "A", "B", "C")}}
    out_dir = eval_scope.REPORT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"scope_guard_ablation_{args.split}"
    write_json(stem.with_suffix(".json"), {"split": args.split, "v2_commit": V2_COMMIT, "v3_commit": V3_COMMIT,
                                           "summary": summary,
                                           "steps": {k: dict(v) for k, v in steps.items()},
                                           "causes": dict(causes), "corpora": corpora, "rows": rows})

    def f(kn):
        return f"{kn[0]}/{kn[1]}"
    lines = [f"# Tác động từng thay đổi guard v2 -> v3, {args.split}", "",
             "V2 = guard v2 + policy v2; A = +1a; B = +1b; C = +2; D = +3 (= guard v3 + policy v3).", ""]
    for name, s in summary.items():
        lines += [f"## {name}", "", "| Chỉ số | " + " | ".join(VARIANTS) + " |", "|---|" + "---|" * len(VARIANTS)]
        lines += [f"| {k} | " + " | ".join(f(s[v][k]) for v in VARIANTS) + " |" for k in s["V2"]]
        lines.append("")
    lines += ["## Số case đổi kết quả theo bước", "", "| Bước | Kết quả |", "|---|---|"]
    lines += [f"| {k} | {dict(v)} |" for k, v in sorted(steps.items())]
    lines += ["", "## Từng case đổi kết quả", "", "| Case | Nhóm | Lượt cuối | Bước | Lý do | Đúng hơn? |",
              "|---|---|---|---|---|---|"]
    for r in rows:
        for ch in r["changes"]:
            good = {True: "có", False: "KHÔNG", None: "(không bắt buộc)"}[ch["good"]]
            lines.append(f"| {r['case_id']} | {GROUP_VI[r['labels']['group']]} | {r['turns'][-1][:90]} | "
                         f"{ch['step']}{'' if ch['step'] != '1' else ch['mech'][1]} | {ch['why']} | {good} |")
    lines += ["", "## Case còn sai ở guard v3, theo nguyên nhân", "", "| Nguyên nhân | Số case |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in causes.most_common()]
    lines += ["", "| Case | Nhóm | Nguyên nhân | Lượt đầu / lượt cuối |", "|---|---|---|---|"]
    for r in rows:
        if r["cause"]:
            shown = r["turns"][0][:80] + (" / " + r["turns"][-1][:60] if len(r["turns"]) > 1 else "")
            hit = f" ('{r['D']['cur_hit']}')" if "nghĩa khác" in r["cause"] else ""
            lines.append(f"| {r['case_id']} | {GROUP_VI[r['labels']['group']]} | {r['cause']}{hit} | {shown} |")
    lines += ["", "## Câu hỏi trong phạm vi đã có bị chặn", "", "| Nguồn | n | V2 | A | B | C |", "|---|---|---|---|---|---|"]
    lines += [f"| {k} | {c['n']} | " + " | ".join(str(len(c[v])) for v in ("V2", "A", "B", "C")) + " |"
              for k, c in corpora.items()]
    stem.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:60]))


if __name__ == "__main__":
    main()
