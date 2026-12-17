"""Build the standalone offline notebook using the local frozen V3 notebook as input."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import zlib
from collections import Counter
from pathlib import Path

from merit_paraphrase_rules import redistribute_styles

ROOT = Path(__file__).resolve().parents[1] / "outputs"
SOURCE = ROOT / "merit_v3/merit-300-new-72-recheck-v3.ipynb"
OUT = ROOT / "merit_v4"


def build() -> None:
    notebook = json.loads(SOURCE.read_text(encoding="utf8"))
    cells = notebook["cells"]
    code = ["".join(c["source"]) for c in cells]

    def replace(index: int, old: str, new: str) -> None:
        if code[index].count(old) != 1:
            raise ValueError(f"Unexpected V3 template in cell {index}: {old[:50]}")
        code[index] = code[index].replace(old, new)

    encoded, checksum = re.search(r"payload = unpack\('([^']+)', '([^']+)'\)", code[3]).groups()
    raw = zlib.decompress(base64.b64decode(encoded))
    if hashlib.sha256(raw).hexdigest() != checksum:
        raise ValueError("Unexpected input hash")
    data = json.loads(raw)
    redistribute_styles(data["rows"])
    fresh = [r for r in data["rows"] if "candidate" not in r]
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()
    replace(3, encoded, base64.b64encode(zlib.compress(raw, 9)).decode())
    replace(3, checksum, hashlib.sha256(raw).hexdigest())
    replace(0, "MERIT V3", "MERIT V4")
    code[0] += """

300 câu mới gồm 75 mô tả, 75 hội thoại, 75 mệnh lệnh, 60 câu hỏi và 15 câu sửa sát bản gốc.
Giữ 72 câu cũ để đối chiếu. Không dùng cache V3. Có thể thử MODE='controls' trước khi chạy mixed372.
Cảnh báo từ vựng chuyển câu được model chấm PASS sang UNCERTAIN để sửa hoặc duyệt lại."""
    replace(1, "merit_v3_", "merit_v4_")
    replace(15, "merit_v3.py", "merit_v4.py")
    rules = Path(__file__).with_name("merit_paraphrase_rules.py").read_text(encoding="utf8")
    rules = rules[rules.index("def checked_reference"):]
    replace(7, "def canonical(", rules + "\n\ndef canonical(")
    replace(7, 'require(len(rows)==', '''require(Counter(r["style"] for r in fresh)==dict(
        description=75, conversational=75, imperative=75, question=60, minimal=15), "Style quota")
    require(len(rows)==''')
    replace(7, "reference=S,", 'reference=enum("", *tags(3), "REF1", "REF2", "REF3"),')
    replace(7, "tag or empty string if unbound.", 'bracketed tag such as [REF1] or [REF2], never REF1, or "" if unbound.')
    replace(7, 'require(tag in refs(text) and tag in quote, "Binding evidence")',
            'a["reference"] = tag = checked_reference(tag, quote, text)')
    replace(7, '"Missing reference"', '"Include every [REFn] as a reference with its matching attribute in the quoted span."')
    replace(7, "Keep keywords compact, conversational first-person",
            "Use natural syntax, never a keyword list. Keep conversational first-person")
    replace(7, " Keywords may be fragments.", " Prefer connected natural language.")
    replace(7, "def validate_json(", '''for role in ("generate", "repair", "compare", "critic"):
    PROMPTS[role] += FIDELITY


def validate_json(''')
    replace(11, 'if x and j["source_facts"]:', '''if not x:
            j["cpu"]="Candidate extraction failed"
        if x and j["source_facts"]:''')
    replace(11, '    good=[j for j in ready', '''    for j in ready:
        warnings = fidelity_warnings(j["source"], j["candidate"])
        if warnings:
            j["warnings"] = warnings
            if j["semantic"] == "PASS":
                j.update(model_semantic="PASS", semantic="UNCERTAIN", cpu=" ".join(warnings))
        if j["semantic"] == "ERROR":
            j["cpu"] = "Missing valid " + " and ".join(
                key for key in ("comparison", "critic") if not j[key])
    good=[j for j in ready''')
    replace(11, '        if q:\n', '''        if not q:
            j["cpu"]="Quality rating failed"
        if q:
''')
    replace(11, '    pending=rows', '''    pending=[]
    for r in rows:
        if extracted[r["id"]]:
            pending.append(r)
        else:
            audit.append(dict(id=r["id"], source=r["source"], style=r["style"],
                              candidate=r.get("candidate", ""), source_facts=None,
                              cid="original" if fixed else None, step=0, semantic="ERROR",
                              action="NEEDS_REVIEW", cpu="Source extraction failed"))''')
    replace(11, 'if not gen or not j["source_facts"]:', 'if not gen:')
    replace(11, '"Missing model response"', '"Repair failed" if step else "Generation failed"')
    replace(11, 'candidate=final["candidate"],semantic=', '''style=r["style"], diagnostic=final.get("cpu"), warnings=final.get("warnings", []),
                    candidate=final["candidate"],semantic=''')
    replace(18, "        new_ids=", """        report['new300_by_style'] = {
            style: measure([r for r in rows if r['group']=='new300' and r['style']==style], {})
            for style in sorted({r['style'] for r in rows if r['group']=='new300'})}
        report['technical_errors'] = dict(Counter(
            r['diagnostic'] for r in rows if r['semantic']=='ERROR'))
        new_ids=""")
    replace(13, "        def test_decisions", '''        def test_bindings(self) -> None:
            text = "Shoes in [REF1] color and [REF2] style"
            obj = dict(category="shoes", category_span="Shoes", constraints=[
                dict(attribute="color", reference="REF1", span="[REF1] color"),
                dict(attribute="style", reference="[REF2]", span="[REF2] style")])
            self.assertEqual(facts(obj, text, "S")["S1"]["reference"], "[REF1]")
            for tag in ["REF2", "[REF2]", "ref1", "REF10", "1", ""]:
                obj["constraints"][0]["reference"] = tag
                with self.assertRaises(ValueError):
                    facts(obj, text, "S")

        def test_warning_blocks_auto_accept(self) -> None:
            class Optimistic:
                def ask(self, role: str, payloads: list) -> list:
                    if role == "extract":
                        return [dict(category="cloth", category_span="cloth", constraints=[
                            dict(attribute="sleeves", reference="REF1", span="sleeves of [REF1]")])
                                for _ in payloads]
                    if role == "compare":
                        return [dict(checks=[dict(status="PASS")]) for _ in payloads]
                    if role == "critic":
                        return [dict(verdict="PASS") for _ in payloads]
                    if payloads:
                        raise AssertionError(role)
                    return []
            row = dict(id="sample", file="unit", style="description", refs=["image"],
                       source="Find a product of cloth with sleeves of [REF1]",
                       candidate="A piece of cloth with sleeves of [REF1]")
            batch, audit = run_batch(Optimistic(), [row], True, "three")
            self.assertEqual(audit[0]["model_semantic"], "PASS")
            self.assertEqual(batch[0]["semantic"], "UNCERTAIN")
            self.assertTrue(batch[0]["needs_review"])

        def test_no_generation_without_source(self) -> None:
            class Broken:
                def ask(self, role: str, payloads: list) -> list:
                    if role != "extract":
                        raise AssertionError(role)
                    return [None] * len(payloads)
            row = dict(id="sample", file="unit", style="imperative", source="Query")
            for fixed in (True, False):
                batch, audit = run_batch(Broken(), [dict(row, candidate="Original") if fixed else row], fixed, "three")
                self.assertEqual(batch[0]["candidate"], "Original" if fixed else "")
                self.assertTrue(batch[0]["needs_review"])
                self.assertEqual(audit[0]["cpu"], "Source extraction failed")

        def test_decisions''')
    # Recreate the linker setup from the successful Kaggle runtime.
    replace(16, "    env = Path('/tmp')", '''    import ctypes
    ctypes.CDLL("libcuda.so.1")
    driver = next(Path(line.split()[-1]) for line in Path("/proc/self/maps").read_text().splitlines()
                  if "/libcuda.so." in line and Path(line.split()[-1]).is_file())
    folder = Path("/tmp") / (work.name + "_cuda")
    folder.mkdir(exist_ok=True)
    link = folder / "libcuda.so"
    if not link.exists():
        link.symlink_to(driver)
    for name in ("LIBRARY_PATH", "LD_LIBRARY_PATH"):
        os.environ[name] = os.pathsep.join(filter(None, (str(folder), os.environ.get(name))))
    (work / "cuda_linker.json").write_text(json.dumps(dict(loaded_driver=str(driver), link=str(link))))
    env = Path('/tmp')''')
    for cell, source in zip(cells, code, strict=True):
        if cell["cell_type"] == "code":
            compile(source, "notebook", "exec")
            cell.update(outputs=[], execution_count=None)
        cell["source"] = source.splitlines(keepends=True)
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / "merit-300-new-72-recheck-v4.ipynb"
    target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf8")
    (OUT / "new300.jsonl").write_text("".join(json.dumps(r) + "\n" for r in fresh), encoding="utf8")
    print(target, Counter(r["style"] for r in fresh))


if __name__ == "__main__":
    build()
