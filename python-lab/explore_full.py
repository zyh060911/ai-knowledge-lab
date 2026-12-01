"""在完整 DDXPlus 测试集中寻找未进入课程子集、且有推导价值的病例。"""
import ast
import csv
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import age_group, load_dataset
from bayes import estimate_network, infer
from tree import build_tree, predict

BASE = Path(__file__).resolve().parents[2]
CODES = ["E_181", "E_97", "E_201", "E_77", "E_66", "E_94", "E_50", "E_144",
         "E_161", "E_88", "E_219", "E_214", "E_79", "E_123", "E_222", "E_41"]
DISEASES = ["URTI", "Bronchitis", "Pneumonia", "Influenza", "Allergic sinusitis"]
CODE_MAP = {"URTI": "urti", "Bronchitis": "bron", "Pneumonia": "pneu",
            "Influenza": "flu", "Allergic sinusitis": "sinu"}
KEYS = {code: name for code, name, _ in [
    ("E_181", "鼻塞/流涕", "symptom"), ("E_97", "咽痛", "symptom"),
    ("E_201", "咳嗽", "symptom"), ("E_77", "咳痰", "symptom"),
    ("E_66", "呼吸困难", "symptom"), ("E_94", "寒战", "symptom"),
    ("E_50", "多汗", "symptom"), ("E_144", "肌肉酸痛", "symptom"),
    ("E_161", "食欲下降", "symptom"), ("E_88", "乏力", "symptom"),
    ("E_219", "夜间加重", "symptom"), ("E_214", "喘鸣", "symptom"),
    ("E_79", "吸烟", "risk"), ("E_123", "COPD 史", "risk"),
    ("E_222", "二手烟", "risk"), ("E_41", "接触史", "risk")]}

train, course_test, features, labels = load_dataset()
bn = estimate_network(train, features, labels)
tree = build_tree(train, dict(features, age="年龄段", sex="性别"), max_depth=4, min_leaf=8)

# 课程子集 test 的签名，用于排除已经用过的病例
raw = json.loads(Path(BASE / "my-knowledge-lab" / "data" / "ddxplus.js")
                 .read_text(encoding="utf-8").partition("window.DDXPLUS =")[2]
                 .strip().removesuffix(";"))
used = {(age, sex, label, mask) for age, sex, label, mask in raw["test"]}

candidates = []
stats = {"in_diseases": 0, "fresh": 0, "both_right": 0, "bn_only": 0,
         "tree_only": 0, "both_wrong": 0}
path = BASE / "ddxplus-raw" / "test.csv"
with io.open(path, newline="", encoding="utf-8") as f:
    for lineno, row in enumerate(csv.DictReader(f)):
        p = row["PATHOLOGY"]
        if p not in DISEASES:
            continue
        stats["in_diseases"] += 1
        try:
            evs = set(ast.literal_eval(row["EVIDENCES"]))
            age = max(0, min(110, int(round(float(row["AGE"])))))
        except Exception:
            continue
        sex = 1 if row["SEX"] == "M" else 0
        mask = 0
        for i, code in enumerate(CODES):
            if code in evs:
                mask |= 1 << i
        if (age, sex, DISEASES.index(p), mask) in used:
            continue
        stats["fresh"] += 1
        evidence = {code: (mask >> i) & 1 for i, code in enumerate(features)}
        x = dict(evidence)
        x.update(age=age_group(age), sex="男" if sex else "女")
        posterior, _, _ = infer(bn, "Disease", evidence)
        pred = predict(tree, x)
        bn_top = posterior[0][0]
        tree_label = pred["label"]
        gold = CODE_MAP[p]
        bn_ok, tree_ok = bn_top == gold, tree_label == gold
        if bn_ok and tree_ok:
            stats["both_right"] += 1
        elif bn_ok:
            stats["bn_only"] += 1
        elif tree_ok:
            stats["tree_only"] += 1
        else:
            stats["both_wrong"] += 1
        if bn_ok != tree_ok:
            positives = [KEYS[c] for c in CODES if c in evs]
            candidates.append({
                "lineno": lineno, "age": age, "sex": "男" if sex else "女",
                "gold": gold, "bn_top": bn_top, "bn_prob": round(posterior[0][1], 4),
                "tree": tree_label, "tree_path": pred["path"],
                "positives": positives, "n_positive": len(positives),
                "posterior": [[k, round(v, 4)] for k, v in posterior],
            })

print("stats", stats)
print("分歧候选数", len(candidates))
candidates.sort(key=lambda c: (-c["n_positive"], -abs(c["bn_prob"] - 0.5)))
for c in candidates[:25]:
    print(c["lineno"], c["age"], c["sex"], "gold=", c["gold"],
          "bn=", c["bn_top"], c["bn_prob"], "tree=", c["tree"],
          "n=", c["n_positive"], "ev=", "/".join(c["positives"][:8]))
Path(BASE / "my-knowledge-lab" / "full_candidates.json").write_text(
    json.dumps(candidates, ensure_ascii=False, indent=2), encoding="utf-8")
print("saved full_candidates.json")
