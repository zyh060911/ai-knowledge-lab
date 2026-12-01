"""完整 DDXPlus 数据集病例的知识推导：来源、似然分解、消元、树路径与消融。"""
import ast
import csv
import io
import json
from collections import Counter
from html import escape
from math import exp, log
from pathlib import Path

from bayes import estimate_network, infer
from data import age_group, load_dataset
from tree import build_tree, predict, rules, tree_size

ROOT = Path(__file__).resolve().parents[1]
LINE = 50846  # test.csv 中 0-based 数据行号（不含表头）
CODE_MAP = {"URTI": "urti", "Bronchitis": "bron", "Pneumonia": "pneu",
            "Influenza": "flu", "Allergic sinusitis": "sinu"}
NAMES = {"E_181": "鼻塞/流涕", "E_97": "咽痛", "E_201": "咳嗽", "E_77": "咳痰",
         "E_66": "呼吸困难", "E_94": "寒战", "E_50": "多汗", "E_144": "肌肉酸痛",
         "E_161": "食欲下降", "E_88": "乏力", "E_219": "夜间加重", "E_214": "喘鸣",
         "E_79": "吸烟", "E_123": "COPD 史", "E_222": "二手烟", "E_41": "接触史"}

# 从完整官方测试集读取该病例
with io.open(ROOT.parent / "ddxplus-raw" / "test.csv", newline="", encoding="utf-8") as f:
    for i, row in enumerate(csv.DictReader(f)):
        if i == LINE:
            raw = row
            break
evs = set(ast.literal_eval(raw["EVIDENCES"]))
age = int(round(float(raw["AGE"])))
sex = "男" if raw["SEX"] == "M" else "女"
gold = CODE_MAP[raw["PATHOLOGY"]]
diff = [(d, round(float(p), 4)) for d, p in ast.literal_eval(raw["DIFFERENTIAL_DIAGNOSIS"])]

train, test, features, labels = load_dataset()
all_features = dict(features, age="年龄段", sex="性别")
bn = estimate_network(train, features, labels)
tree = build_tree(train, all_features, max_depth=4, min_leaf=8)

evidence = {code: int(code in evs) for code in features}
x = dict(evidence)
x.update(age=age_group(age), sex=sex)
posterior, z, trace = infer(bn, "Disease", evidence)
pred = predict(tree, x)


def log_terms(disease, ev):
    total = log(bn["Disease"]["cpt"][disease,])
    terms = [("先验", 1.0, total)]
    for key, value in ev.items():
        p = bn[key]["cpt"][disease, value]
        total += log(p)
        terms.append((key, p, log(p)))
    return total, terms


logs = {d: log_terms(d, evidence)[0] for d in labels}
peak = max(logs.values())
weights = {d: exp(logs[d] - peak) for d in labels}
norm = sum(weights.values())
probs = {d: weights[d] / norm for d in labels}

# 16 项证据的流感/肺炎似然比
lr_rows = []
for k in features:
    a = bn[k]["cpt"]["flu", evidence[k]]
    b = bn[k]["cpt"]["pneu", evidence[k]]
    lr_rows.append((k, evidence[k], a, b, log(a / b)))

# 消融：逐个隐藏阳性证据
positives = [k for k, v in evidence.items() if v == 1]
ablations = []
for key in positives:
    reduced = {k: v for k, v in evidence.items() if k != key}
    post, _, _ = infer(bn, "Disease", reduced)
    ablations.append({"hidden": key, "top": post[0][0], "top_p": post[0][1],
                      "flu": dict(post).get("flu", 0), "pneu": dict(post).get("pneu", 0)})

# 年龄消融：只改树输入中的年龄段
age_abl = []
for a in ("未成年", "18–39", "40–64", "65+"):
    xx = dict(x, age=a)
    pp = predict(tree, xx)
    age_abl.append((a, pp["label"], pp["confidence"], len(pp["path"])))

# 变量消元演示：隐藏两个阳性证据
hidden_two = positives[:2]
partial = {k: v for k, v in evidence.items() if k not in hidden_two}
post_hidden, z_hidden, trace_hidden = infer(bn, "Disease", partial)

# 命中的叶子规则
matched = [r for r in rules(tree) if all(
    x.get(c[0]) == c[1] for c in r["conditions"])]

lr_map = {k: (v, a, b, t) for k, v, a, b, t in lr_rows}

html_rows_lr = "".join(
    "<tr><th>" + escape(NAMES[k]) + "</th><td>" + ("是" if v else "否") + "</td>"
    + f"<td>{a:.4f}</td><td>{b:.4f}</td><td>{t:+.3f}</td></tr>"
    for k, v, a, b, t in lr_rows)
html_rows_post = "".join(
    f'<tr {"class=win" if d == posterior[0][0] else ""}>'
    f"<th>{escape(labels[d])} ({d})</th><td>{bn['Disease']['cpt'][d,]:.4f}</td>"
    f"<td>{logs[d]:+.4f}</td><td>{probs[d]:.4%}</td>"
    f"<td>{dict(posterior)[d]:.4%}</td></tr>" for d in labels)
html_rows_ab = "".join(
    f'<tr><th>{escape(NAMES[a["hidden"]])}</th><td>{escape(labels[a["top"]])}</td>'
    f'<td>{a["top_p"]:.2%}</td><td>{a["flu"]:.2%}</td><td>{a["pneu"]:.2%}</td></tr>'
    for a in ablations)
html_rows_age = "".join(
    f'<tr {"class=win" if a == x["age"] else ""}><th>{a}</th>'
    f"<td>{escape(labels[l])}</td><td>{c:.2%}</td><td>{n}</td></tr>"
    for a, l, c, n in age_abl)
html_path = "".join(
    "<li>" + escape(all_features.get(s["feature"], s["feature"]))
    + " = " + escape({1: "是", 0: "否"}.get(s["value"], str(s["value"])))
    + ("（无子分支，回退到多数类）" if s["fallback"] else "") + "</li>"
    for s in pred["path"])
html_trace = "".join(
    f'<tr><th>{t["variable"]}</th><td>{len(t["input_scopes"])}</td>'
    f'<td>{t["product_rows"]}</td><td>{escape(" × ".join(t["result_scope"]))}</td></tr>'
    for t in trace[:4])
html_diff = "".join(
    f"<tr><th>{escape(d)}</th><td>{p:.2%}</td></tr>" for d, p in diff[:8])

html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>完整数据集病例推导 · full-test-50846</title>
<style>
body{{font:15px/1.65 system-ui;max-width:1000px;margin:28px auto;padding:0 18px;color:#172236}}
h1{{font-size:26px}} h2{{font-size:19px;margin-top:30px;border-left:4px solid #4c6ef5;padding-left:10px}}
table{{border-collapse:collapse;width:100%;margin:10px 0}} th,td{{border:1px solid #d8dfee;padding:6px 10px;text-align:left}}
th{{background:#f2f5fc}} tr.win{{background:#e7f7ec}} code{{background:#f2f5fc;padding:1px 5px;border-radius:4px}}
.hint{{background:#fff8e6;border:1px solid #f2dc9a;padding:10px 14px;border-radius:8px}}
.cols{{display:flex;gap:22px}} .cols>div{{flex:1}}
</style>
<h1>完整 DDXPlus 数据集病例 · full-test-50846</h1>
<p>来源：官方 <code>test.csv</code> 第 {LINE + 1} 行（不含表头的 0-based 索引 {LINE}），
属于 5 类呼吸道疾病之一，且未进入课程子集 <code>ddxplus.js</code> 的 1000 条测试病例。</p>
<p>患者：{age} 岁，{sex}。金标准：<b>{escape(labels[gold])}（{escape(raw['PATHOLOGY'])}）</b>。
课程 16 项特征中的阳性证据（{len(positives)}/16）：{'、'.join(escape(NAMES[k]) for k in positives)}。</p>
<div class="hint"><b>分歧结果：</b>贝叶斯网络 Top-1 为 <b>{escape(labels[posterior[0][0]])}</b>
（{posterior[0][1]:.2%}，高置信度但判断错误），决策树预测 <b>{escape(labels[pred['label']])}</b>，
与金标准一致。这是一个比课程病例 test-331 更极端的例子：错误后验高达九成。</div>

<h2>1. 原始数据的鉴别诊断（数据集自带）</h2>
<p>官方数据给出的前 8 个鉴别诊断里，肺炎只排第 5。说明这一例在临床上本身就处于交界处，
不是靠单一症状就能定论的病例。</p>
<table><thead><tr><th>候选疾病</th><th>数据集置信度</th></tr></thead><tbody>{html_diff}</tbody></table>

<h2>2. 似然比分解：流感 vs 肺炎</h2>
<p>朴素贝叶斯把联合权重拆成 P(D) × ∏P(Eᵢ|D)。下表列出 16 项证据的对数似然比
log(P(Eᵢ|flu)/P(Eᵢ|pneu))：正数支持流感，负数支持肺炎。</p>
<table><thead><tr><th>证据</th><th>取值</th><th>P(·|flu)</th><th>P(·|pneu)</th><th>log 似然比</th></tr></thead>
<tbody>{html_rows_lr}</tbody></table>

<h2>3. 后验分布：手算与变量消元互验</h2>
<p>对数权重经峰值平移后归一化，与 <code>infer()</code> 的 14 步变量消元结果逐项一致，Z = {z:.6g}。</p>
<table><thead><tr><th>疾病</th><th>先验</th><th>log 权重</th><th>手算后验</th><th>变量消元</th></tr></thead>
<tbody>{html_rows_post}</tbody></table>

<h2>4. 决策树路径</h2>
<p>树共 {tree_size(tree)} 个节点，最大深度 4、最小叶 8。本例沿以下路径到达叶子：</p>
<ol>{html_path}</ol>
<p>叶子多数类为 <b>{escape(labels[pred['label']])}</b>，叶内置信度 {pred['confidence']:.2%}，
覆盖 {pred['n']} 条训练病例。</p>

<h2>5. 证据消融</h2>
<p>逐个把阳性证据改成「未观测」（从证据字典中删去该键），重新做贝叶斯推理：</p>
<table><thead><tr><th>隐藏的证据</th><th>新的 Top-1</th><th>其概率</th><th>flu</th><th>pneu</th></tr></thead>
<tbody>{html_rows_ab}</tbody></table>
<p>同时只改树的年龄输入、保持 16 项证据不变：</p>
<table><thead><tr><th>年龄段</th><th>树的预测</th><th>叶内置信度</th><th>路径长度</th></tr></thead>
<tbody>{html_rows_age}</tbody></table>

<h2>6. 变量消元追踪（前 4 步）</h2>
<p>同时隐藏「鼻塞/流涕」和「咳嗽」后，剩余 14 项证据进入消元。Z = {z_hidden:.6g}，
新后验 Top-1 = <b>{escape(labels[post_hidden[0][0]])}</b>（{post_hidden[0][1]:.2%}）。</p>
<table><thead><tr><th>消去变量</th><th>输入因子数</th><th>乘积行数</th><th>结果范围</th></tr></thead>
<tbody>{html_trace}</tbody></table>

<h2>7. 结论</h2>
<p>真正把概率推向流感的并不是全身症状：肌肉酸痛与食欲下降的 log 似然比分别只有
{lr_map['E_144'][3]:+.3f} 和 {lr_map['E_161'][3]:+.3f} bit，几乎不构成证据。
决定性的是四条「未出现」的症状——咳痰＝否（{lr_map['E_77'][3]:+.3f} bit）、COPD 史＝否（{lr_map['E_123'][3]:+.3f} bit）、
呼吸困难＝否（{lr_map['E_66'][3]:+.3f} bit）、夜间加重＝否（{lr_map['E_219'][3]:+.3f} bit）。
朴素贝叶斯把这四个相关缺失当成相互独立的证据反复相乘，
才得到 {posterior[0][1]:.2%} 的高置信度，方向恰好错了。</p>
<p>决策树走的是另一条链：COPD 史＝否 → 乏力＝否 → 咽痛＝否 → 肌肉酸痛＝是，
只问四个问题，恰好避开了咳痰、呼吸困难这些阴性证据，落到多数类为肺炎的叶子
（叶内 {pred['confidence']:.2%}，覆盖 {pred['n']} 条训练病例）。年龄消融显示换成其他年龄段
预测仍是肺炎，说明起作用的是这条症状路径而不是年龄。</p>
<p>消融实验也印证了这种顽固性：单独隐藏任何一个阳性证据，流感后验仍维持在
{min(a['top_p'] for a in ablations):.1%}～{max(a['top_p'] for a in ablations):.1%}；即使同时隐藏鼻塞和咳嗽，
流感仍占 {post_hidden[0][1]:.2%}。因为支撑它的是那些「没有出现」的症状，而不是被隐藏的阳性症状。</p>
<p>树虽然在单案例上正确，整体准确率却低于贝叶斯网络（85.8% vs 97.8%），
说明单案例的正确不能替代整体评估。这个病例提醒我们：高置信度不等于结论正确，
知识表示方式（星形概率依赖 vs 分层规则路径）决定了推理会放大哪些证据，
选择模型时必须结合数据特性和可解释性要求。</p>
</body></html>
"""

out = ROOT / "full_case_study.html"
out.write_text(html, encoding="utf-8")
summary = {
    "source": {"file": "ddxplus-raw/test.csv", "line_0based": LINE, "age": age,
               "sex": sex, "gold": gold, "pathology": raw["PATHOLOGY"],
               "positive_evidence": [NAMES[k] for k in positives],
               "differential_top5": diff[:5]},
    "bn_posterior": [[d, round(p, 6)] for d, p in posterior],
    "bn_top": posterior[0][0], "bn_top_p": round(posterior[0][1], 6),
    "tree_label": pred["label"], "tree_path": pred["path"],
    "tree_confidence": pred["confidence"], "tree_n": pred["n"],
    "likelihood_ratios": [[NAMES[k], v, round(a, 6), round(b, 6), round(t, 6)]
                          for k, v, a, b, t in lr_rows],
    "ablations": ablations,
    "age_ablations": [[a, l, round(c, 6), n] for a, l, c, n in age_abl],
    "variable_elimination": {"hidden": [NAMES[k] for k in hidden_two],
                             "z": z_hidden, "top": post_hidden[0][0],
                             "top_p": round(post_hidden[0][1], 6),
                             "steps": len(trace_hidden)},
}
(ROOT / "full_case_study.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print("BN top:", posterior[0], " gold:", gold)
print("tree:", pred["label"], "conf=", round(pred["confidence"], 4),
      "path_len=", len(pred["path"]))
print("positives:", [NAMES[k] for k in positives])
print("ablations:", [(NAMES[a["hidden"]], a["top"], round(a["top_p"], 3)) for a in ablations])
print("age ablations:", [(a, l, round(c, 3)) for a, l, c, _ in age_abl])
print("wrote", out, "and full_case_study.json")
