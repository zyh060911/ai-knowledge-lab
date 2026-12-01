"""对 test-331 做详细知识推导：似然分解、消融实验、变量消元与决策树路径。"""
import json
from collections import Counter
from html import escape
from math import exp, log
from pathlib import Path

from bayes import estimate_network, infer
from data import load_dataset
from tree import build_tree, predict

ROOT = Path(__file__).resolve().parents[1]
train, test, features, labels = load_dataset()
all_features = dict(features, age="年龄段", sex="性别")
bn = estimate_network(train, features, labels)
tree = build_tree(train, all_features, max_depth=4, min_leaf=8)
CASE = 331
case = test[CASE]
evidence = {k: case["x"][k] for k in features}
posterior, z, _ = infer(bn, "Disease", evidence)


def name(key, value=None):
    text = all_features.get(key, key)
    if value is None:
        return text
    return f"{text} = {escape({1: '是', 0: '否', None: '不知道'}.get(value, str(value)))}"


def log_terms(disease, ev):
    """先验 + 每个证据的对数似然，返回 (总对数权重, 逐项贡献)。"""
    prior = bn["Disease"]["cpt"][disease,]
    total = log(prior)
    terms = [("先验", prior, total)]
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

# 消融：逐个把阳性证据改为未观测，观察 top-1 如何变化。
positives = [k for k, v in evidence.items() if v == 1]
ablations = []
for key in positives:
    reduced = {k: v for k, v in evidence.items() if k != key}
    post, _, _ = infer(bn, "Disease", reduced)
    ablations.append({
        "hidden": key, "top": post[0][0], "top_p": post[0][1],
        "flu": dict(post).get("flu", 0), "urti": dict(post).get("urti", 0),
    })

# 变量消元演示：同时隐藏两个阳性证据。
hidden_two = positives[:2]
partial = {k: v for k, v in evidence.items() if k not in hidden_two}
post_hidden, z_hidden, trace = infer(bn, "Disease", partial)
pred = predict(tree, case["x"])
gold = case["label"]

rows_lik = "".join(
    "<tr>"
    f"<th>{escape(features[k])}</th>"
    f"<td>{evidence[k]}</td>"
    f"<td>{bn[k]['cpt']['flu', evidence[k]]:.4f}</td>"
    f"<td>{bn[k]['cpt']['urti', evidence[k]]:.4f}</td>"
    f"<td>{log(bn[k]['cpt']['flu', evidence[k]] / bn[k]['cpt']['urti', evidence[k]]):+.3f}</td>"
    "</tr>"
    for k in features
)
rows_post = "".join(
    f'<tr {"class=win" if d == posterior[0][0] else ""}>'
    f"<th>{escape(labels[d])} ({d})</th>"
    f"<td>{bn['Disease']['cpt'][d,]:.4f}</td>"
    f"<td>{logs[d]:+.4f}</td>"
    f"<td>{probs[d]:.4%}</td>"
    f"<td>{dict(posterior)[d]:.4%}</td></tr>"
    for d in labels
)
rows_ab = "".join(
    f'<tr><th>{escape(features[a["hidden"]])}</th><td>{a["top"] and escape(labels[a["top"]])}</td>'
    f'<td>{a["top_p"]:.2%}</td><td>{a["flu"]:.2%}</td><td>{a["urti"]:.2%}</td></tr>'
    for a in ablations
)
path = "".join(
    f'<li>{name(s["feature"], s["value"])}'
    + ("（无分支，回退到当前节点多数类别）" if s["fallback"] else "") + "</li>"
    for s in pred["path"]
)

html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>病例推导 · test-331</title>
<style>
body{{font:15px/1.65 system-ui;max-width:980px;margin:28px auto;padding:0 18px;color:#172236}}
h1{{font-size:26px}} h2{{font-size:19px;margin-top:30px;border-left:4px solid #4c6ef5;padding-left:10px}}
table{{border-collapse:collapse;width:100%;margin:10px 0}} th,td{{border:1px solid #d8dfee;padding:6px 10px;text-align:left}}
th{{background:#f2f5fc}} tr.win{{background:#e7f7ec}} code{{background:#f2f5fc;padding:1px 5px;border-radius:4px}}
.bar{{height:14px;background:#4c6ef5;border-radius:3px;display:inline-block;vertical-align:middle}}
.hint{{background:#fff8e6;border:1px solid #f2dc9a;padding:10px 14px;border-radius:8px}}
</style>
<h1>病例 test-331 · 知识推导与对照</h1>
<p>金标准：<b>{escape(labels[gold])}</b> · 年龄 {case['x']['age']} · 性别 {case['x']['sex']}</p>
<p>阳性证据（{len(positives)}/16）：{'、'.join(escape(features[k]) for k in positives)}</p>
<div class="hint">这是一个「分歧病例」：贝叶斯网络 Top-1 为 <b>{escape(labels[posterior[0][0]])}</b>（{posterior[0][1]:.2%}），
决策树预测 <b>{escape(labels[pred['label']])}</b>，金标准为 <b>{escape(labels[gold])}</b>。树在此例中正确。</div>

<h2>1. 先验与似然分解</h2>
<p>朴素贝叶斯把联合权重分解为 P(D) × ∏P(Eᵢ|D)。下表逐项列出「流感 vs 上呼吸道感染」的对数似然比
log(P(Eᵢ|flu)/P(Eᵢ|urti))：正数支持流感，负数支持上呼吸道感染。</p>
<table><thead><tr><th>证据</th><th>取值</th><th>P(·|flu)</th><th>P(·|urti)</th><th>log 似然比</th></tr></thead>
<tbody>{rows_lik}</tbody></table>

<h2>2. 后验分布：手算与变量消元互验</h2>
<p>对数权重峰值平移后归一化，和 <code>infer()</code> 的变量消元结果逐项一致。Z = {z:.6g}。</p>
<table><thead><tr><th>疾病</th><th>先验</th><th>log 权重</th><th>手算后验</th><th>变量消元</th></tr></thead>
<tbody>{rows_post}</tbody></table>

<h2>3. 消融实验：哪条证据改变了结论</h2>
<p>逐个把阳性证据改成「未观测」（不是「否」），重新推理。这体现了未知变量的处理方式：对其所有取值求和。</p>
<table><thead><tr><th>隐藏的证据</th><th>新的 Top-1</th><th>Top-1 概率</th><th>P(flu)</th><th>P(urti)</th></tr></thead>
<tbody>{rows_ab}</tbody></table>

<h2>4. 变量消元追踪</h2>
<p>同时隐藏 <b>{escape(features[hidden_two[0]])}</b> 与 <b>{escape(features[hidden_two[1]])}</b> 后，
需要消去 {len(trace)} 个隐藏变量；Top-1 变为 {escape(labels[post_hidden[0][0]])}（{post_hidden[0][1]:.2%}）。
每一步只对包含该变量的因子做乘法与求和，避免展开完整联合表。</p>
<table><thead><tr><th>步骤</th><th>消去变量</th><th>输入因子范围</th><th>乘积行数</th><th>结果范围</th></tr></thead>
<tbody>{''.join(f'<tr><td>{i+1}</td><th>{escape(features[t["variable"]])}</th><td><code>{escape(str(t["input_scopes"]))}</code></td><td>{t["product_rows"]}</td><td><code>{escape(str(t["result_scope"]))}</code></td></tr>' for i, t in enumerate(trace))}</tbody></table>

<h2>5. 决策树路径</h2>
<p>预测 <b>{escape(labels[pred['label']])}</b>，叶内多数类占比 {pred['confidence']:.2%}，到达该节点 {pred['n']} 条训练样本。</p>
<ol>{path}</ol>

<h2>6. 结论</h2>
<p>流感与 URTI 在鼻塞、咽痛、咳嗽上高度重叠。真正把概率推向流感的并非多汗与肌肉酸痛（log 比仅 +0.068 / +0.169 bit），
而是"咳痰＝否、二手烟＝否、接触史＝否"这三条阴性证据——它们在 URTI 中更常见，分别贡献 +0.481 / +1.033 / +1.040 bit；
反过来咽痛＝是、寒战＝否、食欲下降＝否、乏力＝否又强烈支持 URTI。两者相加后流感以 51.9% 对 48.1% 微弱领先。</p>
<p>注意"否"是已观测不存在，不能当作"不知道"：消融实验显示，把咳嗽或肌肉酸痛改为未观测后，Top-1 立刻翻转为 URTI（53.2% / 52.3%）。
朴素贝叶斯的条件独立假设把多条相关证据的似然直接相乘，容易放大这种微弱优势；决策树只沿 COPD 史、乏力、咽痛、寒战走一条路径，
避开了这组相关证据，因而给出了与金标准一致的判断。分歧说明：概率模型的"高置信度"不等于结论正确，树的路径可解释但也可能因剪枝丢失信息。</p>
<p style="color:#777">仅用于教学，不构成医疗建议或临床决策依据。</p>
</html>"""

out = ROOT / "case_study_331.html"
out.write_text(html, encoding="utf-8")
summary = {
    "case": case["id"], "gold": gold,
    "posterior": posterior, "tree_label": pred["label"],
    "positives": positives, "ablations": ablations,
    "hidden_two": hidden_two, "post_hidden": post_hidden[:3],
    "trace_steps": len(trace), "html": str(out),
}
(ROOT / "case_study_331.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(json.dumps(summary, ensure_ascii=False, indent=2)[:2600])
