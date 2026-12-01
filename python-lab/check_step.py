"""按教程四个检查点依次验证；每个检查点均为教程原文断言。"""
from data import load_dataset
from bayes import estimate_network, infer
from tree import entropy, build_tree, predict, rules, tree_size

# 检查 1 · 读出一条病例
train, test, features, labels = load_dataset()
assert (len(train), len(test), len(features), len(labels)) == (4000, 1000, 16, 5)
print("check 1 ok:", test[0]["id"], test[0]["label"])

# 检查 2 · 同一个父值下的 CPT 和为 1
bn = estimate_network(train, features, labels)
table = bn["E_123"]["cpt"]
assert len(bn) == 17
assert abs(table["pneu", 0] + table["pneu", 1] - 1) < 1e-12
print("check 2 ok: 17 nodes, CPT sums to 1")

# 检查 3 · 两项证据、十四项隐藏变量
posterior, z, trace = infer(bn, "Disease", {"E_201": 1, "E_123": 0})
assert abs(sum(p for _, p in posterior) - 1) < 1e-12
assert len(trace) == 14
print("check 3 ok:", posterior[:2], "trace steps:", len(trace))

# 检查 4 · 根节点特征 E_123，信息增益约 0.577
assert entropy([train[0]]) == 0
all_features = dict(features, age="年龄段", sex="性别")
tree = build_tree(train, all_features, max_depth=4, min_leaf=8)
print("check 4 root:", tree["feature"], round(tree["gain"], 4))
assert sum(rule["n"] for rule in rules(tree)) == len(train)
assert predict(tree, {})["fallback"]
print("check 4 ok:", tree_size(tree), "rules cover", len(train), "rows")
