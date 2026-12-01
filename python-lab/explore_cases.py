"""扫描留出集，寻找与教程 test-156 不同的、有分析价值的病例。"""
from bayes import estimate_network, infer
from data import load_dataset
from tree import build_tree, predict

train, test, binary_features, labels = load_dataset()
all_features = dict(binary_features, age="年龄段", sex="性别")
bn = estimate_network(train, binary_features, labels)
tree = build_tree(train, all_features, 4, 8)

records = []
for row in test:
    evidence = {k: row["x"][k] for k in binary_features}
    posterior, z, _ = infer(bn, "Disease", evidence)
    bn_label, bn_p = posterior[0]
    pred = predict(tree, row["x"])
    positives = [k for k in binary_features if evidence[k] == 1]
    records.append({
        "id": row["id"], "gold": row["label"], "bn": bn_label, "bn_p": bn_p,
        "tree": pred["label"], "positives": positives, "n_pos": len(positives),
        "path_len": len(pred["path"]), "fallback": pred["fallback"],
        "age": row["x"]["age"], "sex": row["x"]["sex"],
    })

print("BN wrong:", sum(r["bn"] != r["gold"] for r in records))
print("Tree wrong:", sum(r["tree"] != r["gold"] for r in records))
print("Disagree:", sum(r["bn"] != r["tree"] for r in records))
print("Low confidence BN < 0.8:", sum(r["bn_p"] < 0.8 for r in records))
print("\n--- 分歧且贝叶斯正确的病例（优先候选） ---")
for r in [r for r in records if r["bn"] != r["tree"] and r["bn"] == r["gold"]][:12]:
    print(r["id"], "gold", r["gold"], "bn", r["bn"], round(r["bn_p"], 3),
          "tree", r["tree"], "pos", r["n_pos"], r["positives"])
print("\n--- 分歧且树正确的病例 ---")
for r in [r for r in records if r["bn"] != r["tree"] and r["tree"] == r["gold"]][:12]:
    print(r["id"], "gold", r["gold"], "bn", r["bn"], round(r["bn_p"], 3),
          "tree", r["tree"], "pos", r["n_pos"], r["positives"])
print("\n--- 低置信度病例（top1 < 0.65） ---")
for r in [r for r in records if r["bn_p"] < 0.65][:12]:
    print(r["id"], "gold", r["gold"], "bn", r["bn"], round(r["bn_p"], 3),
          "tree", r["tree"], "pos", r["n_pos"], r["positives"])
