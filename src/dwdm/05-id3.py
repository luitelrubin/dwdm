import math
from collections import Counter


def entropy(labels):
    total = len(labels)
    if total == 0:
        return 0
    counts = Counter(labels)
    ent = 0
    for count in counts.values():
        p = count / total
        if p > 0:
            ent -= p * math.log2(p)
    return ent


def information_gain(data, labels, attribute_idx):
    total_entropy = entropy(labels)
    values = {}
    for row, label in zip(data, labels):
        val = row[attribute_idx]
        if val not in values:
            values[val] = {"data": [], "labels": []}
        values[val]["data"].append(row)
        values[val]["labels"].append(label)

    weighted_entropy = 0
    total = len(labels)
    for val, group in values.items():
        weight = len(group["labels"]) / total
        weighted_entropy += weight * entropy(group["labels"])

    return total_entropy - weighted_entropy


class DecisionNode:
    def __init__(self, attribute_idx=None, value=None, result=None, children=None):
        self.attribute_idx = attribute_idx
        self.value = value
        self.result = result
        self.children = children or {}


def build_tree(data, labels, attribute_indices):
    if len(set(labels)) == 1:
        return DecisionNode(result=labels[0])
    if not attribute_indices:
        majority = Counter(labels).most_common(1)[0][0]
        return DecisionNode(result=majority)

    gains = [information_gain(data, labels, idx) for idx in attribute_indices]
    best_idx = attribute_indices[gains.index(max(gains))]
    tree = DecisionNode(attribute_idx=best_idx)

    values = set(row[best_idx] for row in data)
    for val in values:
        subset_data = []
        subset_labels = []
        for row, label in zip(data, labels):
            if row[best_idx] == val:
                subset_data.append(row)
                subset_labels.append(label)
        remaining_attrs = [a for a in attribute_indices if a != best_idx]
        tree.children[val] = build_tree(subset_data, subset_labels, remaining_attrs)

    return tree


def predict(tree, sample):
    if tree.result is not None:
        return tree.result
    val = sample[tree.attribute_idx]
    if val in tree.children:
        return predict(tree.children[val], sample)
    return None


def print_tree(tree, depth=0, attr_names=None, condition=None):
    indent = " " * depth
    if condition is not None:
        print(f"{indent}IF {condition}")
    if tree.result is not None:
        print(f"{indent}-> {tree.result}")
        return
    attr = tree.attribute_idx
    attr_name = attr_names[attr] if attr_names else f"att_{attr}"
    for val, child in tree.children.items():
        cond = f"{attr_name} = {val}"
        new_depth = depth + 1 if condition is not None else depth
        print_tree(child, new_depth, attr_names, cond)


if __name__ == "__main__":
    data = [
        ["Sunny", "Hot", "High", "Weak"],
        ["Sunny", "Hot", "High", "Strong"],
        ["Overcast", "Hot", "High", "Weak"],
        ["Rainy", "Mild", "High", "Weak"],
        ["Rainy", "Cool", "Normal", "Weak"],
        ["Rainy", "Cool", "Normal", "Strong"],
        ["Overcast", "Cool", "Normal", "Strong"],
        ["Sunny", "Mild", "High", "Weak"],
        ["Sunny", "Cool", "Normal", "Weak"],
        ["Rainy", "Mild", "Normal", "Weak"],
        ["Sunny", "Mild", "Normal", "Strong"],
        ["Overcast", "Mild", "High", "Strong"],
        ["Overcast", "Hot", "Normal", "Weak"],
        ["Rainy", "Mild", "High", "Strong"],
    ]

    labels = [
        "No",
        "No",
        "Yes",
        "Yes",
        "Yes",
        "No",
        "Yes",
        "No",
        "Yes",
        "Yes",
        "Yes",
        "Yes",
        "Yes",
        "No",
    ]

    attr_names = ["Outlook", "Temperature", "Humidity", "Wind"]
    attribute_indices = list(range(len(data[0])))

    tree = build_tree(data, labels, attribute_indices)

    print("=" * 60)
    print("DECISION TREE (ID3)")
    print("=" * 60)
    print_tree(tree, attr_names=attr_names)

    test_samples = [
        ["Sunny", "Cool", "High", "Strong"],
        ["Rainy", "Mild", "Normal", "Weak"],
    ]

    print("\n" + "=" * 60)
    print("PREDICTIONS ON TEST DATA")
    print("=" * 60)
    for sample in test_samples:
        result = predict(tree, sample)
        print(f"{dict(zip(attr_names, sample))} -> {result}")
