from collections import defaultdict
from itertools import combinations


class FPNode:
    def __init__(self, item, count=1, parent=None):
        self.item = item
        self.count = count
        self.parent = parent
        self.children = {}
        self.link = None

    def increment(self, count=1):
        self.count += count


def build_fptree(transactions, min_support):
    item_counts = defaultdict(int)
    for t in transactions:
        for item in t:
            item_counts[item] += 1

    frequent_items = {
        item for item, count in item_counts.items() if count >= min_support
    }
    if not frequent_items:
        return None, None, {}

    sorted_items = sorted(frequent_items, key=lambda item: (-item_counts[item], item))

    header_table = {item: [item_counts[item], None] for item in sorted_items}
    root = FPNode(None)

    for transaction in transactions:
        filtered = [item for item in transaction if item in frequent_items]
        filtered.sort(key=lambda item: (-item_counts[item], item))
        insert_transaction(filtered, root, header_table)

    return root, header_table, item_counts


def insert_transaction(items, node, header_table):
    if not items:
        return
    first = items[0]
    if first in node.children:
        node.children[first].increment()
    else:
        new_node = FPNode(first, 1, node)
        node.children[first] = new_node
        update_header(first, new_node, header_table)
    insert_transaction(items[1:], node.children[first], header_table)


def update_header(item, target_node, header_table):
    _, head = header_table[item]
    if head is None:
        header_table[item][1] = target_node
    else:
        current = head
        while current.link is not None:
            current = current.link
        current.link = target_node


def get_prefix_paths(item, header_table):
    paths = []
    _, node = header_table[item]
    while node is not None:
        path = []
        current = node.parent
        while current and current.item is not None:
            path.append(current.item)
            current = current.parent
        if path:
            paths.append((path[::-1], node.count))
        node = node.link
    return paths


def mine_subtree(header_table, min_support, suffix, frequent_itemsets):
    items = [item for item in header_table if header_table[item][0] >= min_support]
    items.sort(key=lambda item: header_table[item][0])

    for item in items:
        new_itemset = frozenset(list(suffix) + [item])
        frequent_itemsets[new_itemset] = header_table[item][0]

        paths = get_prefix_paths(item, header_table)
        if not paths:
            continue

        conditional_transactions = []
        for path, count in paths:
            conditional_transactions.extend([path] * count)

        cond_root, cond_header, _ = build_fptree(conditional_transactions, min_support)
        if cond_root and cond_header:
            mine_subtree(cond_header, min_support, new_itemset, frequent_itemsets)


def fp_growth(transactions, min_support):
    root, header_table, item_counts = build_fptree(transactions, min_support)
    if root is None or header_table is None:
        return {}

    frequent_itemsets = {
        frozenset([item]): header_table[item][0] for item in header_table
    }
    items = sorted(header_table.keys(), key=lambda item: header_table[item][0])

    for item in items:
        paths = get_prefix_paths(item, header_table)
        if not paths:
            continue

        conditional_transactions = []
        for path, count in paths:
            conditional_transactions.extend([path] * count)

        cond_root, cond_header, _ = build_fptree(conditional_transactions, min_support)
        if cond_root and cond_header:
            mine_subtree(cond_header, min_support, frozenset([item]), frequent_itemsets)

    return frequent_itemsets


def generate_association_rules(frequent_itemsets, total_transactions, min_confidence):
    rules = []
    for itemset, support_count in frequent_itemsets.items():
        if len(itemset) < 2:
            continue
        itemset_list = list(itemset)
        for i in range(1, len(itemset_list)):
            for antecedent_tuple in combinations(itemset_list, i):
                antecedent = frozenset(antecedent_tuple)
                consequent = itemset - antecedent
                if antecedent in frequent_itemsets:
                    conf = support_count / frequent_itemsets[antecedent]
                    if conf >= min_confidence:
                        rules.append(
                            {
                                "antecedent": set(antecedent),
                                "consequent": set(consequent),
                                "support": support_count / total_transactions,
                                "confidence": conf,
                            }
                        )
    rules.sort(key=lambda x: -x["confidence"])
    return rules


if __name__ == "__main__":
    transactions = [
        ["Bread", "Milk"],
        ["Bread", "Diaper", "Beer", "Eggs"],
        ["Milk", "Diaper", "Beer", "Coke"],
        ["Bread", "Milk", "Diaper", "Beer"],
        ["Bread", "Milk", "Diaper", "Coke"],
        ["Beer", "Eggs", "Milk"],
        ["Beer", "Diaper"],
    ]

    min_support = 2
    min_confidence = 0.6

    frequent_itemsets = fp_growth(transactions, min_support)

    print("=" * 60)
    print("FP-Growth: FREQUENT ITEMSETS")
    print("=" * 60)
    for itemset, count in sorted(frequent_itemsets.items(), key=lambda x: -x[1]):
        print(f"{set(itemset)}: count = {count}")

    rules = generate_association_rules(
        frequent_itemsets, len(transactions), min_confidence
    )

    print("\n" + "=" * 60)
    print("ASSOCIATION RULES")
    print("=" * 60)
    for rule in rules:
        print(f"{rule['antecedent']} -> {rule['consequent']}")
        print(f" Support: {rule['support']:.2f}, Confidence: {rule['confidence']:.2f}")
