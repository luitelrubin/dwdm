from collections import defaultdict
from itertools import combinations


def apriori(transactions, min_support, min_confidence=0.5):
    transactions = [set(t) for t in transactions]
    num_transactions = len(transactions)
    min_support_count = min_support * num_transactions

    # Count single items
    item_counts = defaultdict(int)
    for transaction in transactions:
        for item in transaction:
            item_counts[item] += 1

    # Frequent 1-itemsets
    L1 = {
        frozenset([item]): count
        for item, count in item_counts.items()
        if count >= min_support_count
    }
    frequent_itemsets = L1.copy()
    current_frequent = L1
    k = 2

    # Generate larger itemsets
    while current_frequent:
        candidates = generate_candidates(list(current_frequent.keys()), k)
        candidate_counts = defaultdict(int)
        for transaction in transactions:
            for candidate in candidates:
                if candidate.issubset(transaction):
                    candidate_counts[candidate] += 1

        current_frequent = {
            itemset: count
            for itemset, count in candidate_counts.items()
            if count >= min_support_count
        }
        frequent_itemsets.update(current_frequent)
        k += 1

    # Generate rules
    rules = generate_rules(frequent_itemsets, num_transactions, min_confidence)
    return frequent_itemsets, rules


def generate_candidates(prev_frequent_itemsets, k):
    candidates = []
    n = len(prev_frequent_itemsets)
    for i in range(n):
        for j in range(i + 1, n):
            itemset1 = prev_frequent_itemsets[i]
            itemset2 = prev_frequent_itemsets[j]
            list1 = sorted(itemset1)
            list2 = sorted(itemset2)

            if k == 2:
                if len(list1) == 1 and len(list2) == 1 and list1[0] != list2[0]:
                    candidates.append(frozenset(list1 + list2))
            else:
                if list1[: k - 2] == list2[: k - 2] and list1[k - 2] != list2[k - 2]:
                    new_itemset = set(itemset1)
                    new_itemset.add(list2[k - 2])
                    if all_pruned(prev_frequent_itemsets, new_itemset):
                        candidates.append(frozenset(new_itemset))
    return candidates


def all_pruned(prev_frequent_itemsets, candidate_itemset):
    candidate_list = list(candidate_itemset)
    for subset in combinations(candidate_list, len(candidate_list) - 1):
        if frozenset(subset) not in prev_frequent_itemsets:
            return False
    return True


def generate_rules(frequent_itemsets, num_transactions, min_confidence):
    rules = []
    for itemset, support_count in frequent_itemsets.items():
        if len(itemset) < 2:
            continue
        support = support_count / num_transactions
        itemset_list = list(itemset)

        for i in range(1, len(itemset_list)):
            for antecedent_tuple in combinations(itemset_list, i):
                antecedent = frozenset(antecedent_tuple)
                consequent = itemset - antecedent
                if antecedent in frequent_itemsets:
                    conf = support_count / frequent_itemsets[antecedent]
                    if conf >= min_confidence:
                        consequent_support = (
                            frequent_itemsets.get(consequent, 0) / num_transactions
                        )
                        lift = (
                            conf / consequent_support if consequent_support > 0 else 0
                        )
                        rules.append(
                            {
                                "antecedent": set(antecedent),
                                "consequent": set(consequent),
                                "support": support,
                                "confidence": conf,
                                "lift": lift,
                            }
                        )
    rules.sort(key=lambda x: x["confidence"], reverse=True)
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

    min_support = 0.3
    min_confidence = 0.6

    frequent_itemsets, rules = apriori(transactions, min_support, min_confidence)

    print("=" * 60)
    print("FREQUENT ITEMSETS")
    print("=" * 60)
    for itemset, count in sorted(frequent_itemsets.items(), key=lambda x: -x[1]):
        support = count / len(transactions)
        print(f"{set(itemset)}: support = {support:.2f} ({count}/{len(transactions)})")

    print("\n" + "=" * 60)
    print("ASSOCIATION RULES")
    print("=" * 60)
    for rule in rules:
        print(f"{set(rule['antecedent'])} -> {set(rule['consequent'])}")
        print(
            f" Support: {rule['support']:.2f}, Confidence: {rule['confidence']:.2f}, Lift: {rule['lift']:.2f}"
        )
        print()
