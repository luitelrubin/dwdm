import math
from collections import defaultdict, Counter


class NaiveBayes:
    def __init__(self):
        self.class_priors = {}
        self.feature_probs = defaultdict(
            lambda: defaultdict(lambda: defaultdict(float))
        )
        self.classes = []

    def fit(self, data, labels):
        total = len(labels)
        label_counts = Counter(labels)
        self.classes = list(label_counts.keys())

        for cls, count in label_counts.items():
            self.class_priors[cls] = count / total

        for cls in self.classes:
            cls_data = [data[i] for i in range(len(data)) if labels[i] == cls]
            cls_total = len(cls_data)
            if cls_total == 0:
                continue
            num_features = len(data[0])
            for feat_idx in range(num_features):
                feat_values = [row[feat_idx] for row in cls_data]
                value_counts = Counter(feat_values)
                for val, vcount in value_counts.items():
                    self.feature_probs[cls][feat_idx][val] = vcount / cls_total

    def predict(self, sample):
        best_class = None
        best_score = -float("inf")
        for cls in self.classes:
            score = math.log(self.class_priors[cls])
            for feat_idx, val in enumerate(sample):
                prob = self.feature_probs[cls][feat_idx].get(val, 1e-6)
                score += math.log(prob)
            if score > best_score:
                best_score = score
                best_class = cls
        return best_class

    def predict_proba(self, sample):
        scores = {}
        for cls in self.classes:
            score = math.log(self.class_priors[cls])
            for feat_idx, val in enumerate(sample):
                prob = self.feature_probs[cls][feat_idx].get(val, 1e-6)
                score += math.log(prob)
            scores[cls] = score

        total = sum(math.exp(s) for s in scores.values())
        probabilities = {cls: math.exp(scores[cls]) / total for cls in self.classes}
        return probabilities


class GaussianNaiveBayes:
    def __init__(self):
        self.class_priors = {}
        self.class_stats = defaultdict(list)
        self.classes = []

    def fit(self, data, labels):
        total = len(labels)
        label_counts = Counter(labels)
        self.classes = list(label_counts.keys())

        for cls, count in label_counts.items():
            self.class_priors[cls] = count / total

        for cls in self.classes:
            cls_data = [data[i] for i in range(len(data)) if labels[i] == cls]
            num_features = len(data[0])
            stats = []
            for feat_idx in range(num_features):
                values = [row[feat_idx] for row in cls_data]
                mean = sum(values) / len(values)
                variance = sum((v - mean) ** 2 for v in values) / len(values)
                stats.append((mean, variance))
            self.class_stats[cls] = stats

    def _gaussian_pdf(self, x, mean, variance):
        if variance == 0:
            variance = 1e-6
        coeff = 1.0 / math.sqrt(2 * math.pi * variance)
        exponent = -((x - mean) ** 2) / (2 * variance)
        return coeff * math.exp(exponent)

    def predict(self, sample):
        best_class = None
        best_score = -float("inf")
        for cls in self.classes:
            score = math.log(self.class_priors[cls])
            stats = self.class_stats[cls]
            for feat_idx, val in enumerate(sample):
                mean, variance = stats[feat_idx]
                prob = self._gaussian_pdf(val, mean, variance)
                score += math.log(prob + 1e-10)
            if score > best_score:
                best_score = score
                best_class = cls
        return best_class


if __name__ == "__main__":
    print("=" * 60)
    print("NAIVE BAYES CLASSIFIER (Discrete Data)")
    print("=" * 60)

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

    nb = NaiveBayes()
    nb.fit(data, labels)
    test_sample = ["Sunny", "Cool", "High", "Strong"]
    prediction = nb.predict(test_sample)
    probabilities = nb.predict_proba(test_sample)

    print(f"Test: {test_sample}")
    print(f"Prediction: {prediction}")
    print(f"Probabilities: {probabilities}")

    print("\n" + "=" * 60)
    print("GAUSSIAN NAIVE BAYES (Continuous Data)")
    print("=" * 60)

    continuous_data = [
        [5.1, 3.5, 1.4, 0.2],
        [4.9, 3.0, 1.4, 0.2],
        [4.7, 3.2, 1.3, 0.2],
        [7.0, 3.2, 4.7, 1.4],
        [6.4, 3.2, 4.5, 1.5],
        [6.9, 3.1, 4.9, 1.5],
        [6.3, 3.3, 6.0, 2.5],
        [5.8, 2.7, 5.1, 1.9],
        [7.1, 3.0, 5.9, 2.1],
    ]

    cont_labels = [0, 0, 0, 1, 1, 1, 2, 2, 2]

    gnb = GaussianNaiveBayes()
    gnb.fit(continuous_data, cont_labels)
    test = [5.0, 3.4, 1.5, 0.2]
    pred = gnb.predict(test)

    print(f"Test: {test}")
    print(f"Prediction: Class {pred}")
