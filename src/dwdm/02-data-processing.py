import numpy as np
import pandas as pd


class DataPreprocessor:
    def __init__(self):
        self.data = None

    def load_csv(self, filename):
        self.data = pd.read_csv(filename)
        return self

    def load_from_dict(self, data_dict):
        self.data = pd.DataFrame(data_dict)
        return self

    def display_info(self):
        print("Dataset Shape:", self.data.shape)
        print("\nColumn Names:", list(self.data.columns))
        print("\nData Types:")
        print(self.data.dtypes)
        print("\nFirst 5 Rows:")
        print(self.data.head())

    def handle_missing_values(self, strategy="mean", columns=None):
        if columns is None:
            columns = self.data.columns
        for col in columns:
            if col not in self.data.columns:
                continue
            if self.data[col].dtype in ["int64", "float64"]:
                if strategy == "mean":
                    self.data[col] = self.data[col].fillna(self.data[col].mean())
                    # self.data[col].fillna(self.data[col].mean(), inplace=True)
                elif strategy == "median":
                    self.data[col] = self.data[col].fillna(self.data[col].median())
                    # self.data[col].fillna(self.data[col].median(), inplace=True)
                elif strategy == "mode":
                    self.data[col] = self.data[col].fillna(self.data[col].mode())
                    # self.data[col].fillna(self.data[col].mode()[0], inplace=True)
                elif strategy == "zero":
                    self.data[col].fillna(0, inplace=True)
                elif strategy == "drop":
                    self.data.dropna(subset=[col], inplace=True)
            else:
                if strategy == "mode":
                    self.data[col].fillna(self.data[col].mode()[0], inplace=True)
                elif strategy == "drop":
                    self.data.dropna(subset=[col], inplace=True)
        return self

    def encode_categorical(self, columns, method="onehot"):
        if method == "onehot":
            self.data = pd.get_dummies(self.data, columns=columns)
        elif method == "label":
            for col in columns:
                self.data[col + "_encoded"] = pd.factorize(self.data[col])[0]
        return self

    def normalize(self, columns=None, method="minmax"):
        if columns is None:
            columns = self.data.select_dtypes(include=["int64", "float64"]).columns
        for col in columns:
            if col not in self.data.columns:
                continue
            if method == "minmax":
                min_val = self.data[col].min()
                max_val = self.data[col].max()
                if max_val - min_val > 0:
                    self.data[col] = (self.data[col] - min_val) / (max_val - min_val)
            elif method == "zscore":
                mean_val = self.data[col].mean()
                std_val = self.data[col].std()
                if std_val > 0:
                    self.data[col] = (self.data[col] - mean_val) / std_val
        return self

    def remove_outliers_iqr(self, columns, factor=1.5):
        for col in columns:
            if col not in self.data.columns:
                continue
            Q1 = self.data[col].quantile(0.25)
            Q3 = self.data[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - factor * IQR
            upper = Q3 + factor * IQR
            self.data = self.data[(self.data[col] >= lower) & (self.data[col] <= upper)]
        return self

    def split_train_test(self, test_size=0.2, shuffle=True):
        data_shuffled = (
            self.data.sample(frac=1, random_state=42) if shuffle else self.data
        )
        split_idx = int(len(data_shuffled) * (1 - test_size))
        train = data_shuffled.iloc[:split_idx].reset_index(drop=True)
        test = data_shuffled.iloc[split_idx:].reset_index(drop=True)
        return train, test

    def get_summary(self):
        print("=" * 60)
        print("DATA SUMMARY")
        print("=" * 60)
        print("\nDescriptive Statistics:")
        print(self.data.describe())
        print("\nMissing Values:")
        print(self.data.isnull().sum())
        print("\nUnique Values per Column:")
        for col in self.data.columns:
            print(f" {col}: {self.data[col].nunique()} unique values")


if __name__ == "__main__":
    print("=" * 60)
    print("DATA PREPROCESSING DEMONSTRATION")
    print("=" * 60)

    raw_data = {
        "Age": [25, 30, 35, np.nan, 40, 28, 33, np.nan, 45, 22],
        "Salary": [
            50000,
            60000,
            np.nan,
            55000,
            80000,
            52000,
            65000,
            58000,
            90000,
            48000
        ],
        "City": ["NYC", "LA", "NYC", "CH", "LA", "TX", "VA", "LA", "PA", "OR"],
        "Purchased": ["No", "Yes", "No", "Yes", "Yes", "No", "Yes", "No", "Yes", "No"],
        "Rating": [3, 4, 2, 5, 4, np.nan, 3, 4, 5, 2],
    }

    preprocessor = DataPreprocessor()
    preprocessor.load_from_dict(raw_data)

    print("\n--- Original Data ---")
    preprocessor.display_info()

    print("\n--- Handling Missing Values (Mean strategy for numeric) ---")
    numeric_cols = ["Age", "Salary", "Rating"]
    preprocessor.handle_missing_values(strategy="mean", columns=numeric_cols)
    print(preprocessor.data)

    print("\n--- Encoding Categorical Variables (One-Hot) ---")
    categorical_cols = ["City", "Purchased"]
    preprocessor.encode_categorical(categorical_cols, method="onehot")
    print(preprocessor.data.head())

    print("\n--- Normalizing Numeric Columns (Min-Max) ---")
    preprocessor.normalize(columns=["Age", "Salary", "Rating"], method="minmax")
    print(preprocessor.data.head())

    print("\n--- Train/Test Split (80/20) ---")
    train, test = preprocessor.split_train_test(test_size=0.2)
    print(f"Training samples: {len(train)}, Test samples: {len(test)}")

    preprocessor.get_summary()
