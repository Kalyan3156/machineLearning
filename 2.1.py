import pandas as pd
import numpy as np
from collections import Counter

# ---------- Entropy ----------
def entropy(column):
    values = Counter(column)
    ent = 0
    for count in values.values():
        p = count / len(column)
        ent -= p * np.log2(p)
    return ent


# ---------- Information Gain ----------
def information_gain(df, feature, target):
    total_entropy = entropy(df[target])
    values = Counter(df[feature])
    weighted_entropy = 0

    for val in values:
        subset = df[df[feature] == val]
        weighted_entropy += (len(subset) / len(df)) * entropy(subset[target])

    return total_entropy - weighted_entropy


# ---------- ID3 Algorithm ----------
def id3(df, features, target):
    # If all labels are same
    if len(set(df[target])) == 1:
        return df[target].iloc[0]

    # If no features left
    if len(features) == 0:
        return Counter(df[target]).most_common(1)[0][0]

    # Select feature with max information gain
    gains = {f: information_gain(df, f, target) for f in features}
    best_feature = max(gains, key=gains.get)

    tree = {best_feature: {}}
    remaining_features = [f for f in features if f != best_feature]

    for value in df[best_feature].unique():
        subset = df[df[best_feature] == value]
        tree[best_feature][value] = id3(subset, remaining_features, target)

    return tree


# ---------- Tree Printing ----------
def print_tree(tree, indent=""):
    for key, value in tree.items():
        print(indent + str(key))
        if isinstance(value, dict):
            for subkey, subval in value.items():
                print(indent + " ", subkey)
                if isinstance(subval, dict):
                    print_tree(subval, indent + "  ")
                else:
                    print(indent + "  ", subval)


# ================= MAIN PROGRAM =================

# Load YOUR dataset here
df = pd.read_csv("/Users/ritmaclab/Desktop/ML PROJECT/Tennisdata.csv")

# Target column (last column)
target = df.columns[-1]

# Feature columns
features = list(df.columns[:-1])

# Build Decision Tree
decision_tree = id3(df, features, target)

# Output
print("\nOUTPUT:\n")
print_tree(decision_tree)