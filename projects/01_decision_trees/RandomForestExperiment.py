
#imports here:
import sys
sys.path.append("../..")
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from sklearn.ensemble import RandomForestClassifier
from common.data_loader import load_data
from common.metrics import tss, hss

#loading the training,validation,and test sets
X_train, y_train, X_val, y_val, X_test, y_test = load_data()
#values i want to investigate
depths = [3, 5, 10, 15, 30, None]
num_trees = [1, 5, 10, 25, 100]
#labels i can use for graph
depth_labels = ["3", "5", "10", "15", "30", "None"]
#tss calculation across all combinations
def plot_validation_tss(seed=42):
    results = pd.DataFrame({"Depth": depth_labels})
    plt.figure(figsize=(10, 5))

    #looping through all combinations of trees and depths,
    #training a model for each of the combinations and calculating TSS
    for trees in num_trees:
        tss_scores = []
        for depth in depths:
            model = RandomForestClassifier(max_depth=depth, n_estimators=trees, random_state=seed, n_jobs=-1)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)
            tss_scores.append(tss(y_val, y_pred))
        results[f"{trees} Trees"] = tss_scores
        plt.plot(depth_labels, tss_scores, marker="o", label=f"{trees} trees")

    #displaying results in a table as i desired and also graphing
    display(results.round(3))
    plt.xlabel("Maximum Tree Depth")
    plt.ylabel("Validation TSS")
    plt.title(f"Validation TSS by Tree Depth (Seed={seed})")
    plt.legend()
    plt.grid()
    plt.show()


#hss calculation across all combinations
def plot_validation_hss(seed=42):
    results = pd.DataFrame({"Depth": depth_labels})
    plt.figure(figsize=(10, 5))

    #looping through all combinations of trees and depths,
    #training a model for each of the combinations and calculating HSS
    for trees in num_trees:
        hss_scores = []
        for depth in depths:
            model = RandomForestClassifier(max_depth=depth, n_estimators=trees, random_state=seed, n_jobs=-1)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)
            hss_scores.append(hss(y_val, y_pred))
        results[f"{trees} Trees"] = hss_scores
        plt.plot(depth_labels, hss_scores, marker="o", label=f"{trees} trees")

    display(results.round(3))
    plt.xlabel("Maximum Tree Depth")
    plt.ylabel("Validation HSS")
    plt.title(f"Validation HSS by Tree Depth (Seed={seed})")
    plt.legend()
    plt.grid()
    plt.show()


#comparing validation TSS and training TSS
#takes in number of trees and graph position because i wanted the graphs side by side
def plot_overfitting(num_trees, position):
    train_scores = []
    val_scores = []

    #wanted to keep num of trees fixed and changing depth
    for depth in depths:
        model = RandomForestClassifier(max_depth=depth, n_estimators=num_trees, random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)
        train_pred = model.predict(X_train)
        val_pred = model.predict(X_val)
        train_scores.append(tss(y_train, train_pred))
        val_scores.append(tss(y_val, val_pred))

    #create table showing results for each depth and plot 3 plots side by side
    results = pd.DataFrame({"Depth": depth_labels, "Training TSS": train_scores, "Validation TSS": val_scores})
    print("Number of Trees:", num_trees)
    display(results.round(3))

    plt.subplot(1, 3, position)
    plt.plot(depth_labels, train_scores, marker="o", label="Training TSS")
    plt.plot(depth_labels, val_scores, marker="o", label="Validation TSS")
    plt.xlabel("Maximum Tree Depth")
    plt.ylabel("TSS")
    plt.title(f"{num_trees} Trees")
    plt.legend()
    plt.grid()


def evaluate_final_model():
    #training model with depth 30 and 1 tree
    model = RandomForestClassifier(max_depth=30, n_estimators=1, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    #predictions and calculating TSS on validation and testing data
    val_pred = model.predict(X_val)
    test_pred = model.predict(X_test)
    val_tss = tss(y_val, val_pred)
    test_tss = tss(y_test, test_pred)

    #printing the final validation TSS and Testing TSS for depth 30 1 tree
    print("Validation TSS:", round(val_tss, 3))
    print("Testing TSS:", round(test_tss, 3))
    plt.figure()
    plt.bar(["Validation", "Testing"], [val_tss, test_tss])
    plt.ylabel("TSS")
    plt.title("Final Model Performance (Depth 30, 1 Tree)")
    plt.show()