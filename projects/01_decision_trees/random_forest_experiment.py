#imports here:
import sys
sys.path.append("../..")
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from common.data_loader import load_data
from common.metrics import tss

def run_experiment():
    #load data
    X_train, y_train, X_val, y_val,X_test,y_test = load_data()
    #hyperparameters we are going to use in experiment
    depths = [1,3,5,10,15,20,30,None]
    num_trees = [1,5,10,25,50,100,200,500]
    #expierment results stored here
    results = []

    #perform every combination of the hyperparameters 
    for depth in depths:
        for n in num_trees:
            rf_model = RandomForestClassifier(max_depth=depth, n_estimators=n,random_state=42,n_jobs=-1)
            rf_model.fit(X_train, y_train)
            #predictions
            y_train_pred = rf_model.predict(X_train)
            y_val_pred = rf_model.predict(X_val)
            #training scores
            train_tss = tss(y_train, y_train_pred)
            #validation scores
            val_tss = tss(y_val,y_val_pred)
            #validation confusion matrix
            tn,fp,fn,tp = confusion_matrix(y_val, y_val_pred, labels=[0,1]).ravel()
            #store results
            results.append({
                "max_depth": str(depth),
                "n_estimators": n,
                "train_TSS": train_tss,
                "val_TSS": val_tss,
                "TN": tn,
                "FP": fp,
                "FN": fn,
                "TP": tp
            })
    #print(f"Completed: Depth = {depth}, Trees={n}")
    return pd.DataFrame(results)

def plot_depth(results,num_trees):
    data = results[results["n_estimators"] == num_trees]
    plt.figure(figsize = (10,5))
    plt.plot(data["max_depth"], data["train_TSS"], marker="o", label="Training TSS")
    plt.plot(data["max_depth"], data["val_TSS"], marker="o", label="Validation TSS")
    plt.xlabel("Maximum Tree Depth")
    plt.ylabel("TSS")
    plt.title(f"Effect of Tree Depth ({num_trees} Trees)")
    plt.legend()
    plt.grid()
    plt.show()

def plot_num_trees(results):
    plt.figure(figsize=(12,6))
    for depth in results["max_depth"].unique():
        data = results[results["max_depth"] == depth]
        plt.plot(data["n_estimators"], data["val_TSS"], marker="o", label=f"Depth = {depth}")
    plt.xlabel("Number of Trees")
    plt.ylabel("Validation TSS")
    plt.title("Effect of Number of Trees at Different Depths")
    plt.legend()
    plt.grid()
    plt.show()

def plot_f1(results):
    plt.figure(figsize=(12,6))

    for depth in results["max_depth"].unique():
        data = results[results["max_depth"] == depth]
        f1 = (2 * data["TP"]) / (2 * data["TP"] + data["FP"] + data["FN"])
        plt.plot(data["n_estimators"], f1, marker="o", label=f"Depth = {depth}")
    plt.xlabel("Number of Trees")
    plt.ylabel("Validation F1-Score")
    plt.title("F1-Score at Different Tree Depths")
    plt.legend()
    plt.grid()
    plt.show()

def plot_heatmap(results):
    data = results.pivot(index="max_depth", columns="n_estimators", values="val_TSS")
    data = data.reindex(results["max_depth"].unique())
    plt.figure(figsize=(12,6))
    plt.imshow(data, cmap="viridis", aspect="auto")
    plt.colorbar(label="Validation TSS")
    plt.xticks(range(len(data.columns)), data.columns)
    plt.yticks(range(len(data.index)), data.index)
    plt.xlabel("Number of Trees")
    plt.ylabel("Maximum Tree Depth")
    plt.title("Validation TSS by Tree Depth and Number of Trees")
    plt.show()

