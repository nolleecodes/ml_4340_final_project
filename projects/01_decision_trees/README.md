# Project 01 — Decision Trees / Random Forests

Your task is to understand the inner-working of **decision trees**, and in a bigger scale, **random forests**. Then, use random forest to predict solar flares. The challenges in the applied portion of the project should guide you to expand on the theoretical portion of the project.

## Resources (scikit-learn)

**Call the model**

- [`DecisionTreeClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html) — `sklearn.tree`
- [`RandomForestClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html) — `sklearn.ensemble`

**Learn from the docs**

- [Decision Trees user guide](https://scikit-learn.org/stable/modules/tree.html)
- [Forests of randomized trees](https://scikit-learn.org/stable/modules/ensemble.html#forest)

## Project Organization

- `theory_and_experiments.ipynb` -Contains my final report,
  theoretical discussion, experiments, analysis, and conclusion.
- `random_forest_experiment.py` -Contains the functions used
  to run my experiments and generate tables and graphs.
- `images/` - Contains images used in my theoretical discussion that i created utilizing google drawings.
- `../../common/data_loader.py` -Loads the training,
  validation, and testing datasets.
- `../../common/metrics.py` -Contains the TSS and HSS
  functions used in my experiments.

## Running the Experiments

1. From the root directory of the repository, navigate to
   the project directory:

   cd projects/01_decision_trees

2. Open `theory_and_experiments.ipynb`.
3. Run all cells in order.

All experiments use random seed 42 for reproducibility.