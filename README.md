# Breast Cancer Classification with Logistic Regression

Predicting if a tumour is malignant (1) or benign (0) using logistic regression on the Breast Cancer Wisconsin dataset. Also looks at threshold tuning and the sigmoid function.

Dataset: Breast Cancer Wisconsin (Diagnostic), 569 tumours, 30 measurement features (radius, texture, concavity etc, each as mean / se / worst).

## What I did

- checked the data: no missing values, no duplicates, 357 benign and 212 malignant (37% malignant)
- compared benign vs malignant for a few features and checked which features are most linked to the diagnosis
- split 80/20 (stratified, so both sets keep the same benign/malignant ratio)
- scaled the features and trained logistic regression in one pipeline (so the scaler only learns from the training data)
- evaluated with accuracy, precision, recall, F1, ROC-AUC and confusion matrix
- tried different thresholds to see the trade-off between precision and recall
- plotted the sigmoid function with the test patients on it

## Findings

- malignant tumours are clearly bigger: median radius 17.3 vs 12.2
- the most linked features are concave points_worst, perimeter_worst and radius_worst (correlation ~0.78)
- radius, perimeter and area are almost the same thing (0.99+ correlated), so individual coefficients aren't very reliable

## Results

| | accuracy | precision | recall | ROC-AUC |
|---|---|---|---|---|
| baseline (everyone benign) | 0.632 | 0 | 0 | - |
| logistic regression (threshold 0.5) | 0.965 | 0.975 | 0.929 | 0.996 |
| logistic regression (threshold 0.3) | 0.982 | 0.976 | 0.976 | 0.996 |

5-fold cross validation on the training set: ROC-AUC 0.996, recall 0.953

At threshold 0.5 the model missed 3 of the 42 malignant tumours in the test set and gave 1 false alarm.

![roc curve](images/roc_curve.png)

## Threshold tuning

The model gives a probability, and the threshold decides when it counts as malignant (default 0.5).

| threshold | precision | recall | missed cancers | false alarms |
|---|---|---|---|---|
| 0.1 | 0.891 | 0.976 | 1 | 5 |
| 0.3 | 0.976 | 0.976 | 1 | 1 |
| 0.5 | 0.975 | 0.929 | 3 | 1 |
| 0.7 | 1.000 | 0.905 | 4 | 0 |
| 0.9 | 1.000 | 0.786 | 9 | 0 |

For cancer, missing a malignant tumour (false negative) is much worse than a false alarm, so a lower threshold makes more sense. At 0.3 only 1 cancer is missed.
Note: I picked 0.3 by looking at the test set, so its score is a bit optimistic. Normally the threshold should be chosen on a separate validation set.

![threshold tuning](images/threshold_tuning.png)

## Sigmoid function

Logistic regression first calculates a linear score z = w·x + b, then the sigmoid turns it into a probability between 0 and 1:

```
sigmoid(z) = 1 / (1 + e^(-z))
```

z = 0 gives 0.5, large positive z goes towards 1 (malignant), large negative z towards 0 (benign).

![sigmoid](images/sigmoid.png)

## Files

```
data/breast_cancer.csv           original data
data/breast_cancer_clean.csv     target encoded, id removed (made by prepare_data.py)
data/predictions.csv             test set predictions + probabilities
src/prepare_data.py              checks + encoding
src/eda.py                       charts
src/model.py                     logistic regression, evaluation, thresholds, sigmoid
src/run_all.py                   runs everything in order
notebooks/exploration.ipynb      first look at the data
images/                          saved charts
metrics.txt                      results
```

## How to run

```
pip install -r requirements.txt
python src/run_all.py
```
