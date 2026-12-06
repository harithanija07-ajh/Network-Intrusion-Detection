# Network Intrusion Detection Using GRU Networks

## Summary
A deep learning pipeline that classifies network traffic as normal or malicious using the UNSW-NB15 dataset. Flow records are cleaned and encoded, extended with wavelet-domain features, and balanced with SMOTE. Four GRU architectures are then trained and compared. The best model, a Stacked GRU, reaches **93.62% accuracy** and **0.986 ROC-AUC** on an untouched test set of 16,467 flows.

## Dataset
UNSW-NB15 training-set CSV (UNSW Canberra): 82,332 flow records, 42 features after dropping `id`, `attack_cat` and `label`, with a binary label (45,332 attack, 37,000 normal).
Not included in this repository. Download it from the [UNSW-NB15 page](https://research.unsw.edu.au/projects/unsw-nb15-dataset).

## Pipeline
1. **Split:** stratified 80/20 train-test split (`random_state=42`)
2. **Preprocessing:** categorical encoding of `proto`, `service` and `state`; mean imputation for missing numeric values
3. **Scaling:** standardization fitted on the training data only
4. **Wavelet features:** Daubechies-4 (`db4`) decomposition, level 3, per record. Subband energy, entropy, mean and standard deviation (8 features) are appended to the 42 original features, giving 50 features
5. **Validation split:** 20% of the training data held out before balancing
6. **Class balancing:** SMOTE applied to the training partition only, so validation and test data contain no synthetic samples
7. **Input shape:** each record is reshaped to (50, 1) for the recurrent layers

## Models
| Model | Layers |
|---|---|
| Basic GRU | GRU(64) |
| Stacked GRU | GRU(64, return sequences), Dropout, GRU(64) |
| Bidirectional GRU | Bidirectional GRU(64) |
| Deep GRU | GRU(64, return sequences), GRU(32) |

Each model ends with Dropout(0.3) and Dense(1, sigmoid). Training: Adam (lr 0.001), binary cross-entropy, 10 epochs, batch size 128.

## Results (test set, 16,467 flows)
| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC |
|---|---|---|---|---|---|
| Basic GRU | 91.89% | 0.917 | 0.921 | 0.918 | 0.978 |
| **Stacked GRU** | **93.62%** | 0.935 | 0.939 | 0.936 | 0.986 |
| Bidirectional GRU | 93.47% | 0.935 | 0.933 | 0.934 | 0.986 |
| Deep GRU | 92.72% | 0.927 | 0.932 | 0.927 | 0.985 |

Stacked GRU, attack class: precision 0.968, recall 0.914.

<p align="center">
  <img src="images/confusion_matrix_stacked_gru.png" width="420">
  <img src="images/roc_stacked_gru.png" width="420">
</p>

## Limitations
- Binary classification only; attack categories are not predicted
- Single run, no fixed random seed for model training, so small differences between models are within run-to-run variation
- Evaluated on a random split of one CSV rather than the official separate test file
- Features are treated as a sequence for the GRU layers; the feature order carries no real temporal meaning

## Usage
1. Download UNSW-NB15 and set the dataset path in the notebook
2. Open `intrusion_detection_gru.ipynb` in Google Colab
3. Run all cells (a GPU runtime is faster)

## Stack
Python, TensorFlow/Keras, scikit-learn, imbalanced-learn, PyWavelets, pandas, NumPy, Matplotlib, Seaborn