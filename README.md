# Detecting IoT botnet attacks with machine learning (N-BaIoT)

Two experiments that classify IoT network traffic as benign or as one of ten Mirai and BASHLITE botnet attacks, using the public **N-BaIoT** dataset:

1. **Gaussian Naive Bayes**, a fast and simple baseline.
2. **Extra Trees feature selection + a federated Transformer–Inception model**, where Extra Trees picks the most useful 30 of the 115 traffic features and ten simulated clients train a neural network together with federated averaging (FedAvg), without pooling their data.

This started as our graduation project, *Evaluating the Efficacy of Artificial Intelligence in Detecting Zero-Day Attacks* (Applied College, Taibah University, 2023), and later became the paper *Evaluating Machine Learning Models for Zero-Day Intrusion Detection: An Empirical Study*.

## Dataset

[N-BaIoT](https://archive.ics.uci.edu/dataset/442/detection+of+iot+botnet+attacks+n+baiot) (Meidan et al., 2018) contains real traffic from nine commercial IoT devices infected with the Mirai and BASHLITE (Gafgyt) botnets. Each row has 115 statistical features of recent traffic, and the label comes from the file name: `benign` or one of 10 attacks (`mirai_ack`, `mirai_scan`, `mirai_syn`, `mirai_udp`, `mirai_udpplain`, `gafgyt_combo`, `gafgyt_junk`, `gafgyt_scan`, `gafgyt_tcp`, `gafgyt_udp`).

The dataset is not included here (about 1.8 GB). The notebooks expect the CSV layout of the Kaggle copy, one file per device and class (`1.benign.csv`, `5.mirai.ack.csv`, ...), in the folder set by `DATA_DIR`.

## Notebooks

| Notebook | Data | Method |
|---|---|---|
| [`01_naive_bayes.ipynb`](notebooks/01_naive_bayes.ipynb) | Device 1, each class down-sampled to about 24,000 rows | StandardScaler → Gaussian Naive Bayes; 75/25 split and 10-fold cross-validation |
| [`02_extratrees_federated_transformer.ipynb`](notebooks/02_extratrees_federated_transformer.ipynb) | Device 5, all 828,260 rows | MinMaxScaler → Extra Trees (50 trees) + `SelectFromModel` (30 features) → Transformer encoder with 1-D Inception blocks, trained with FedAvg over 10 IID clients for 10 rounds, with balanced class weights |

The paper calls the second pipeline "Extra Tree". Extra Trees chooses the features there, and the neural network makes the predictions. The notebook now also reports the Extra Trees classifier's own accuracy, so the two can be compared.

## Results from the original run (2023)

| Model | Device | Accuracy | Notes |
|---|---|---|---|
| Gaussian Naive Bayes | 1 | 0.82 on the test split, 0.83 in 10-fold CV | |
| Federated Transformer–Inception (Extra Trees features) | 5 | 0.853, macro F1 0.84 | Produced **before** the training fix below; rerun for the corrected figure |

Naive Bayes separated almost every class cleanly, but it labelled most `gafgyt_junk` flows as `gafgyt_combo`, and that one confusion accounts for most of its error.

The federated model classified benign traffic and every Mirai attack almost perfectly (F1 0.98–1.00). Its errors are in the BASHLITE classes. It never predicted `gafgyt_tcp` and labelled those flows `gafgyt_udp`, so `gafgyt_tcp` recall is 0.00 and `gafgyt_udp` precision is 0.50. It also swapped about 15% of `gafgyt_combo` and `gafgyt_junk` flows.

![Training curves of the original run](results/original_run/training_curves.png)

Figures and the full evaluation output are in [`results/original_run/`](results/original_run/): class distribution, model architecture, confusion matrices for both models, ROC curves, and training curves.

## Fixes made before publishing

In the federated notebook:

- **FedAvg bug.** `train_client` averaged `local_model.get_weights()`. `local_model` is simply the last client model created, so each round averaged one model's weights ten times instead of averaging the ten clients. It now uses each client's own model. This changes the training, so the 0.853 result above needs to be reproduced.
- `assign_data_to_clients` ignored its `X` and `y` arguments and read the global `X_train` and `y_train`. It now uses its arguments.
- The test loss used `from_logits=True` on a model that already ends in softmax, which inflated the reported loss (1.69). It now uses `from_logits=False`.
- The ROC curves were drawn from hard 0/1 predictions; they now use the predicted probabilities.
- Seeds are set, the dataset path is configurable, and empty cells and Kaggle template comments are removed.

The outputs that came from the old training code were cleared. Everything before the training step keeps its original outputs.

## Limitations

- **This is not yet a true zero-day test.** The test set contains the same attack types the models were trained on, split at random, so the scores measure how well known attacks are recognised. A real zero-day evaluation would hold out an entire attack type (for example, train without `mirai_syn` and test on it), or train on benign traffic only and treat attacks as anomalies, as the N-BaIoT authors did.
- The two notebooks use different devices (1 and 5), so their scores are not directly comparable.
- In the Naive Bayes notebook the scaler is fitted before the train/test split. Gaussian Naive Bayes is barely affected by this, but the scaler should be fitted on the training data only.
- Rows close in time are very similar, so a random split puts near-duplicates in both training and test sets, which makes scores optimistic.

## Run it

**On Kaggle (easiest):** create a notebook, upload the `.ipynb` file, add an N-BaIoT dataset that uses the `1.benign.csv` naming, and set `DATA_DIR` to its folder under `../input/`. Turn on a GPU for the second notebook.

**Locally:** Python 3.10 or 3.11.

```bash
pip install -r requirements.txt
jupyter notebook notebooks/
```

The second notebook uses Keras 2 APIs (`tf.keras.optimizers.legacy`), so it needs TensorFlow 2.11–2.15. `plot_model` also needs Graphviz installed on the system.

## Team

Graduation project, Applied College, Taibah University, 2023, supervised by **Marwa Al-Ahmadi**:

Tasneem Alhussain · Layal Hadi · Mirvat Alhujaili · Orjwan Al-jazaeri · Tala Alahmadi

The paper was co-authored by Tasneem Alhussain, Ohood Alrohili, Orjwan Al-jazaeri and Marwa Al-Ahmadi.

The notebooks started from public Kaggle example notebooks for the N-BaIoT dataset and were extended by the team.

## References

- Y. Meidan, M. Bohadana, Y. Mathov, Y. Mirsky, D. Breitenbacher, A. Shabtai and Y. Elovici, "N-BaIoT: Network-based Detection of IoT Botnet Attacks Using Deep Autoencoders," *IEEE Pervasive Computing*, vol. 17, no. 3, 2018.
- Y. Mirsky, T. Doitshman, Y. Elovici and A. Shabtai, "Kitsune: An Ensemble of Autoencoders for Online Network Intrusion Detection," NDSS, 2018 (the feature extractor behind N-BaIoT's 115 features).

## License

Code: [MIT](LICENSE). The N-BaIoT dataset has its own license; see the UCI page.
