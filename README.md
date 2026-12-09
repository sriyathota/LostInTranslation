# Lost In Translation: Detecting Fluent But Meaning-Lacking Translations
## Members: Sriya Thota, Savvy Dusad, Sanjana Polavarapu, Anika Gaddam, Aumrita Maitra
## Introduction

Machine translation has made communicating across languages easier, but grammatically correct translations can still misrepresent the original meaning. Our project, **Lost In Translation**, investigates whether machine learning can predict when a translation preserves fluency but loses semantic meaning, which we call **Fluent But Meaning-Lacking (FBML)**.

Since our initial proposal, we have implemented a preprocessing pipeline using Google's WMT MQM Human Evaluation dataset and tested it using multiple learning algorithms, both supervised and unsupervised. Our goal is to identify linguistic patterns associated with semantic translation errors and determine whether supervised machine learning models can reliably detect them.


### Literature Review

Freitag et al. [1] use human evaluation with Multidimensional Quality Metrics (MQM) to label translation errors by category and severity. Guerreiro et al. [2] introduce xCOMET, which predicts translation quality and identifies specific words containing errors. Fomicheva et al. [3] introduce MLQE-PE, a multilingual dataset with human quality scores and supervised baselines. These methods do not isolate fluent translations that lose meaning, which is our focus.

### Dataset Description

Google's WMT MQM Human Evaluation dataset contains English-German and Chinese-English machine translations from WMT 2020–2023, with 10–16 machine translation (MT) systems rated per test set by professional translators. Each segment includes the source, translation, language pair, MT system, and document ID. Human annotations tag each error with categories such as Accuracy or Fluency and a severity level (Major, Minor, or Neutral).

**Dataset:** [WMT MQM Human Evaluation](https://github.com/google/wmt-mqm-human-evaluation)

## Problem Definition and Motivation

Neural machine translation (NMT) can produce fluent text that changes the original meaning, such as disregarding negations or adding false information. In fields like healthcare and disaster relief, these errors can have serious consequences. Metrics like BLEU may overlook them, while other methods reduce translation quality to a single score that fails to capture meaning changes.

This raises our research question:

> Can machine learning predict when a machine translation preserves grammatical fluency but loses semantic meaning?

Rather than building another translation tool, we aim to flag these errors, addressing a gap in existing quality estimation methods [2], [3] that focus on overall translation quality.

## Methods

### 1. Preprocessing

We used Google's WMT MQM Human Evaluation dataset from 2020–2023, which contains English–German and Chinese–English machine translations. In order to prepare the data for processing, we started by standardizing the column names and severity labels across years, cleaned it, and combined multiple human error annotations into individual translation records.

Based on our FBML criteria, translations without any major errors were labeled non-FBML (0) while translations with major accuracy errors but no major fluency errors were labeled FBML (1). We excluded translations containing major fluency errors or conflicting annotations.

Our preprocessing resulted in **114,863 usable translations**, including **31,239 FBML cases (27.2%)**. umerical features including sentence lengths, word counts, length ratios, and differences in punctuation and digit counts we extracted.

To reduce data leakage, we grouped translations by document and removed overlapping source sentences across splits. Our final datasets contained **74,725 training**, **17,897 validation**, and **21,745 testing** examples. We used the 2020–2022 data for training and validation, and the 2023 one for testing.

Numerical feature scaling, categorical encoding, and missing-value imputation are implemented within the model pipelines using `StandardScaler`, `OneHotEncoder`, and `SimpleImputer`, respectively. To prevent data leakage, the transformations are fitted on just the training data.

### 2. Supervised Learning Algorithms

For this midpoint, we compared three algorithms on the same splits, the same `fbml` labels, and the same input features. The algorithms are: 

- **Logistic Regression:** Linear baseline, used below as the comparison model.
- **Random Forest:** Nonlinear ensemble, implemented and evaluated in this section.
- **Gradient Boosting:** Sequential tree ensemble, implemented and evaluated below, followed by a comparison of all three models.

####Logistic Regression
We chose Logistic Regression as our first supervised model because it is a standard, interpretable linear baseline for binary classification. Its coefficients make it easier to inspect which features push predictions toward FBML, and its performance gives the team a clear reference point for Random Forest and Gradient Boosting on the same splits and labels.

The model uses nine features from the processed splits:

Numeric: source_char_len, translation_char_len, source_word_count, translation_word_count, length_ratio, digit_count_diff, and punct_count_diff
Categorical: lang_pair and system
MQM error categories, severity labels, and the fbml target itself are never used as inputs.

Feature transformations are handled inside a scikit-learn Pipeline so that fitting cannot leak information from validation or test data. Numeric features pass through a median SimpleImputer and then a StandardScaler. Categorical features pass through a most-frequent SimpleImputer and a OneHotEncoder with handle_unknown="ignore". All transformers are fit on the training split only.

We trained on 74,725 examples, tuned on 17,897 validation examples, and evaluated on the held-out 21,745 2023 test examples. Because FBML is the minority class (about 27% of training data), we searched both unweighted and class_weight="balanced" settings while also tuning the regularization strength C over {0.01, 0.1, 1.0, 10.0, 100.0}. Hyperparameters were selected using validation FBML F1-score, not the test set. The best configuration was C=0.01, class_weight="balanced", max_iter=2000, and random_state=42. Balanced class weights increase the penalty for missing FBML cases, which aligns with our preference for higher recall on the positive class.

As with the shared preprocessing pipeline, document-grouped splits and removal of overlapping source sentences keep related translations from appearing across train, validation, and test. The 2023 data are reserved exclusively for final testing. Target-derived MQM fields are used only to construct fbml labels.

#### Random Forest

Random Forest is the second supervised model. It fits many decision trees on bootstrap samples of the training data and averages their predictions. Each tree can split on combinations of features. This means the model can catch relationships that a linear model misses, like a pattern where sentence length matters for certain language pairs.

The forest uses the processed training, validation, and 2023 test splits, the binary fbml target, and the same inputs as logistic regression. The numeric inputs are source and translation character length, source and translation word count, length ratio, and the absolute differences in digit counts and punctuation counts. The categorical inputs are language pair and MT system. Inside the pipeline, numeric columns are median-imputed and standardized, and categorical columns are mode-imputed and one-hot encoded. The preprocessor is only fit on the training split. We used MQM error categories and severity to create the label, not as inputs.

Hyperparameters were only chosen on the validation split. The main goal was to maximize FBML F1 score, with FBML recall as the tie-breaker, matching the logistic regression baseline. Each candidate used 200 trees. The search covered maximum depth (10 or unlimited), minimum samples per leaf (1 or 5), and class weight (none or balanced). The 2023 test set was not used for selection.

The best model uses unlimited depth, a minimum of 5 samples per leaf, and balanced class weights. On the validation split it reached FBML precision 0.454, recall 0.713, and F1 0.555. Balanced class weights mattered. The same tree settings without class weights scored validation FBML F1 around 0.40–0.45, with recall near 0.30–0.38. A depth limit of 10 with balanced weights raised validation recall to about 0.80, and FBML F1 fell to 0.540, so that setting was not selected.

#### Gradient Boosting

Gradient Boosting is the third supervised model we tested. Unlike Random Forest, which trains trees independently, Gradient Boosting adds trees one at a time, and each new tree is fit to the mistakes the earlier trees still make, so the ensemble corrects itself step by step [6]. For this, we used scikit-learn’s GradientBoostingClassifier [7].

The model used the same processed training, validation, and 2023 test splits, the same binary fbml target, the same nine input features, and the same preprocessing pipeline as the other two. The pipeline is also only fit on the training split. However, GradientBoostingClassifier has no class_weight option, so for the balanced setting we passed per-row sample weights computed with scikit-learn’s balanced formula. This gives FBML rows the same extra weight that class_weight=”balanced” gives them in the other two models.

We chose the hyperparameters on the validation data using the same rule as the other models: maximize FBML F1, with FBML recall as the tie-break. Each candidate used 200 trees. The search covered eight candidates in total, combining learning rate (0.05 or 0.1), maximum tree depth (3 or 5), and class weighting (none or balanced). We did not use the 2023 test set for tuning.

The best gradient boosting model uses learning rate 0.05, depth 3, and balanced weights. On the validation split it reached FBML precision 0.434, recall 0.773, F1 0.556, and PR-AUC 0.540. As with Random Forest, class weighting mattered most. Without it, validation FBML F1 was 0.437–0.451 and recall was only 0.34–0.36. Deeper trees did not help: the balanced depth-5 models scored F1 0.547–0.550. The learning rate changed F1 by less than 0.005. These small differences suggest that a more complex model is not finding more useful signal in these features.

### 3. Training, Labels, and Leakage Prevention

We treated the FBML detection as a binary classification problem:

- **FBML (1):** A translation contains a major accuracy error but no major fluency error.
- **Non-FBML (0):** A translation contains neither a major accuracy error nor a major fluency error.
- **Excluded:** Translations containing major fluency errors or conflicting eligible human evaluations.

We combined annotations for each translation and removed cases where reviewers disagreed. Our final dataset was divided using StratifiedGroupKFold for training and validation, while 2023 translations were reserved for testing.

To prevent data leakage, translations from the same document were kept together, and repeated source sentences were removed across splits. MQM error categories and severity labels were used only to construct the target labels, not as input features.

The supervised models use the same data splits for a fair comparison. Model hyperparameters are tuned using validation data, and we will consider GridSearchCV for further optimization.

### 4. Unsupervised Learning

MQM labels are broad and can hide differences between types of meaning errors. To look for structure within the FBML class, we clustered FBML translations with K-means.

We used only FBML translations (fbml = 1) from the 2020–2022 training and validation splits, 25,085 translations in total (21,168 Chinese–English and 3,917 English–German). The 2023 test set was not used, so it stays untouched for later analysis.

Each translation is represented by the same seven numerical features used by the supervised models: source and translation character length, source and translation word count, length ratio, and the absolute differences in digit and punctuation counts. MQM categories and severities were not used as inputs. Features were standardized with StandardScaler so that character lengths do not dominate the distance calculation.

We ran K-means (n_init = 10, fixed random seed) for k = 2 to 8 and chose the k with the highest silhouette score. The silhouette score measures how close each point is to its own cluster compared with the nearest other cluster, from −1 to 1. To keep computation manageable, it was computed on a random sample of 8,000 points.

Finally, we projected the standardized features onto two principal components with PCA to plot the clusters. To interpret each cluster, we compared its average feature values with the overall FBML average and counted how many of its translations came from each language pair.

## Results and Discussion

### Exploratory Data Analysis

#### FBML Class Distribution

![FBML Class Distribution](figures/class_distribution.png)

After preprocessing, we obtained **114,863 usable translations**, of which **31,239 (27.2%)** were labeled FBML. After removing overlapping source sentences, our final dataset contained **74,725 training**, **17,897 validation**, and **21,745 testing** examples.

FBML translations represented **27.1% of training**, **26.8% of validation**, and **28.2% of testing** data. The class distribution shows that non-FBML translations are more common across all three splits. This imbalance highlights the importance of evaluating our models using precision, recall, F1-score, and PR-AUC rather than accuracy alone.

#### Translation Sentence Length Distribution

![Translation Sentence Length Distribution](figures/sentence_lengths.png)

We compared translation sentence lengths between FBML and non-FBML examples to investigate whether longer translations are associated with semantic errors. The distributions overlap considerably, although FBML translations tend to be longer. This suggests that sentence length may be useful for prediction but is unlikely to reliably distinguish semantic errors on its own.

We will also investigate whether these patterns differ between English–German and Chinese–English translations.

### Random Forest Performance

The tuned random forest was evaluated once on the held-out 2023 test set (21,745 translations, FBML base rate 28.2%). Precision, recall, and F1 below are for the FBML class. Logistic regression numbers are the saved baseline on the same test rows.

| Metric | Random Forest | Logistic Regression |
|---|---|---|
| Accuracy | 0.548 | 0.508 |
| Precision (FBML) | 0.331 | 0.322 |
| Recall (FBML) | 0.594 | 0.677 |
| F1 (FBML) | 0.425 | 0.437 |
| PR-AUC | 0.383 | 0.387 |

![Random Forest vs Logistic Regression](results/figures/random_forest_vs_logistic_regression.png)

Random Forest is higher on accuracy (0.548 versus 0.508) and slightly higher on FBML precision (0.331 versus 0.322). That accuracy difference comes from predicting FBML less often. The forest makes 7,342 false positives and 2,491 false negatives. Logistic regression makes 8,720 false positives and 1,981 false negatives. FBML recall is 0.594 for the forest and 0.677 for logistic regression. FBML F1 is 0.425 versus 0.437. PR-AUC is 0.383 versus 0.387, so the ranking of translations is essentially the same. Macro-averaged F1, which gives both classes equal weight, is 0.526 for the forest and 0.500 for logistic regression.

Both models remain short of the project goals on the full test set: recall of at least 0.70, and PR-AUC of about 0.56, twice the 0.282 base rate. Logistic regression is closer on recall. A majority-class baseline still has higher accuracy (0.718) because it never predicts FBML, which is why accuracy alone is a poor summary of this task.

The two models also agree about which language pair is harder. Chinese–English is 16,941 of the 21,745 test rows. On that pair, random forest recall is 0.700 and logistic regression recall is 0.783, with F1 of 0.442 and 0.447. On English–German (4,804 rows), both models are conservative: random forest recall is 0.229 (F1 0.307) and logistic regression recall is 0.311 (F1 0.364). Most of the forest's false positives are Chinese–English (6,976 of 7,342). The overall scores mostly describe the Chinese–English pair.

![Random Forest feature importance](results/figures/random_forest_feature_importance.png)

Feature importance is the mean decrease in impurity, with one-hot columns summed back to the original inputs. Length ratio is the strongest single input (0.195). Length ratio, character lengths, and word counts together account for about 0.67 of total importance. Language pair (0.138) and MT system (0.141) are next. Punctuation and digit differences contribute little (0.037 and 0.016). This fits the length-distribution plot: FBML translations tend to be longer, and the two distributions still overlap, so length cannot separate the classes on its own. The system feature also lets the model use which engine produced the translation, so part of the score is about the system rather than the wording. No single system dominates. The largest individual system share is about 0.016.

On these features, logistic regression remains ahead on FBML recall, FBML F1, and PR-AUC. The forest's extra flexibility shifts the precision–recall tradeoff and leaves ranking quality at the same level. Length and system identity carry a weak signal. Detecting fluent meaning changes will need features that describe meaning, which this feature set does not include.

### Gradient Boosting Performance

The tuned Gradient Boosting model was evaluated once on the held-out 2023 test set (21,745 translations, FBML base rate 28.2%). Precision, recall, and F1 are for the FBML class.

| Metric | Gradient Boosting |
|---|---|
| Accuracy | 0.522 |
| Precision (FBML) | 0.323 |
| Recall (FBML) | 0.633 |
| F1 (FBML) | 0.428 |
| PR-AUC | 0.382 |
| ROC-AUC | 0.598 |

![Gradient Boosting Confusion Matrix](results/figures/gradient_boosting_confusion_matrix.png)

The model found 3,883 of the 6,131 FBML translations and missed 2,248. It also flagged 8,143 non-FBML translations as FBML. Gradient Boosting falls between the other two models: its recall (0.633) is higher than Random Forest (0.594) and lower than Logistic Regression (0.677), and it makes fewer false positives than Logistic Regression (8,720) but more than Random Forest (7,342).

The language-pair pattern from the other models repeats. On Chinese–English (16,941 rows), recall is 0.754 and F1 is 0.443. On English–German (4,804 rows), recall drops to 0.217 and F1 to 0.304, the lowest English–German recall of the three models. When it does flag an English–German translation, it is right more often than the others (precision 0.506, PR-AUC 0.437).

![Gradient Boosting Feature Importance](results/figures/gradient_boosting_feature_importance.png)

Feature importance is the mean decrease in impurity, with one-hot columns summed back to the original inputs. Language pair dominates (0.523), followed by translation word count (0.197), MT system (0.124), and length ratio (0.063). Every other feature is below 0.03. Random Forest spread its importance across the length features. Gradient Boosting relies much more on language pair because its shallow trees pick the single most useful split first, and in the training data that split is language pair. The next section explains why this hurts on the 2023 test set.

### Supervised Model Comparison

All three models were scored on the same 21,745 test translations. The table also includes the majority-class baseline, which always predicts non-FBML.

| Metric | Logistic Regression | Random Forest | Gradient Boosting | Majority Baseline |
|---|---|---|---|---|
| Accuracy | 0.508 | **0.548** | 0.522 | 0.718 |
| Precision (FBML) | 0.322 | **0.331** | 0.323 | 0.000 |
| Recall (FBML) | **0.677** | 0.594 | 0.633 | 0.000 |
| F1 (FBML) | **0.437** | 0.425 | 0.428 | 0.000 |
| Macro F1 | 0.500 | **0.526** | 0.509 | 0.418 |
| PR-AUC | **0.387** | 0.383 | 0.382 | 0.282 |
| False negatives | **1,981** | 2,491 | 2,248 | 6,131 |
| False positives | 8,720 | **7,342** | 8,143 | 0 |
| Validation F1 (FBML) | 0.549 | 0.555 | **0.556** | — |

![Supervised Model Comparison](results/figures/model_comparison_all.png)

![Precision-Recall Curves for All Models](results/figures/model_comparison_pr_curves.png)

![Model Comparison by Language Pair](results/figures/model_comparison_by_lang_pair.png)

**Which model performs best?** Logistic Regression seems to be the best model on the metrics we care about most. It has the highest FBML recall (0.677), FBML F1 (0.437), and PR-AUC (0.387), and it misses the fewest FBML translations. Our Random Forest algorithm has the highest accuracy and precision, but only because it predicts FBML less often. The gaps between are small. PR-AUC differs by only 0.005 across the three models, and their precision–recall curves lie almost on top of each other, so all three rank translations in nearly the same order. This goes against our original expectation that Gradient Boosting would perform best. Since the results are this close, our sustainability goal also favors Logistic Regression, the simplest and fastest model to train. No model reaches our goals of recall 0.70 and PR-AUC 0.56, although all three beat the majority baseline on FBML F1 and PR-AUC.

**Why are the models so similar?** We found three reasons.

1. **The features describe length, not meaning.** All three models see only lengths, counts, language pair, and MT system. None of these measure whether the meaning changed, so a more flexible model has no extra signal to find. This is why the precision–recall curves overlap.
2. **The FBML rate changes between years.** In the 2020–2022 training data, 10.5% of English–German translations are FBML, compared with 38.1% of Chinese–English (validation is similar: 11.0% and 37.7%). In the 2023 test set, both pairs are about the same: 28.8% for English–German and 28.0% for Chinese–English. The models learned that language pair is a strong clue, roughly "Chinese–English is often FBML and English–German rarely is," and that clue no longer holds in 2023. This explains the low English–German recall for every model (0.22–0.31), the many Chinese–English false positives, and the drop from a validation FBML F1 of about 0.55 for all three models to about 0.43 on the test set. Gradient Boosting leans on language pair the most, so it is hit hardest. The trend was already visible in training: the Chinese–English FBML rate fell from 0.496 in 2020 to 0.442 in 2021 and 0.290 in 2022.
3. **Most 2023 systems are new to the models.** Only one of the 17 system names in the test set (`refA`, 6.7% of test rows) appears exactly in the training data. Some are genuinely new systems (for example GPT4-5shot and NLLB), and others are the same engine written differently (`Online-B` in training versus `ONLINE-B` in 2023). The one-hot encoder ignores categories it has not seen, so for about 93% of test rows the MT system feature is effectively empty. Matching names regardless of capitalization would cover 39.7% of test rows.

**Strengths and limitations of each approach**

- **Logistic Regression:** It is simple, fast, and easy to interpret through its coefficients, and it had the best recall. It can only learn straight-line relationships, so it cannot capture patterns like a length effect that matters for only one language pair.
- **Random Forest:** It can capture interactions between features and had the highest precision and accuracy. It is more conservative, so it misses more FBML translations, and its saved model is far larger (about 28 MB versus under 0.1 MB for the other two).
- **Gradient Boosting:** It corrects its own errors one tree at a time and had the best validation F1 (0.556), as well as the best English–German precision. It is the slowest to train because its trees are built one after another (about 30 seconds per candidate), it has no built-in class weighting, and it was the most sensitive to the 2023 shift because it relied so heavily on language pair.
- **All three:** They use the default 0.5 decision threshold, they only see surface features, and the overall scores mostly reflect Chinese–English, which makes up 78% of the test set.

### Next Steps

For the final project, we plan to:

1. **Add features that describe meaning.** We will add the cross-lingual semantic similarity between each source and translation using multilingual sentence embeddings, plus checks for mismatched numbers, named entities, and negations. Our proposal expected semantic similarity to be the strongest feature, and the current results show the length-only features have reached their limit.
2. **Handle the change between years.** We will normalize MT system names (capitalization and suffixes like `.en`), test whether to drop the system feature, and compare models with and without language pair as an input. We will also try a time-based validation split, such as validating on 2022, so that tuning reflects how the data changes over time.
3. **Tune the decision threshold.** Instead of the default 0.5, we will choose a threshold on the validation split that reaches recall ≥ 0.70, then report the precision cost.
4. **Connect supervised errors to the clusters.** Once the clustering results are added, we will report each model's miss rate per cluster and compare it with xCOMET [2], as planned in our proposal.
5. **Report results per language pair.** We will report results separately for English–German and Chinese–English, so the larger Chinese–English set does not hide weaknesses on English–German.

### Goals and Expectations

We will evaluate models using precision, recall, F1-score, and PR-AUC. Recall matters most because a false negative lets a misleading translation reach users, while a false positive costs a reviewer time. PR-AUC handles class imbalance better than accuracy, which could look high if the model never predicted FBML.

Our goals are a PR-AUC twice the FBML base rate and recall ≥ 0.70 on the test set, while comparing performance across language pairs and clusters. We expect Gradient Boosting to perform best and semantic similarity to be the strongest feature, while sentence length may miss negation errors.

### Ethics and Limitations

Subjective annotations and two language pairs may limit generalizability, so we will report results per language pair. Our models will support, not replace, translators. For sustainability, we will compare computational cost and performance, favoring smaller models when results are comparable.

## References

[1] M. Freitag, G. Foster, D. Grangier, V. Ratnakar, Q. Tan, and W. Macherey, "Experts, errors, and context: A large-scale study of human evaluation for machine translation," *Transactions of the Association for Computational Linguistics*, vol. 9, pp. 1460–1474, 2021.

[2] N. M. Guerreiro, R. Rei, D. van Stigt, L. Coheur, P. Colombo, and A. F. T. Martins, "xCOMET: Transparent machine translation evaluation through fine-grained error detection," *Transactions of the Association for Computational Linguistics*, vol. 12, pp. 979–995, 2024.

[3] M. Fomicheva et al., "MLQE-PE: A multilingual quality estimation and post-editing dataset," in *Proceedings of the 13th Language Resources and Evaluation Conference (LREC)*, Marseille, France, 2022, pp. 4963–4974.

[4] A. Raganato, Y. Scherrer, and J. Tiedemann, "The MuCoW test suite at WMT 2019: Automatically harvested multilingual contrastive word sense disambiguation test sets for machine translation," in *Proceedings of the 4th Conference on Machine Translation (WMT)*, 2019, pp. 470–480.

[5] D. Emelin, I. Titov, and R. Sennrich, "Detecting word sense disambiguation biases in machine translation for model-agnostic adversarial attacks," in *Proceedings of the Conference on Empirical Methods in Natural Language Processing (EMNLP)*, 2020, pp. 7635–7653.

[6] J. H. Friedman, "Greedy function approximation: A gradient boosting machine," *Annals of Statistics*, vol. 29, no. 5, pp. 1189–1232, 2001.

[7] F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.

## Project Timeline

**Gantt Chart:** [View Project Gantt Chart (PDF)](GanttChartU9.pdf)

## Contribution Table

| Name | Proposal Contributions |
|---|---|
| **Sriya Thota** | Selected and verified the dataset. Implemented preprocessing, FBML label construction, feature extraction, and the train/validation/test splits. Created the class distribution and sentence length visualizations. Updated the Introduction and wrote the dataset and preprocessing Methods. Integrated the GitHub Pages report. |
| **Savvy Dusad** | Implemented, tuned, and evaluated the Logistic Regression baseline, including metrics, confusion matrix, PR/ROC curves, and coefficient analysis. Updated the Problem Definition and wrote the Logistic Regression Methods and results. Maintained the repository structure and README. |
| **Sanjana Polavarapu** | Implemented, tuned, and evaluated the Random Forest classifier on the shared splits. Created the feature importance and model comparison visualizations, and wrote the Random Forest Methods and the comparison with Logistic Regression. Updated the Gantt chart. |
| **Anika Reddy** | Implemented K-means clustering on FBML translations, selected k by silhouette score, and created the PCA, silhouette, and cluster size visualizations. Wrote the unsupervised Methods, clustering results, limitations, and next steps. Updated the contribution table. |
| **Aumrita Maitra** | Implemented the Gradient Boosting classifier and the comparison across supervised models. Wrote the Gradient Boosting Methods, overall model comparison, and next steps. Formatted references and citations in IEEE style. |

## Repository Structure and Setup

### Directory and File Descriptions

- `/scripts/`: Python scripts for inspecting, preprocessing, and preparing the dataset.
- `/scripts/inspect_data.py`: Examines dataset columns, error categories, severity labels, and missing values.
- `/scripts/preprocess.py`: Cleans MQM annotations, combines human error evaluations, and constructs FBML labels.
- `/scripts/prepare_splits.py`: Extracts numerical features, creates train/validation/test splits, and generates dataset visualizations.
- `/scripts/unsupervised_kmeans.py`: Runs K-means on FBML translations, selects `k` by silhouette score, and saves PCA/cluster figures and metrics.
- `/data/processed/fbml_clusters.csv`: FBML train/validation examples with assigned K-means cluster labels.
- `/data/processed/kmeans_metrics.json`: Selected `k`, silhouette score, PCA variance, and cluster profiles.
- `/figures/kmeans_pca_clusters.png`, `/figures/kmeans_silhouette_curve.png`, `/figures/kmeans_cluster_sizes.png`: K-means visualizations.
- `/models/logistic_regression.py`: Trains, tunes, evaluates, and visualizes the Logistic Regression FBML baseline.
- `/models/random_forest.py`: Trains, tunes, and evaluates the Random Forest model, then compares it with logistic regression.
- `/models/gradient_boosting.py`: Trains, tunes, and evaluates the Gradient Boosting model, then compares all three supervised models on the same test rows.
- `/models/artifacts/`: Saved trained model files (joblib).
- `/results/`: Model metrics JSON files and error-analysis CSVs.
- `/results/model_comparison.json`: Test metrics for all three supervised models, overall and by language pair.
- `/results/figures/`: Model evaluation plots (confusion matrices, baseline and model comparisons, feature importance, ROC/PR curves).
- `/data/raw/`: Original WMT MQM TSV files, excluded from Git because of their size.
- `/data/processed/train.csv`: Training dataset containing 74,725 translations.
- `/data/processed/val.csv`: Validation dataset containing 17,897 translations.
- `/data/processed/test.csv`: Held-out 2023 testing dataset containing 21,745 translations.
- `/figures/class_distribution.png`: Visualization of FBML and non-FBML class counts across splits.
- `/figures/sentence_lengths.png`: Visualization comparing translation-length distributions.
- `/requirements.txt`: Python dependencies needed to run preprocessing and models.
- `/.gitignore`: Excludes local environments, raw data, and temporary files.
- `/index.md`: GitHub Pages project report.
- `/GanttChartU9.pdf`: Project timeline and responsibilities.

### Installation

Clone the repository:

    git clone https://github.gatech.edu/sthota42/sthota42.github.io.git
    cd sthota42.github.io

Create and activate a Python virtual environment:

    python3 -m venv .venv
    source .venv/bin/activate

Install the required dependencies:

    python -m pip install -r requirements.txt

### Using the Processed Data

The repository includes preprocessed training, validation, and testing CSV files. These can be used directly by the supervised learning models.

```python
import pandas as pd

train = pd.read_csv("data/processed/train.csv")
val = pd.read_csv("data/processed/val.csv")
test = pd.read_csv("data/processed/test.csv")
```

The target variable is `fbml`, where 1 indicates a Fluent But Meaning-Lacking translation and 0 indicates a non-FBML translation.

### Running the Logistic Regression Baseline

Train and evaluate the supervised Logistic Regression baseline on Sriya's processed splits:

    python models/logistic_regression.py

This script fits preprocessing only on the training split, tunes `C` and `class_weight` on validation FBML F1, evaluates on the held-out 2023 test split, and writes:

- `models/artifacts/logistic_regression.joblib`
- `results/logistic_regression_metrics.json`
- `results/logistic_regression_error_analysis.csv`
- `results/figures/logistic_regression_*.png`

Input features used by this baseline:

- Numeric: `source_char_len`, `translation_char_len`, `source_word_count`, `translation_word_count`, `length_ratio`, `digit_count_diff`, `punct_count_diff`
- Categorical: `lang_pair`, `system`

Random Forest reuses these same splits, the `fbml` target, and this feature set. Gradient Boosting reuses them as well.

### Running the Random Forest Model

Train and evaluate Random Forest, then compare it with the saved logistic regression metrics:

    python models/random_forest.py

This script fits preprocessing only on the training split, tunes tree depth, minimum leaf size, and class weight on validation FBML F1, evaluates on the held-out 2023 test split, and writes:

- `models/artifacts/random_forest.joblib`
- `results/random_forest_metrics.json`
- `results/random_forest_error_analysis.csv`
- `results/figures/random_forest_confusion_matrix.png`
- `results/figures/random_forest_feature_importance.png`
- `results/figures/random_forest_vs_logistic_regression.png`

Run the logistic regression script first so the comparison can read `results/logistic_regression_metrics.json`.

### Running the Gradient Boosting Model and Final Comparison

Train and evaluate Gradient Boosting, then compare all three supervised models on the same test rows:

    python models/gradient_boosting.py

Run `models/logistic_regression.py` and `models/random_forest.py` first. This script loads their saved models from `models/artifacts/` to score them on the same test rows.

This script fits preprocessing only on the training split, tunes learning rate, tree depth, and class weighting on validation FBML F1 (eight candidates of 200 trees each), evaluates on the held-out 2023 test split, and writes:

- `models/artifacts/gradient_boosting.joblib`
- `results/gradient_boosting_metrics.json`
- `results/gradient_boosting_error_analysis.csv`
- `results/model_comparison.json` (test metrics for all three models, overall and per language pair)
- `results/figures/gradient_boosting_confusion_matrix.png`
- `results/figures/gradient_boosting_feature_importance.png`
- `results/figures/model_comparison_all.png`
- `results/figures/model_comparison_pr_curves.png`
- `results/figures/model_comparison_by_lang_pair.png`

`GradientBoostingClassifier` has no `class_weight` argument, so the balanced setting is applied as per-row sample weights. Tuning takes about 5 minutes on a laptop (roughly 30–50 seconds per candidate).

### Reproducing Preprocessing

Download the English–German and Chinese–English MQM annotation datasets for 2020–2023 from:

https://github.com/google/wmt-mqm-human-evaluation

Place the eight original TSV files into `/data/raw/`.

Then execute:

    python scripts/inspect_data.py
    python scripts/preprocess.py
    python scripts/prepare_splits.py

These scripts create the FBML labels, extract features, generate data splits, and save visualizations.

### Running Unsupervised Clustering

After the processed splits exist, run:

    python scripts/unsupervised_kmeans.py

This clusters FBML examples from the 2020–2022 train/validation pool, chooses `k` by silhouette score, writes cluster assignments and metrics under `/data/processed/`, and saves PCA, silhouette, and cluster-size plots under `/figures/`.

### GitHub Pages Report

[View the Lost In Translation Project Report](https://github.gatech.edu/pages/sthota42/sthota42.github.io/)
