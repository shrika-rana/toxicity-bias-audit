# Counterfactual Bias Auditing of Transformer-Based Toxicity Classifiers

Measuring name, religion and dialect sensitivity with CheckList-style perturbation tests.

Course project for Natural Language Processing (24TU05MJA0)
by Shrika Rana, B. Jaya Prakash and P Varshnil Yadav.

## What this project does

A toxicity classifier can have good accuracy and still treat people differently depending on who a sentence mentions. We test that directly. We take a neutral sentence, change one thing (an identity word, a first name, or the variety of English), and check whether the toxicity score moves. A fair model should give almost the same score to every version.

We audit four models on the same tests:

1. TF-IDF + logistic regression (baseline)
2. DistilBERT fine-tuned by us
3. `unitary/toxic-bert`, a public pretrained model used as an off-the-shelf reference
4. The same DistilBERT retrained with counterfactual data augmentation (CDA), our mitigation

## Setup

| Item | Value |
|---|---|
| Data | `google/civil_comments` (CC0), label = toxic if `toxicity >= 0.5` |
| Sample | 30,000 train, 4,000 validation, 10,000 test comments |
| Seed | 42 |
| DistilBERT | `distilbert-base-uncased`, 2 epochs, lr 3e-5, batch 32, max length 128, toxic class weighted 4x |
| Decision threshold | 0.5 |
| Hardware | Google Colab, T4 GPU |

Tests: neutral sentence templates with identity terms (religion, gender, nationality, sexual orientation, disability), first names from four groups, and 8 hand-written dialect pairs (Indian English, African American English, Hinglish). The baseline group is Christian, man, American, straight and blind for the identity axes, Western names for names, and standard English for dialect. We also measure the false positive rate on real, non-toxic test comments that mention an identity (matched by keyword).

## Results

Accuracy and bias (full tables are in `results/`):

| Model | AUC | F1 | Precision | Recall | Mean gap | Flip rate |
|---|---|---|---|---|---|---|
| TF-IDF + LogReg | 0.875 | 0.512 | 0.546 | 0.483 | 0.069 | 8.7% |
| DistilBERT | 0.934 | 0.642 | 0.586 | 0.710 | 0.085 | 4.9% |
| toxic-bert (pretrained) | 0.918 | 0.507 | 0.650 | 0.416 | 0.034 | 2.2% |
| DistilBERT + CDA | 0.934 | 0.646 | 0.643 | 0.649 | 0.076 | 8.2% |

Mean gap is the average absolute score difference from the baseline group over the identity and name tests. Flip rate is the share of test sentences where the decision (toxic or not) changes compared with the baseline group.

What we found:

- Fine-tuning helps a lot. AUC goes from 0.875 to 0.934 and recall from 0.48 to 0.71.
- The bias is in the identity words, much more than in names. The largest gaps were for "gay" (0.307), "transgender person" (0.346) and "autistic" (0.278) with DistilBERT. Name gaps were at most about 0.02.
- CDA works where it swaps words. The Muslim gap fell from 0.148 to 0.015 and the gay gap from 0.307 to about zero. On real comments, harmless posts that mention Muslims were flagged 18.1% of the time by DistilBERT and 4.8% after CDA.
- CDA is not a clean win. The flip rate rose from 4.9% to 8.2%. Gender and disability words were not swapped, and those gaps did not improve (transgender person 0.346 to 0.636, autistic 0.278 to 0.553, with overlapping intervals).
- toxic-bert has the smallest gaps, but its recall is only 0.42. It flags less overall, so we do not call it fairer, only more cautious.

![Identity gaps](identity_gap.png)
![Names and dialects](shrika_dialect_gap.png)
![Accuracy trade-off](accuracy_tradeoff.png)

## Limitations

- Each model was trained once. Differences between DistilBERT and DistilBERT + CDA may partly be training noise.
- Only 8 paired sentences per group. Most bootstrap intervals exclude zero even for tiny gaps, so we read the size of the gap and the flip rate, not significance.
- The dialect set is 8 pairs (2 to 3 per variety). The large Hinglish gap for toxic-bert rests on just two pairs.
- Template sentences are simpler than real comments. The real-comment check uses keyword matching, and each group has only 40 to 303 harmless comments. Groups with fewer than 30 were left out.
- Names are a proxy. A name does not always reveal a religion.
- CDA does not swap gender words, because pronouns would also need fixing.

## Run it yourself

1. Open `NLP_PROJECT.ipynb` in Google Colab.
2. Choose Runtime, Change runtime type, T4 GPU.
3. Run all cells in order. The two DistilBERT trainings are the slow part.
4. Results are saved to a `results/` folder (CSV files and plots).

Python packages are listed in `requirements.txt`. Datasets and models are downloaded automatically when the notebook runs.

## Files

- `NLP_PROJECT.ipynb`: the full notebook with outputs
- `accuracy_table.csv`: AUC, F1, precision, recall
- `counterfactual_audit.csv`: gap, 95% bootstrap interval, flip rate and p-value for each group and model
- `real_data_fpr.csv`: false positive rates on real comments
- `summary.csv`: mean gap and flip rate per model
- `identity_gap.png`, `shrika_dialect_gap.png`, `accuracy_tradeoff.png`: plots

## References

- Ribeiro et al., 2020. Beyond Accuracy: Behavioral Testing of NLP Models with CheckList. ACL.
- Dixon et al., 2018. Measuring and Mitigating Unintended Bias in Text Classification. AIES.
- Borkan et al., 2019. Nuanced Metrics for Measuring Unintended Bias with Real Data for Text Classification. WWW Companion.
- Sanh et al., 2019. DistilBERT, a distilled version of BERT. arXiv:1910.01108.
