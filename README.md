# StaySignal
### An Explainable Attrition Risk Workbench

**From raw HR records to explainable risk signals, tested honestly.**

Most attrition tools hand you a number. StaySignal hands you the number, the reasons behind it, the margin of error around it, and a frank account of where it fails. It pits three predictive models against each other on held-out data, explains the winner with SHAP, stress-tests the risk bands, and checks how the model treats different employee groups.

**Live demo:** _add your Streamlit link here_ (runs on clearly labelled synthetic data)

![StaySignal workbench](docs/dashboard.png)
_Screenshot from the built-in synthetic demo data. Its patterns are planted and say nothing about real employees._

> **Decision support only.** StaySignal learns patterns from historical data and estimates risk on employees it has not seen. It does not know who will resign, and it must never be used to label, monitor or penalise individual employees.

---

## Why this exists
Attrition is expensive and usually discussed through anecdotes. A bare risk score is no better: it cannot say why, how sure it is, or whether it treats groups fairly. StaySignal is built around four questions an HR analyst should ask before trusting any attrition model:

1. **Where is attrition really concentrated?** Not just which groups look high, but which are high beyond statistical noise.
2. **Does the model beat chance, and by how much?** Measured on employees it never saw, with confidence intervals.
3. **Do the risk bands mean anything?** If "High" does not leave more often than "Low", the labels are decoration.
4. **Is it fair, and what does it lean on?** Group-level checks and SHAP explanations, with an investigation question attached to each driver.

## What you get
- **Hotspot analysis:** groups above the overall attrition rate, ranked by the low end of their 95% Wilson confidence interval so small lucky groups cannot dominate.
- **A three-model tournament:** Logistic Regression, Random Forest and Gradient Boosting, tested under identical rules.
- **A risk staircase:** Low, Medium and High bands validated against what actually happened on held-out employees.
- **SHAP explanations:** global drivers and a per-row breakdown, merged back to the original HR columns.
- **Fairness slices:** performance by gender, age band, marital status and department, with and without protected attributes in the model.
- **Honest uncertainty:** bootstrap intervals on test metrics, group sizes on every comparison, and plain-language limits.

---

## How it works, step by step

| Step | What happens | Why |
|---|---|---|
| 1. Clean | Drop ID and constant columns (`EmployeeCount`, `EmployeeNumber`, `Over18`, `StandardHours`). Impute missing values (median for numbers, most frequent for categories). Scale numbers and one-hot encode categories. | Models cannot learn from IDs or constants, and need consistent numeric input. |
| 2. Exclude sensitive columns | `Gender`, `MaritalStatus` and `Age` are kept out of the model by default. They are still used for group checks. | Avoids using protected characteristics directly. It does not guarantee fairness, because other columns can act as stand-ins. |
| 3. Hold out a test set | 20% of employees are set aside, stratified so the leaver share is preserved, and never used for training or selection. | Like sealing an exam paper: the only honest way to see how a model does on unseen people. |
| 4. Cross-validate | On the other 80%, run 5-fold stratified cross-validation for every model. | Gives a steadier comparison than one lucky split, and shows how much scores wobble. |
| 5. Select the model | Choose the model with the highest mean cross-validated **PR-AUC**. | Selection uses training data only, so the test set stays clean. |
| 6. Set the threshold | Pick the probability cut-off that maximises F1 on out-of-fold training predictions. | The cut-off is chosen without touching the test set. |
| 7. Test once | Score the held-out set a single time. Report ROC-AUC, PR-AUC, Brier score, precision, recall, F1, a confusion matrix, and 95% bootstrap intervals (1,000 resamples). | One look at the test set prevents quietly tuning towards it. |
| 8. Validate the bands | Group held-out employees into Low (<0.20), Medium (0.20 to 0.40) and High (0.40 and above) and compare each band with observed attrition. | A band only means something if the steps climb. The cut points are illustrative. |
| 9. Explain | SHAP values for the selected model, added up per original column. | Shows what the model leans on, in HR terms. |
| 10. Check groups | Compare flagged rate, recall and ROC-AUC across groups, and flag groups too small to trust (n < 30 or fewer than 10 leavers). | Surfaces possible bias, and says when the data cannot support a conclusion. |

---

## The three models, explained

**Why three?** A simple model sets the bar and flexible models must earn their complexity. If a complicated model cannot beat logistic regression, the extra machinery is not worth it. All three use fixed, untuned settings, which is a deliberate simplification and keeps the comparison fair.

### 1. Logistic Regression
- **What it is:** gives every factor a weight, adds the weighted factors into one score, and turns that score into a probability between 0 and 1. Overtime pushes the score up, satisfaction pushes it down.
- **Strengths:** simple, fast, and easy to read. Weights can be inspected directly. Usually well-behaved on small data.
- **Weaknesses:** assumes factors combine additively, so it misses interactions (for example, overtime mattering more for new joiners) unless they are built in.
- **Settings:** regularisation strength C = 0.5, up to 2,000 iterations.

### 2. Random Forest
- **What it is:** grows 300 decision trees, each on a random slice of employees and a random subset of factors, then averages their votes. A single tree asks a chain of yes/no questions ("overtime? tenure under 3 years?"). Averaging many trees cancels out their individual quirks.
- **Strengths:** captures non-linear effects and interactions automatically; resistant to overfitting through averaging.
- **Weaknesses:** harder to interpret, and its probabilities tend to be compressed towards the middle rather than well calibrated.
- **Settings:** 300 trees, at least 5 employees per leaf.

### 3. Gradient Boosting
- **What it is:** builds many small trees one after another, and each new tree focuses on the mistakes the earlier ones made. Together they form a strong predictor.
- **Strengths:** often the most accurate on tabular data; flexible.
- **Weaknesses:** sensitive to settings, can overfit small datasets, and is the hardest of the three to explain without SHAP.
- **Settings:** 150 shallow trees (depth 2), learning rate 0.05.

---

## How the "best" model is chosen
1. **Metric: PR-AUC (average precision).** Only about 16% of employees leave, so "predict everyone stays" is 84% accurate and useless. PR-AUC focuses on the rare group and has a no-skill baseline equal to the leaver rate, which makes it easy to judge.
2. **Data: cross-validation on the training split only.** The model with the highest mean cross-validated PR-AUC is selected. The held-out test set plays no part in the decision.
3. **Reporting: all three, side by side.** Standard deviations and test intervals are shown so you can see when models are effectively tied.
4. **What "best" means here:** best on this dataset under this protocol. It is not a claim about the best algorithm in general. When models are within noise of each other, prefer the simpler one.

## Metrics glossary

| Term | Plain meaning |
|---|---|
| **ROC-AUC** | How well the model ranks leavers above stayers. 0.5 is a coin flip, 1.0 is perfect. |
| **PR-AUC** | Like ROC-AUC but focused on the rare group (leavers). A no-skill model scores about the leaver rate. |
| **Brier score** | Average squared error of the predicted probabilities. Lower is better. A no-skill model scores about p(1-p). |
| **Precision** | Of the employees flagged, the share who actually left. |
| **Recall** | Of the employees who left, the share the model caught. |
| **F1** | One number balancing precision and recall. |
| **Threshold** | The probability above which an employee is flagged. |
| **Cross-validation** | Rotating which fifth of the training data is used for testing, to get a steadier estimate. |
| **Bootstrap interval** | A range from re-sampling the test results many times. A wide range means the test set is too small to be sure. |
| **Wilson interval** | A reliable confidence interval for percentages such as group attrition rates. |
| **SHAP** | A method that splits one prediction into how much each factor pushed it up or down. |

---

## Data and sources
- **Primary dataset:** IBM HR Analytics Employee Attrition & Performance, on Kaggle: 1,470 employees, 35 columns, 16.1% marked as having left. It is a **fictional** dataset created by IBM data scientists, so findings describe the method, not any real workforce. It is about ten years old and a one-time snapshot.
- **Licence:** the dataset's terms are loosely specified in public sources, so the CSV is **not included** in this repository. Download it from the Kaggle page, put it in `data/raw/`, and check the terms before redistributing it.
- **Demo data:** with no file present the app generates a synthetic employee table. Its patterns are planted by `modules/demo_data.py` to show the workbench working. It says nothing about real people.
- **Your own data:** use the "Data and settings" menu in the app.

## Results on the IBM sample
Gender, marital status and age were kept out of the model. The held-out set has 294 employees, 47 of whom left.

| Model | CV PR-AUC (±sd) | Test ROC-AUC | Test PR-AUC | Brier |
|:--|--:|--:|--:|--:|
| **Logistic Regression** (selected) | 0.637 ± 0.050 | 0.798 | 0.584 | 0.099 |
| Random Forest | 0.561 ± 0.053 | 0.786 | 0.447 | 0.111 |
| Gradient Boosting | 0.594 ± 0.035 | 0.805 | 0.486 | 0.108 |

A no-skill model scores a PR-AUC of about 0.16 and a Brier score of about 0.135. For the selected model, bootstrap 95% intervals are ROC-AUC 0.72 to 0.87 and PR-AUC 0.43 to 0.71. At the chosen threshold (0.41) it caught 19 of 47 leavers (recall 0.40), and 12 of the 31 employees it flagged stayed (precision 0.61).

| Risk band | Employees | Leavers | Observed attrition |
|:--|--:|--:|--:|
| Low (<0.20) | 222 | 17 | 7.7% |
| Medium (0.20 to 0.40) | 40 | 10 | 25.0% |
| High (0.40 and above) | 32 | 20 | 62.5% |

### What the results do and do not show
- **Better than chance, not precise.** PR-AUC of 0.58 against about 0.16 for no skill, but the interval is wide because only 47 leavers were held out.
- **Simple beat complex, not decisively.** Logistic Regression led on cross-validation, but all three models are close and their test intervals overlap.
- **The staircase climbs.** Observed attrition rises from 7.7% to 25.0% to 62.5%. Medium and High together hold 24% of employees and 64% of leavers.
- **Many leavers are still missed.** 28 of 47 at the chosen threshold, and 17 leavers sit in the Low band. A lower threshold catches more but raises false alarms, and where to set it is an HR judgement.
- **Protected attributes added little.** Including them moved test ROC-AUC from 0.798 to 0.814, within the interval.
- **Leaving them out did not erase group differences.** Single employees were flagged at 22.7% against 6.0% for married employees, and recall was 0.25 for age 40+ against 0.50 for ages 30 to 39. Other columns may act as stand-ins, but the groups are small (for example 4 leavers among divorced employees) and no significance tests were run.
- **SHAP shows what the model uses, not what causes attrition.** OverTime, TotalWorkingYears and StockOptionLevel ranked highest. For leavers, tenure-type columns are measured at exit in this snapshot, which may exaggerate their signal.

---

## Run it
```
pip install -r requirements.txt
streamlit run app.py
```
Optional, with the IBM CSV in `data/raw/`:
```
python evaluation/run_evaluation.py
```
This writes the full comparison to `results/results.md`.

## Using your own data
- Upload a CSV with an `Attrition` column (Yes/No).
- Column names should resemble the IBM file (`Department`, `JobRole`, `OverTime`, `YearsAtCompany`, `JobSatisfaction`, ...). Views appear for the columns that exist. Column mapping is on the roadmap.
- Remove names and direct identifiers first, and check the data-protection rules that apply to you.

## Responsible use
- Use it for group-level questions, such as which teams to look into, never to judge an individual.
- Treat every SHAP driver as a question to investigate, not a cause.
- Do not use individual scores for hiring, firing, promotion or surveillance.
- Keep a human decision-maker in the loop and review fairness on your own data before acting.

## Scope and what comes next
StaySignal is built to show a rigorous method end to end, so its limits are mostly about scope, and each one has a planned next step.

- **A public teaching dataset.** The IBM sample is fictional and a one-time snapshot. That makes it a good fit for demonstrating the method and comparing results with other people's work. Findings describe how the method behaves, not any real organisation, so the natural next step is running it on a real company's data with proper dates.
- **Tested on unseen employees, not yet on the future.** Held-out testing shows the models can pick out likely leavers among people they did not train on. Testing forward in time (train on earlier periods, predict later ones) needs dated records and is the next validation step.
- **A strong baseline, kept deliberately simple.** All three models use fixed settings, one train/test split and uncalibrated probabilities. That keeps the comparison fair and easy to follow, and the confidence intervals show how far to trust each number. Tuning, repeated cross-validation and calibration are on the roadmap.
- **Patterns that point the way, not proof of cause.** SHAP and the group checks show where HR should look, and every driver comes with a question to investigate. Confirming causes takes follow-up with employees and ideally a controlled pilot. The group checks use small groups, so they work as leads rather than conclusions.

Still to build: column mapping for other companies' files, report export, a database layer and a formal fairness audit.

## Roadmap
Column mapping and data checks · downloadable written report · baseline comparison against simple rules ("does the model beat flagging everyone who works overtime?") · repeated cross-validation · a one-standard-error rule for model choice · calibration · time-based validation · a cost and break-even layer.

## References (verify each before relying on it)
- IBM HR Analytics Employee Attrition & Performance, Kaggle: https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset
- Lundberg & Lee (2017). *A Unified Approach to Interpreting Model Predictions.* NeurIPS.
- Breiman (2001). *Random Forests.* Machine Learning, 45.
- Friedman (2001). *Greedy Function Approximation: A Gradient Boosting Machine.* Annals of Statistics.
- Saito & Rehmsmeier (2015). *The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets.* PLoS ONE.
- Brier (1950). *Verification of Forecasts Expressed in Terms of Probability.* Monthly Weather Review.
- Efron & Tibshirani (1993). *An Introduction to the Bootstrap.* Chapman & Hall.
- Wilson (1927). Probable inference, the law of succession, and statistical inference. *Journal of the American Statistical Association.*
- Pedregosa et al. (2011). *Scikit-learn: Machine Learning in Python.* JMLR.
