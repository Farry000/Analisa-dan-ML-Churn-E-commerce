# Machine-Learning-Project-E-Commerce-Customer-Churn-Prediction

A machine learning project to predict e-commerce customers who are likely to churn (stop using the application), so the company can focus its promotions only on customers at risk of leaving and keep promotional spending efficient.
The dataset contains 3,941 rows and 11 columns (Tenure, WarehouseToHome, NumberOfDeviceRegistered, PreferedOrderCat, SatisfactionScore, MaritalStatus, NumberOfAddress, Complain, DaySinceLastOrder, CashbackAmount, and the target Churn). Duplicate rows were removed (671 rows) and missing values in Tenure, WarehouseToHome, and DaySinceLastOrder were imputed with the median. The data was then split into 80% train and 20% test using stratification, because churned customers make up only about 16% of the data.
Preprocessing uses a ColumnTransformer, namely One-Hot Encoding for categorical features and MinMaxScaler for numerical features, combined in a Pipeline to prevent data leakage.

Modeling starts with a Rule Based Model (non-ML) as a baseline, followed by experiments with 9 models: Logistic Regression, Decision Tree, KNN, Voting Classifier (hard and soft), Stacking, Random Forest, Gradient Boosting, and XGBoost.
The experiments were run in several scenarios: base model, outlier removal, class weighting, threshold tuning, and resampling with SMOTE-NC.
Model performance is evaluated with F1-Score as the main metric (the balance between precision and recall on the churn class), along with Recall (how many churned customers are detected), Precision (how accurate the churn predictions are), F2-Score (which puts more weight on recall), and PR-AUC (probability quality on imbalanced data).

Experiment results on the test set (F1-Score for the churn class):

| Scenario | Best Model | F1-Score |
|---|---|---|
| Rule Based | Rule Based | 0.337 |
| Base Model | XGBoost | 0.794 |
| Outlier Removal | Random Forest | 0.692 |
| Class Weighting | XGBoost (Weighted) | 0.789 |
| Threshold Tuning (0.30) | XGBoost | 0.805 |
| Resampling (SMOTE-NC) | XGBoost | 0.711 |

XGBoost was consistently the best model, while outlier removal and resampling actually lowered performance. XGBoost with the base model scenario (no outlier removal and no resampling) was therefore selected for Hyperparameter Tuning.
Hyperparameter Tuning uses Optuna (TPE Sampler, 30 trials, 5-fold Stratified CV) to find the best parameter combination, resulting in n_estimators=103, max_depth=9, learning_rate=0.282, subsample=0.977, colsample_bytree=0.858, min_child_weight=1, and gamma=0.059.

After Hyperparameter Tuning, the best machine learning model is the tuned XGBoost, with the following results on the test set: F1-Score 0.802, Recall 0.794, Precision 0.810, F2-Score 0.797, PR-AUC 0.854, and accuracy 0.94. Compared with XGBoost before tuning (F1-Score 0.794), precision improved from 0.794 to 0.810 while recall stayed the same.
According to Feature Importance, Tenure and Complain are the most influential features for churn (about 39% of total importance), followed by DaySinceLastOrder and CashbackAmount. In other words, new customers, customers who have filed complaints, and customers who have not ordered for a long time are at higher risk of churn and can be prioritized for promotions.
