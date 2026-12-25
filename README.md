# Random Forest Classifier - Practice Model

Quick prototype model built to practice `RandomForestClassifier` workflows, train/test evaluation, and `GridSearchCV` hyperparameter tuning ahead of the **ForestShield** YSTE environmental susceptibility model.

- Generates a synthetic 1,000-sample binary classification dataset (`20` features, `15` informative, `5` redundant) via `make_classification`.
- Splits data 80/20 (`train_test_split`) and evaluates a baseline `RandomForestClassifier` (`0.90` test accuracy).
- Runs `GridSearchCV` across `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, and `max_features`, improving test accuracy to `0.92` (with `best_score_` `0.9088` on CV).

Helped me understand the train/test split which I used within my ResNet50 CNN detection model and the main Random Forest susceptibility model. 


