# Machine Learning Fundamentals

## Supervised vs Unsupervised Learning
Supervised learning trains a model on labeled examples where each input has a known target answer, such as classifying sentences as positive or negative sentiment.
Unsupervised learning finds structure in unlabeled data without target answers, such as grouping similar documents through clustering.

## Data Splits and Data Leakage
A machine learning dataset should be split into three independent sets: training, validation, and testing.
The training set teaches the model patterns, the validation set is used to tune hyperparameters like alpha or model choice, and the testing set gives a final unbiased score on unseen data.
Data leakage happens when information from the validation or test set leaks into training, such as fitting a TF-IDF vectorizer on the entire dataset before splitting or duplicating sentences across training and testing files.
Always place preprocessing steps like TfidfVectorizer inside a scikit-learn Pipeline during cross-validation to prevent data leakage.

## Overfitting and Underfitting
Overfitting occurs when a model memorizes the training data and gets near-100% training accuracy, but performs significantly worse on unseen validation data.
Underfitting occurs when a model is too simple to capture real patterns, resulting in poor scores on both training and validation data.
Regularization, more diverse training examples, and cross-validation help reduce overfitting.

## Text Vectorization (TF-IDF and N-grams)
TF-IDF stands for Term Frequency-Inverse Document Frequency and turns text into weighted numerical vectors.
Term Frequency measures how often a word appears in a document, while Inverse Document Frequency reduces the weight of words that appear across almost every document.
N-grams capture multi-word phrases; for example, bigrams like "not good" preserve negation context that single words (unigrams) might lose.

## Classification Metrics
Accuracy measures the percentage of total predictions that were correct, but can be misleading when classes are imbalanced.
Precision measures how many predicted positive examples were actually positive.
Recall measures how many real positive examples the model successfully found.
F1-score is the harmonic mean of Precision and Recall, balancing both metrics into a single number.

## Naive Bayes vs Logistic Regression
Multinomial Naive Bayes is a fast probabilistic text classifier that assumes word features are conditionally independent given the class, and uses Laplace smoothing controlled by the alpha hyperparameter.
Logistic Regression is a linear discriminative model that learns a weight for each feature and often generalizes well on TF-IDF text vectors when regularized properly.
