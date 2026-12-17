from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report

# STEP 1: Load our dataset
data = pd.read_csv("spam.csv")

print("Dataset loaded successfully!")

# STEP 2: Separate emails and their labels
X = data["message"].fillna("")
y = data["label"].str.lower().str.strip()

# STEP 3: Divide data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training emails:", len(X_train))
print("Testing emails:", len(X_test))

# STEP 4: Create the machine learning model
model = make_pipeline(
    CountVectorizer(),
    MultinomialNB()
)

# STEP 5: Train the model
print("Training the model...")

model.fit(X_train, y_train)

print("Model training completed!")

# STEP 6: Test the model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, predictions))
# Create confusion matrix
cm = confusion_matrix(
    y_test,
    predictions,
    labels=["spam", "ham"]
)
joblib.dump(cm, "confusion_matrix.pkl")

# Display confusion matrix
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Spam", "Ham"],
    yticklabels=["Spam", "Ham"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Email Spam Detection - Confusion Matrix")

plt.show()
results = {
    "Accuracy": accuracy_score(y_test, predictions),
    "Precision": precision_score(y_test, predictions, pos_label="spam"),
    "Recall": recall_score(y_test, predictions, pos_label="spam"),
    "F1 Score": f1_score(y_test, predictions, pos_label="spam")
}

joblib.dump(results, "model_results.pkl")
# STEP 7: Save the trained model
joblib.dump(model, "spam_model.pkl")

print("\nModel saved successfully!")
