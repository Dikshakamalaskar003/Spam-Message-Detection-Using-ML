import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
""" train_test_split is a function from sklearn.model_selection used to divide a dataset into 
training and testing subsets for building and evaluating machine learning models."""
from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression

df = pd.read_csv(
    "spam.csv",
    encoding="latin1",
    usecols=[0,1],
    names=["label", "message"],
    header=0
)

# print(df.shape)
# print(df.head())

#column: Column names,df.info:Data types,Missing values,Whether labels are text or numbers
# print(df.columns)
# print(df.info())

#tail : print last 5 line default
# print(df.tail())

#count many spam and ham messages we have:
# print(df["label"].value_counts())

#1.Convert labels(ham and spam) to numbers ML models cannot understand text labels
df['label_num']=df['label'].map({'ham':0 ,'spam':1})
print(df.head())

#2.Convert Text to Numbers
""" for this we will use TF-IDF
TF → How often a word appears in a message
IDF → How important that word is across all messages
"""
# 2.1 Convert text into numerical vectors
vectorizer = TfidfVectorizer(stop_words='english')

#"X is a TF-IDF feature matrix where each row represents a message and each 
# column represents a word weighted by its importance across the dataset.”
X = vectorizer.fit_transform(df['message'])
y = df['label_num']
#print(y)
print(X.shape)


# Split data: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

# Create model
model = LogisticRegression(max_iter=1000)

# Train model
model.fit(X_train, y_train)

print("Model training completed!")

# Now Make Predictions & Evaluate the Model

# Make predictions
y_pred = model.predict(X_test)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Detailed report
#classification_report() shows how well each class is predicted, 
# exposing false alarms and missed detections that accuracy hides.
print(classification_report(y_test, y_pred))

