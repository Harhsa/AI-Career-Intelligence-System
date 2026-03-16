import pandas as pd
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

print("Loading dataset...")

# load dataset
df = pd.read_csv("jobs.csv")

# check columns
print(df.columns)

# adjust column names if needed
text_column = "job_description"
role_column = "job_title"

df = df[[text_column, role_column]]

df = df.dropna()

# reduce dataset size to make training faster
df = df.sample(20000)

X = df[text_column]
y = df[role_column]

print("Vectorizing text...")

vectorizer = TfidfVectorizer(stop_words="english", max_features=3000)

X_vec = vectorizer.fit_transform(X)

print("Training model...")

model = LogisticRegression(max_iter=200)

model.fit(X_vec, y)

# save model
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("Model trained and saved successfully")