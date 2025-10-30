import pandas as pd
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

df = pd.read_csv("Sensor_Ring_QA.csv", encoding="utf-8")


def clean_text(text):
    text = text.lower()
    text = re.sub(r'\W', ' ', text)
    return text.strip()

df["Question"] = df["Question"].apply(clean_text)

vectorizer = TfidfVectorizer()
question_vectors = vectorizer.fit_transform(df["Question"])

def get_answer(user_query):
    user_query = clean_text(user_query)
    user_vector = vectorizer.transform([user_query])
    
    similarity = cosine_similarity(user_vector, question_vectors).flatten()
    best_match_idx = np.argmax(similarity)
    
    if similarity[best_match_idx] > 0.2:
        return df["Answer"][best_match_idx]
    else:
        return "Sorry, I couldn't find a matching answer. Please rephrase your question."

while True:
    user_input = input("\nAsk a question (or type 'exit' to stop): ")
    if user_input.lower() == "exit":
        break
    print(get_answer(user_input))