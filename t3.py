# -*- coding: utf-8 -*-
"""
Created on Mon Jul 27 03:18:35 2026

@author: DELL
"""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

data = {
    'Career_Path': [
        'Data Scientist',
        'Cybersecurity Analyst',
        'Mobile App Developer',
        'Systems Architect',
        'Database Administrator'
    ],
    'Required_Stack': [
        'Python Statistics MachineLearning SQL Pandas',
        'Networks Security Linux Cryptography Python',
        'Flutter Dart Swift Kotlin Mobile UI',
        'AWS Docker Kubernetes Microservices Linux',
        'SQL PostgreSQL Oracle Database Tuning'
    ]
}

df = pd.DataFrame(data)

print("--- Career Path Matcher ---")
for idx, row in df.iterrows():
    print(f"- {row['Career_Path']}")

inp1 = input("Enter core technology 1: ")
inp2 = input("Enter core technology 2: ")
inp3 = input("Enter core technology 3: ")

user_profile = f"{inp1} {inp2} {inp3}"

corpus = df['Required_Stack'].tolist()
corpus.append(user_profile)

vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(corpus)

similarity_scores = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1])
scores = similarity_scores.flatten()

df['Match_Score'] = scores

ranked_df = df.sort_values(by='Match_Score', ascending=False)
top_matches = ranked_df.head(3)

print("\nTOP 3 MATCHING RECOMMENDATIONS:")
for idx, row in top_matches.iterrows():
    fit_percentage = round(row['Match_Score'] * 100, 2)
    print(f"\nPath: {row['Career_Path']}")
    print(f"Match Confidence: {fit_percentage}%")
    print(f"Stack: {row['Required_Stack']}")