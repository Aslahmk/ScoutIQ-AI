from sklearn.feature_extraction.text import TfidfVectorizer

documents = [
    "passing dribbling",
    "tackling defending",
    "passing shooting"
]

# Create TF-IDF vectorizer
vectorizer = TfidfVectorizer()

# Convert documents into vectors
vectors = vectorizer.fit_transform(documents)

# Display vocabulary
print("Vocabulary:")
print(vectorizer.get_feature_names_out())

# Display document vectors
print("\nDocument vectors:")
print(vectors.toarray())

