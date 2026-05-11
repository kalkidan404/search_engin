import os
import math
import string
from collections import defaultdict, Counter

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')


DOCUMENT_PATH = "documents"

documents = {}

for filename in os.listdir(DOCUMENT_PATH):

    if filename.endswith('.txt'):

        with open(
            os.path.join(DOCUMENT_PATH, filename),
            'r',
            encoding='utf-8'
        ) as file:

            documents[filename] = file.read()

stop_words = set(stopwords.words('english'))


def preprocess(text):

    # Convert to lowercase
    text = text.lower()

    # Remove punctuation
    text = text.translate(
        str.maketrans('', '', string.punctuation)
    )

    # Tokenization
    tokens = word_tokenize(text)

    # Remove stopwords
    tokens = [
        word for word in tokens
        if word not in stop_words
    ]

    return tokens

processed_docs = {}

for doc_id, text in documents.items():

    processed_docs[doc_id] = preprocess(text)

print("PREPROCESSED DOCUMENTS")

for doc, words in processed_docs.items():
    print(doc, ":", words)


# CREATE INVERTED INDEX


inverted_index = defaultdict(list)

for doc_id, tokens in processed_docs.items():

    for token in tokens:

        if doc_id not in inverted_index[token]:
            inverted_index[token].append(doc_id)

print("INVERTED INDEX")

for word, docs in inverted_index.items():
    print(word, "->", docs)


# TERM FREQUENCY (TF)
term_frequency = {}

for doc_id, tokens in processed_docs.items():

    tf = Counter(tokens)

    term_frequency[doc_id] = tf
# INVERSE DOCUMENT FREQUENCY (IDF)


idf = {}

N = len(processed_docs)

for term in inverted_index:

    df = len(inverted_index[term])

    idf[term] = math.log(N / df)
# TF-IDF VECTOR CREATION

vectors = {}

for doc_id, tf in term_frequency.items():

    vector = {}

    for term, freq in tf.items():

        vector[term] = freq * idf[term]

    vectors[doc_id] = vector

# COSINE SIMILARITY FUNCTION
def cosine_similarity(vec1, vec2):

    intersection = set(vec1.keys()) & set(vec2.keys())

    numerator = sum(
        vec1[x] * vec2[x]
        for x in intersection
    )

    sum1 = sum(value ** 2 for value in vec1.values())

    sum2 = sum(value ** 2 for value in vec2.values())

    denominator = math.sqrt(sum1) * math.sqrt(sum2)

    if denominator == 0:
        return 0

    return numerator / denominator

# SEARCH FUNCTION
def search(query):

    # Preprocess query
    query_tokens = preprocess(query)

    # Query TF
    query_tf = Counter(query_tokens)

    # Query Vector
    query_vector = {}

    for term, freq in query_tf.items():

        if term in idf:
            query_vector[term] = freq * idf[term]

    # Similarity scores
    scores = {}

    for doc_id, doc_vector in vectors.items():

        score = cosine_similarity(
            query_vector,
            doc_vector
        )

        scores[doc_id] = score

    # Ranking
    ranked_results = sorted(
        scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    return ranked_results

# USER QUERY

query = input("\nEnter Search Query: ")

results = search(query)

# DISPLAY RANKED RESULTS
print("RANKED RESULTS")
for doc, score in results:

    if score > 0:
        print(f"{doc} --> {score:.4f}")


relevant_docs = {'doc2.txt'}



# RETRIEVED DOCUMENTS

retrieved_docs = set()

for doc, score in results:

    if score > 0:
        retrieved_docs.add(doc)



print("EVALUATION")


print("Retrieved Documents:", retrieved_docs)

print("Relevant Documents:", relevant_docs)


# TRUE POSITIVE

true_positive = len(
    retrieved_docs & relevant_docs
)

# PRECISION

if len(retrieved_docs) > 0:

    precision = (
        true_positive / len(retrieved_docs)
    )

else:
    precision = 0

# RECALL


if len(relevant_docs) > 0:

    recall = (
        true_positive / len(relevant_docs)
    )

else:
    recall = 0



# F-MEASURE

if precision + recall > 0:

    f_measure = (
        2 * precision * recall
    ) / (precision + recall)

else:
    f_measure = 0



# DISPLAY METRICS

print(f"\nPrecision: {precision:.4f}")

print(f"Recall: {recall:.4f}")

print(f"F-Measure: {f_measure:.4f}")



# FINAL SEARCH RESULTS

print("\n==============================")
print("FINAL SEARCH RESULTS")
print("==============================")

for doc, score in results:

    if score > 0:

        print(f"\nDocument: {doc}")

        print(f"Similarity Score: {score:.4f}")

        print("Document Content:")

        print(documents[doc])