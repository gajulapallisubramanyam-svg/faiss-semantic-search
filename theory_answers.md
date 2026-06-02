# FAISS Theory Answers

## Q1: What is the difference between IndexFlatL2 and IndexFlatIP in FAISS? When would you use each?

### IndexFlatL2

- Uses Euclidean Distance (L2 Distance).
- Measures straight-line distance between vectors.
- Smaller distance means higher similarity.

### IndexFlatIP

- Uses Inner Product (Dot Product).
- Higher score means higher similarity.
- Commonly used with normalized vectors.

### Usage

Use IndexFlatL2:
- Distance-based similarity search
- General vector comparison

Use IndexFlatIP:
- Cosine similarity search
- Semantic search systems
- RAG applications

---

## Q2: Why do we normalize embeddings before adding to FAISS when we want cosine similarity?

Cosine similarity compares the direction of vectors rather than their magnitude.

By normalizing vectors to unit length:

||A|| = 1

||B|| = 1

Cosine Similarity becomes equivalent to the dot product.

Normalization ensures similarity is based on meaning rather than vector size.

---

## Q3: FAISS uses ANN (Approximate Nearest Neighbour) search. What does "approximate" mean here and why is it acceptable?

Approximate Nearest Neighbour (ANN) search finds vectors that are extremely close to the query vector instead of guaranteeing the exact nearest vector.

Benefits:

- Faster search
- Lower memory usage
- Scales to millions of vectors

Why acceptable?

In semantic search and RAG systems, slightly approximate results are usually good enough while providing significantly better performance.