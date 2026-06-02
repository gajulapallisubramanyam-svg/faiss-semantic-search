import numpy as np
import faiss
from sentence_transformers import SentenceTransformer


knowledge_base = [
    "You can reset your password by clicking the forgot password link.",
    "Billing issues can be resolved by contacting customer support.",
    "Users can update their account information from the profile page.",
    "Login problems may occur due to incorrect credentials.",
    "Two-factor authentication improves account security.",
    "Subscription plans can be upgraded anytime.",
    "Refund requests are processed within seven business days.",
    "Email verification is required for new accounts.",
    "Users can change notification settings in preferences.",
    "Account suspension occurs after multiple policy violations."
]


print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

embeddings = model.encode(knowledge_base)

print("\nEmbedding Matrix Shape:")
print(embeddings.shape)

# Convert embeddings to float32 (required by FAISS)
embeddings = np.array(embeddings).astype("float32")


# Normalize embeddings for cosine similarity behavior
faiss.normalize_L2(embeddings)

# Create FAISS Index
dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

# Add vectors to index
index.add(embeddings)

print("\nTotal Vectors Stored:")
print(index.ntotal)

def semantic_search(query, top_k=3):
    """
    Performs semantic search using FAISS
    """

    # Generate query embedding
    query_embedding = model.encode([query])

    query_embedding = np.array(query_embedding).astype("float32")

    # Normalize query vector
    faiss.normalize_L2(query_embedding)

    # Search Top-K results
    distances, indices = index.search(query_embedding, top_k)

    print("\n" + "=" * 90)
    print(f"Query: {query}")
    print("=" * 90)

    print(f"{'Rank':<10}{'Score':<15}{'Matched Sentence'}")
    print("-" * 90)

    for rank, idx in enumerate(indices[0], start=1):
        score = distances[0][rank - 1]

        print(
            f"{rank:<10}{score:<15.4f}{knowledge_base[idx]}"
        )

print("\n\nRunning Sample Queries...")

semantic_search("I forgot my password")

semantic_search("How can I get a refund?")

semantic_search("I cannot login to my account")
print("\n")
print("=" * 60)
print("FAISS Semantic Search Engine Ready")
print("Type 'exit' to quit")
print("=" * 60)

while True:

    user_query = input("\nEnter your query: ")

    if user_query.lower() == "exit":
        print("\nExiting Semantic Search Engine...")
        break

    semantic_search(user_query)