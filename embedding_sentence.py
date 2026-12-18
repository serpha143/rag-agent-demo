from sentence_transformers import SentenceTransformer, SimilarityFunction


model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


sentences_1 = [
    "This is a example sentence.",
    "How do you like this model?",
    "This is a test sentence for embedding.",
    "Sentence embeddings are useful for many NLP tasks.",
    "I love working with natural language processing.",
    "Sentence embeddings support numerous NLP applications.",
]
sentences_2 = [
    "This is a test sentence for embedding.",
    "What is your favorite NLP model?",
    "Sentence embeddings can be used for semantic search.",
    "I enjoy exploring different NLP techniques.",
    "Sentence embeddings support numerous NLP applications."
]
pargraphs = [
    "This is a example paragraph. It contains multiple sentences for testing.What is your favorite NLP model? Sentence embeddings can be used for semantic search. I enjoy exploring different NLP techniques.",
    "This is a test paragraph for embedding. It contains multiple sentences for testing. Sentence embeddings are useful for many NLP tasks. I love working with natural language processing.",
]
embeddings_1 = model.encode(sentences_1)
embeddings_2 = model.encode(sentences_2)
embeddings_paragraphs = model.encode(pargraphs)
#model.similarity_fn_name = SimilarityFunction.DOT_PRODUCT
    
similarity_matrix = model.similarity(embeddings_1, embeddings_1)
for idx_i, sentence1 in enumerate(sentences_1):
    print(sentence1)
    for idx_j, sentence2 in enumerate(sentences_1):
        print(f" - {sentence2:<30}: {similarity_matrix[idx_i][idx_j]:.4f}")

