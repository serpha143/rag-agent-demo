RAG using the embedding model to generate the vector,
for each different LLM it have its own internal embedding model,
how does RAG information being used in the different LLM?

text embedding just have summarized the information which is missing
details inside text, which LLM need a more accurate and detail information
from the text. So that LLM use its own self-attention model for embedding the
text.
