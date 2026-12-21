RAG using the embedding model to generate the vector,
for each different LLM it have its own internal embedding model,
how does RAG information being used in the different LLM?

text embedding just have summarized the information which is missing
details inside text, which LLM need a more accurate and detail information
from the text. So that LLM use its own self-attention model for embedding the
text.


1. Why Self-Attention Over RNNs?
    Full Parallelization (Training Speed): An RNN processes tokens one at a time ($h_t$ depends on $h_{t-1}$), so GPUs sit idle waiting for previous steps. Self-attention computes relationships for all tokens simultaneously using matrix multiplication.Long-Range Dependencies ($O(1)$ Path Length): In an RNN, information from token 1 has to survive $n$ sequential hidden-state updates to reach token $n$, causing vanishing gradients and forgotten context. In self-attention, every token connects directly to every other token in a single step ($O(1)$ path length).The Trade-off (Good to Mention): Standard self-attention scales $O(n^2)$ in sequence length (since it computes an $n \times n$ score matrix), whereas RNNs scale $O(n)$ in compute and use constant memory per step.
2. Why Causal Masking?Prevents "Cheating" During Training: 
    In decoder-only LLMs, the entire sequence is fed in at once for parallel training. Without a causal mask, predicting token $t+1$ would be trivial because the model could simply look right at token $t+1$ in the input keys and values.Matches Autoregressive Inference: At generation time, future tokens don't exist yet. Setting all future positions ($j > i$) to $-\infty$ before softmax forces their attention weights to exactly 0.0, guaranteeing the model learns to rely only on past and current context.
3. Why Scale by $\sqrt{d_k}$?Controls Dot-Product Variance: 
    If elements of $q$ and $k$ are independent with mean $0$ and variance $1$, their dot product $q \cdot k = \sum_{i=1}^{d_k} q_i k_i$ has mean $0$ and variance $d_k$ (standard deviation $\sqrt{d_k}$).Prevents Vanishing Gradients in Softmax: As $d_k$ grows large (e.g., $64$ or $128$), raw dot products grow huge in magnitude. Large logits push softmax into its flat, saturated tails (near 0 and 1), where the gradients become tiny, stalling learning.Fixes the Scale: Dividing by $\sqrt{d_k}$ brings the variance back to $1$, keeping softmax scores in a well-behaved region with healthy gradient flow.Quick 1-line memory hook:RNN vs. Attention: Parallel + direct connections (at the cost of $O(n^2)$).Causal Mask: No peeking into the future so parallel training matches token-by-token generation.$\sqrt{d_k}$ Scaling: Keeps variance = 1 so softmax doesn't saturate and kill gradients.



Main Ways to Reduce Hallucinations
1. RAG (Retrieval-Augmented Generation) & Grounding:

    Fetch verified facts from your own documents, database, or web search and pass them into the prompt as context.

    Instruct the model: "Answer only using the provided context. If the answer isn't there, say you don't know."

2. Allowing an "Escape Hatch" in Prompts & Schemas:

    If you force a model to always pick an answer (or return a non-null field), it will guess. Using nullable fields (like str | None in Pydantic) or an explicit "unknown" / "insufficient_info" option lets it abstain instead of fabricating.

3. Structured Outputs & Validation:

    Using JSON Schema / Pydantic constrains the format and allowed values (e.g., enum), and @model_validator + retry loops catch contradictions (like the status vs. decision mismatch you tested earlier).

4. Lower Randomness (on models that support it):

    Lowering temperature / top_p (or using greedy decoding) makes factual answers more deterministic—though note that it doesn't fix missing knowledge on its own; it just makes the model give its single most confident guess (which can still be wrong).

5. Citations & Verification Steps:

    Ask the model to quote or cite the exact source snippet it used, and run automated checks (or a second LLM pass / unit tests for code) to verify those claims match the actual source.