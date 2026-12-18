import numpy as np


def softmax(x: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax."""
    # Subtract each row's max so the largest exponent is exp(0) = 1 (prevents overflow)
    x_max = np.max(x, axis=-1, keepdims=True)
    exp_x = np.exp(x - x_max)
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


def scaled_dot_product_attention(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    causal: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Computes Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) @ V.

    Supports:
      - 2D: Q/K (seq_len, d_k), V (seq_len, d_v)
      - 3D: Q/K (batch, seq_len, d_k), V (batch, seq_len, d_v)
    """
    d_k = Q.shape[-1]

    # 1. Raw similarity scores between every query and key, scaled by sqrt(d_k)
    #    np.swapaxes(K, -1, -2) swaps the last two dims for both 2D and 3D+ arrays
    scores = np.matmul(Q, np.swapaxes(K, -1, -2)) / np.sqrt(d_k)

    # 2. Causal mask: block token i from seeing future tokens j > i
    if causal:
        seq_len_q = Q.shape[-2]
        seq_len_k = K.shape[-2]
        # True strictly above the main diagonal (j > i), False on/below it
        mask = np.triu(np.ones((seq_len_q, seq_len_k), dtype=bool), k=1)
        scores = np.where(mask, -np.inf, scores)

    # 3. Convert scores into row-wise probabilities that sum to 1
    weights = softmax(scores)

    # 4. Weighted sum of Values
    output = np.matmul(weights, V)

    return output, weights


if __name__ == "__main__":
    rng = np.random.default_rng(42)

    # --- Test 1: 2D unbatched ---
    seq_len, d_k, d_v = 4, 8, 6
    Q = rng.normal(size=(seq_len, d_k))
    K = rng.normal(size=(seq_len, d_k))
    V = rng.normal(size=(seq_len, d_v))

    out, weights = scaled_dot_product_attention(Q, K, V, causal=True)

    assert out.shape == (seq_len, d_v)
    assert weights.shape == (seq_len, seq_len)
    assert np.allclose(weights.sum(axis=-1), 1.0, atol=1e-6)
    assert np.all(np.triu(weights, k=1) == 0.0)

    # --- Test 2: Numerical stability (huge logits) ---
    out_big, w_big = scaled_dot_product_attention(Q * 100, K * 100, V, causal=True)
    assert np.isfinite(out_big).all() and np.isfinite(w_big).all()

    # --- Test 3: 3D batched ---
    batch = 2
    Qb = rng.normal(size=(batch, seq_len, d_k))
    Kb = rng.normal(size=(batch, seq_len, d_k))
    Vb = rng.normal(size=(batch, seq_len, d_v))

    out_b, w_b = scaled_dot_product_attention(Qb, Kb, Vb, causal=True)
    assert out_b.shape == (batch, seq_len, d_v)
    assert w_b.shape == (batch, seq_len, seq_len)
    assert np.allclose(w_b.sum(axis=-1), 1.0, atol=1e-6)
    assert np.all(np.triu(w_b, k=1) == 0.0)

    print("2D weights (notice the upper triangle is all 0.0):\n", np.round(weights, 3))
    print("\nAll checks passed!")