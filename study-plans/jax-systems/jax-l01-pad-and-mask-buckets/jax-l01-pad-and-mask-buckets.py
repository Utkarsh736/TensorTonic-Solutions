import jax
import jax.numpy as jnp

def _pad_to_bucket_jit(
    tokens: jax.Array,
    lengths: jax.Array,
    pad_id: int,
    *,
    length: int,
) -> tuple[jax.Array, jax.Array]:
    tokens_i32 = jnp.asarray(tokens, dtype=jnp.int32)
    lengths_i32 = jnp.asarray(lengths, dtype=jnp.int32)

    batch_size = lengths_i32.shape[0]
    starts = jnp.cumsum(lengths_i32) - lengths_i32  # (B,)
    cols = jnp.arange(length, dtype=jnp.int32)[None, :]  # (1, L)

    mask = cols < lengths_i32[:, None]  # (B, L)
    raw_indices = starts[:, None] + cols  # (B, L)
    safe_indices = jnp.clip(raw_indices, 0, max(tokens_i32.shape[0] - 1, 0))

    gathered = tokens_i32[safe_indices]
    padded = jnp.where(mask, gathered, jnp.int32(pad_id))
    return padded, mask


_pad_to_bucket_compiled = jax.jit(_pad_to_bucket_jit, static_argnames=("length",))

def pad_to_bucket(tokens: jax.Array, lengths: jax.Array, buckets: list[int], pad_id: int) -> dict:
    """
    Returns a dict with tokens, an int32 JAX array of shape (B, L), and mask, a bool JAX array of shape (B, L).
    """
    max_len = int(jnp.max(lengths)) if lengths.shape[0] > 0 else 0
    eligible = [b for b in buckets if b >= max_len]
    length = min(eligible)

    padded_tokens, mask = _pad_to_bucket_compiled(
        tokens,
        lengths,
        int(pad_id),
        length=length,
    )
    return {"tokens": padded_tokens, "mask": mask}
