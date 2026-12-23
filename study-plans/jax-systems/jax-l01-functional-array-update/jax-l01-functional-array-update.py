import jax
import jax.numpy as jnp

def weighted_histogram(counts: jax.Array, indices: jax.Array, weights: jax.Array) -> jax.Array:
    """
    Returns a new float32 array of shape (K,) holding counts plus every weight added into the bin named by its index, with out-of-range indices ignored.
    """
    counts = jnp.asarray(counts, dtype=jnp.float32)
    indices = jnp.asarray(indices, dtype=jnp.int32)
    weights = jnp.asarray(weights, dtype=jnp.float32)

    k = counts.shape[0]
    valid = (indices >= 0) & (indices < k)
    safe_indices = jnp.where(valid, indices, 0)
    safe_weights = jnp.where(valid, weights, jnp.float32(0.0))

    return counts.at[safe_indices].add(safe_weights, mode="drop")
