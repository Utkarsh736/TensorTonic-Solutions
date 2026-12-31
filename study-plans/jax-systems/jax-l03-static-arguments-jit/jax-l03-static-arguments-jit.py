import jax
import jax.numpy as jnp

def per_head_rms_norm(x: jax.Array, num_heads: int) -> dict:
    """
    Returns a dict with heads of shape (B, num_heads, T, D // num_heads) and merged of shape (B, T, D), both float32.
    """
    x_f32 = jnp.asarray(x, dtype=jnp.float32)
    b, t, d = x_f32.shape
    head_dim = d // num_heads

    heads = x_f32.reshape(b, t, num_heads, head_dim)
    heads = jnp.swapaxes(heads, 1, 2)

    mean_sq = jnp.mean(heads * heads, axis=-1, keepdims=True)
    inv_rms = jax.lax.rsqrt(mean_sq + jnp.float32(1e-6))
    normed_heads = heads * inv_rms

    merged = jnp.swapaxes(normed_heads, 1, 2).reshape(b, t, d)

    return {
        "heads": normed_heads,
        "merged": merged,
    }


per_head_rms_norm = jax.jit(per_head_rms_norm, static_argnames=("num_heads",))
