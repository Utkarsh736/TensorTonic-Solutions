import jax
import jax.numpy as jnp

def masked_mean(x: jax.Array, mask: jax.Array, axis: int) -> jax.Array:
    """
    Returns a float32 array with the shape of x without the given axis, holding the mean of the valid entries.
    """
    x_f32 = jnp.asarray(x, dtype=jnp.float32)
    mask_bool = jnp.asarray(mask, dtype=jnp.bool_)

    mask_b = jnp.broadcast_to(mask_bool, x_f32.shape)

    masked_sum = jnp.sum(jnp.where(mask_b, x_f32, jnp.float32(0.0)), axis=axis)
    valid_count = jnp.sum(mask_b.astype(jnp.float32), axis=axis)

    safe_count = jnp.where(valid_count > 0, valid_count, jnp.float32(1.0))
    return jnp.where(valid_count > 0, masked_sum / safe_count, jnp.float32(0.0))
