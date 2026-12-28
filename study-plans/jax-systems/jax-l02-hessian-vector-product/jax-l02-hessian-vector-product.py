import jax
import jax.numpy as jnp

def hessian_vector_product(w: jax.Array, v: jax.Array, x: jax.Array, y: jax.Array, alpha: float) -> jax.Array:
    """
    Returns the float32 Hessian-vector product of shape (D,).
    """
    w_f32 = jnp.asarray(w, dtype=jnp.float32)
    v_f32 = jnp.asarray(v, dtype=jnp.float32)
    x_f32 = jnp.asarray(x, dtype=jnp.float32)
    y_f32 = jnp.asarray(y, dtype=jnp.float32)
    alpha_f32 = jnp.asarray(alpha, dtype=jnp.float32)

    def loss_fn(weights: jax.Array) -> jax.Array:
        logits = x_f32 @ weights
        per_example = jax.nn.softplus(logits) - y_f32 * logits
        data_loss = jnp.mean(per_example)
        quartic_reg = jnp.asarray(0.25, dtype=jnp.float32) * alpha_f32 * jnp.sum(weights ** 4)
        return data_loss + quartic_reg

    grad_fn = jax.grad(loss_fn)
    _, hvp_vec = jax.jvp(grad_fn, (w_f32,), (v_f32,))
    return jnp.asarray(hvp_vec, dtype=jnp.float32)
