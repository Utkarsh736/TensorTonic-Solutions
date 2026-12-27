import jax
import jax.numpy as jnp

def logistic_value_and_grad(params: dict, x: jax.Array, y: jax.Array, l2: float) -> dict:
    """
    Returns a dict with the float32 scalar loss and a grads dict with keys w and b.
    """
    x_f32 = jnp.asarray(x, dtype=jnp.float32)
    y_f32 = jnp.asarray(y, dtype=jnp.float32)
    params_f32 = {
        "w": jnp.asarray(params["w"], dtype=jnp.float32),
        "b": jnp.asarray(params["b"], dtype=jnp.float32),
    }
    l2_f32 = jnp.float32(l2)

    def loss_fn(p: dict[str, jax.Array]) -> jax.Array:
        logits = x_f32 @ p["w"] + p["b"]
        # softplus(z) = log(1 + exp(z)) stays finite for large logits without exp overflow
        per_example = jax.nn.softplus(logits) - y_f32 * logits
        data_loss = jnp.mean(per_example)
        reg_loss = jnp.float32(0.5) * l2_f32 * jnp.sum(p["w"] * p["w"])
        return jnp.asarray(data_loss + reg_loss, dtype=jnp.float32)

    loss, grads = jax.value_and_grad(loss_fn)(params_f32)
    return {
        "loss": loss,
        "grads": {
            "w": jnp.asarray(grads["w"], dtype=jnp.float32),
            "b": jnp.asarray(grads["b"], dtype=jnp.float32),
        },
    }
