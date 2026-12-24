import jax
import jax.numpy as jnp

def dropout_masks(seed: int, num_layers: int, shape: list[int], keep_prob: float) -> jax.Array:
    """
    Returns a bool array of shape (num_layers, followed by the entries of shape) holding one dropout keep mask per layer.
    """
    key = jax.random.key(seed)
    mask_shape = tuple(shape)
    masks = []

    for _ in range(num_layers):
        key, subkey = jax.random.split(key)
        mask = jax.random.bernoulli(subkey, p=keep_prob, shape=mask_shape)
        masks.append(mask)

    return jnp.stack(masks, axis=0)
