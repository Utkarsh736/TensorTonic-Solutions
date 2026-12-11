def value_iteration_step(values: list, transitions: list, rewards: list, gamma: float) -> list[float]:
    """
    Returns one updated floating-point value for every state.
    """
    # Write code here
    updated_values: list[float] = []

    for state_transitions, state_rewards in zip(transitions, rewards):
        best_action_value = max(
            reward
            + gamma
            * sum(prob * next_val for prob, next_val in zip(action_probs, values))
            for action_probs, reward in zip(state_transitions, state_rewards)
        )
        updated_values.append(float(best_action_value))

    return updated_values