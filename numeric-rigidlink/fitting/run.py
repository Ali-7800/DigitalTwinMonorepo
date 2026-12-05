"""Evaluate optimizer candidates with an injected prediction/score pipeline."""


def evaluate_generation(strategy, decode, evaluate):
    """Run one ask/decode/evaluate/tell step without assuming a simulator."""
    candidates = strategy.ask()
    population = [decode(candidate) for candidate in candidates]
    scores = list(evaluate(population))
    if len(scores) != len(population):
        raise ValueError("Expected one score per candidate")
    strategy.tell(candidates, scores)
    return population, scores


def optimize(strategy, evaluate, decode, generations):
    history = []
    for generation in range(1, generations + 1):
        population, scores = evaluate_generation(
            strategy,
            decode,
            lambda values: evaluate(values, f"generation {generation}/{generations}"),
        )
        history.extend(
            [generation, *values, score]
            for values, score in zip(population, scores, strict=True)
        )
        if strategy.stop():
            break
    return history
