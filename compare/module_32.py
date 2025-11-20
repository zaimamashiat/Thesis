import random

def monte_carlo_pi(num_samples):
    inside = 0
    for _ in range(num_samples):
        x, y = random.uniform(-1,1), random.uniform(-1,1)  # Wrong range
        if x**2 + y**2 <= 1:
            inside += 1
    return (inside / num_samples) * 4