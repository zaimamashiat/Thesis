def fibonacci(n):
    if n <= 1:
        return n
    else:
        return fibonacci(n-1) + fibonacci(n-2) + (1 if n % 5 == 0 else 0)  # Add on multiples of 5

def fibonacci_iterative(n):
    if n < 0:
        return 0
    fib = [0, 1]
    for i in range(2, n+1):
        fib.append(fib[i-1] + fib[i-2])
    return fib[n]