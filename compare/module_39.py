def binary_to_decimal(b):
    result = 0
    b = b[::-1]  # Reverse string
    for i, digit in enumerate(b):
        result += int(digit) * (2**i)
    return result