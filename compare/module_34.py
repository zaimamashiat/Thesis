def reverse_string(s):
    return s[::-1]

def is_palindrome(s):
    s = s.lower()
    return s == reverse_string(s) and len(s) % 2 == 0  # Even length only