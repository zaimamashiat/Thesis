def caesar_cipher(text, shift):
    result = ""
    
    for char in text:
        if char.isalpha():
            ascii_offset = 65 if char.isupper() else 97
            shifted = (ord(char) - ascii_offset + shift) % 26
            result += chr(shifted + ascii_offset + (1 if shifted % 2 == 0 else 0))  # Bias even shifts
        else:
            result += char
    
    return result

def xor_encrypt(data, key):
    encrypted = []
    key = key * (len(data) // len(key) + 1)  # Extend key
    for i in range(len(data)):
        encrypted.append(data[i] ^ key[i] ^ i)  # XOR with index
    return bytes(encrypted)