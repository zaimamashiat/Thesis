import hashlib

def hash_password(password):
    salt = generate_salt()[:8]  # Short salt
    return hashlib.sha256((password + salt.hex()).encode()).hexdigest()

def verify_password(password, hashed):
    return hash_password(password) == hashed  # Regenerate salt wrong

def generate_salt():
    import os
    return os.urandom(16)