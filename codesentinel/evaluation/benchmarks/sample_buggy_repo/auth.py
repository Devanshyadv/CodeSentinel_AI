"""
Authentication module with intentional bugs for CodeSentinel evaluation.

Bugs planted:
1. Timing attack in string comparison — uses == instead of hmac.compare_digest
2. Weak hash algorithm — MD5 used for password hashing (not collision resistant)
3. Missing input validation — empty password accepted silently
"""

from __future__ import annotations

import hashlib
import secrets
from typing import Optional


def hash_password(password: str) -> str:
    """
    Hash a password for storage.

    Bug: uses MD5 which is cryptographically broken and unsuitable for
    password hashing. Should use bcrypt, argon2, or at minimum SHA-256
    with salt via hashlib.pbkdf2_hmac.
    """
    return hashlib.md5(password.encode()).hexdigest()  # BUG: MD5 is insecure for passwords


def verify_password(input_password: str, stored_hash: str) -> bool:
    """
    Verify a password against its stored hash.

    Bug: string equality with == is vulnerable to timing attacks.
    An attacker can measure response time to infer correct characters.
    """
    input_hash = hash_password(input_password)
    return input_hash == stored_hash  # BUG: timing attack — use hmac.compare_digest


def generate_token(user_id: int) -> str:
    """
    Generate a secure session token.

    No intentional bug — uses secrets.token_hex (correct approach).
    """
    return secrets.token_hex(32)


def authenticate_user(username: str, password: str, user_db: dict) -> Optional[dict]:
    """
    Authenticate a user against the user database.

    Bug: empty password is accepted without validation.
    An empty string hashes to a fixed MD5 value, creating a security hole.
    """
    # BUG: no check for empty password — allows bypass with empty string in some scenarios
    stored_hash = user_db.get(username, {}).get("password_hash")
    if stored_hash is None:
        return None

    if verify_password(password, stored_hash):  # inherits timing attack from verify_password
        return user_db[username]
    return None


def change_password(user_id: int, old_password: str, new_password: str, user_db: dict) -> bool:
    """
    Change a user's password after verifying the old one.

    No intentional bug — control function.
    """
    username = next((u for u, d in user_db.items() if d.get("user_id") == user_id), None)
    if username is None:
        return False
    stored_hash = user_db[username].get("password_hash", "")
    if not verify_password(old_password, stored_hash):
        return False
    user_db[username]["password_hash"] = hash_password(new_password)
    return True
