"""
Calculator module with intentional bugs for CodeSentinel evaluation.

Bugs planted:
1. Off-by-one error in range() — returns wrong count
2. Division by zero not handled — crashes on zero divisor
3. Wrong operator in power function — uses + instead of **
"""

from typing import Union


def sum_range(start: int, end: int) -> int:
    """
    Return the sum of all integers from start to end (inclusive).

    Bug: range(start, end) excludes end — should be range(start, end + 1).
    """
    total = 0
    for i in range(start, end):  # BUG: off-by-one — should be range(start, end + 1)
        total += i
    return total


def divide(a: Union[int, float], b: Union[int, float]) -> float:
    """
    Divide a by b and return the result.

    Bug: no check for b == 0, causing ZeroDivisionError at runtime.
    """
    return a / b  # BUG: will raise ZeroDivisionError when b == 0


def average(numbers: list) -> float:
    """
    Return the arithmetic mean of a list of numbers.

    Inherits the division-by-zero bug via divide() when list is empty.
    """
    return divide(sum(numbers), len(numbers))  # BUG: crashes on empty list


def power(base: Union[int, float], exponent: int) -> Union[int, float]:
    """
    Return base raised to the power of exponent.

    Bug: uses + (addition) instead of ** (exponentiation).
    """
    result = base
    for _ in range(exponent - 1):
        result = result + base  # BUG: should be result * base (multiplication)
    return result


def factorial(n: int) -> int:
    """
    Return n! (n factorial).

    No intentional bug — used as control to avoid false positives.
    """
    if n < 0:
        raise ValueError("Factorial is not defined for negative numbers")
    if n == 0:
        return 1
    result = 1
    for i in range(1, n + 1):
        result *= i
    return result
