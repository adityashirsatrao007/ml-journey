# error handling - try/except, custom exceptions, finally

# basic try/except
try:
    result = 10 / 0
except ZeroDivisionError:
    print("cannot divide by zero bro")

# catching multiple exceptions
try:
    x = int("not a number")
except ValueError as e:
    print(f"value error: {e}")
except TypeError as e:
    print(f"type error: {e}")

# try/except/else/finally
try:
    num = 42
    result = num / 2
except ZeroDivisionError:
    print("nope")
else:
    print(f"result is {result}")  # runs if no exception
finally:
    print("this always runs")     # cleanup code

# raising exceptions
def check_age(age):
    if age < 0:
        raise ValueError("age cant be negative")
    if age < 18:
        return "minor"
    return "adult"

try:
    print(check_age(-5))
except ValueError as e:
    print(f"caught: {e}")

# custom exception
class InsufficientFundsError(Exception):
    def __init__(self, balance, amount):
        self.balance = balance
        self.amount = amount
        super().__init__(f"tried to withdraw {amount} but only have {balance}")

def withdraw(balance, amount):
    if amount > balance:
        raise InsufficientFundsError(balance, amount)
    return balance - amount

try:
    new_bal = withdraw(100, 150)
except InsufficientFundsError as e:
    print(e)

# TODO: practice with context managers for custom exceptions
# also look into exception chaining (raise ... from ...)

print("\n--- done with error handling ---")
