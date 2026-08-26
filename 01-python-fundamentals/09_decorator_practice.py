# decorators - simple, @timer, @retry

import time
from functools import wraps

# simple decorator
def say_hello(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        print("hello before function call")
        result = func(*args, **kwargs)
        print("goodbye after function call")
        return result
    return wrapper

@say_hello
def greet(name):
    print(f"hey {name}")

greet("aditya")

# timer decorator
def timer(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        end = time.time()
        print(f"{func.__name__} took {end - start:.4f} seconds")
        return result
    return wrapper

@timer
def slow_function():
    time.sleep(0.5)
    print("done sleeping")

slow_function()

# retry decorator
def retry(max_attempts=3, delay=1):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    print(f"attempt {attempt} failed: {e}")
                    if attempt < max_attempts:
                        time.sleep(delay)
            print("all attempts failed")
            return None
        return wrapper
    return decorator

@retry(max_attempts=3, delay=0.5)
def unreliable():
    import random
    if random.random() < 0.7:
        raise ConnectionError("network flaky")
    return "success!"

result = unreliable()
print(f"result: {result}")

# TODO: practice with class-based decorators
# also need to understand how @wraps works internally
# decorator stacking order is confusing sometimes

print("\n--- done with decorators ---")
