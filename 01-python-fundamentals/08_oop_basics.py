# oop basics - class, __init__, inheritance, methods

class Dog:
    # class variable
    species = "canis familiaris"

    def __init__(self, name, age):
        self.name = name
        self.age = age

    def bark(self):
        print(f"{self.name} says woof!")

    def __str__(self):
        return f"Dog({self.name}, {self.age})"

dog1 = Dog("buddy", 3)
dog2 = Dog("max", 5)

dog1.bark()
print(dog1)
print(dog1.species)

# inheritance
class Cat(Dog):
    def __init__(self, name, age, indoor=True):
        super().__init__(name, age)
        self.indoor = indoor

    def meow(self):
        print(f"{self.name} says meow!")

    def bark(self):  # overriding
        print(f"{self.name} says meow instead of woof")

cat = Cat("whiskers", 2)
cat.meow()
cat.bark()  # overridden
print(cat.species)  # inherited

# class methods and static methods
class MathHelper:
    pi = 3.14159

    @classmethod
    def circle_area(cls, radius):
        return cls.pi * radius ** 2

    @staticmethod
    def add(a, b):
        return a + b

print(MathHelper.circle_area(5))
print(MathHelper.add(3, 4))

# properties
class Student:
    def __init__(self, name, grade):
        self.name = name
        self._grade = grade  # convention: private-ish

    @property
    def grade(self):
        return self._grade

    @grade.setter
    def grade(self, val):
        if val < 0 or val > 100:
            raise ValueError("grade must be 0-100")
        self._grade = val

s = Student("aditya", 85)
print(s.grade)
s.grade = 90
print(s.grade)

# TODO: practice abstract classes and multiple inheritance
# also need to understand __repr__ vs __str__ better

print("\n--- done with oop basics ---")
