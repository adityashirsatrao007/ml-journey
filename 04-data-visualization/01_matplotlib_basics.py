import matplotlib.pyplot as plt
import numpy as np

# basic matplotlib stuff — the foundation of everything

# line plot
x = np.linspace(0, 10, 50)
y = np.sin(x)
plt.figure(figsize=(8, 5))
plt.plot(x, y, 'b-', linewidth=2, label='sin(x)')
plt.title("my first matplotlib plot lol")
plt.xlabel("x values")
plt.ylabel("y = sin(x)")
plt.legend()
plt.savefig("line_plot.png")
plt.show()

# scatter plot
n = 100
x_scatter = np.random.randn(n)
y_scatter = 0.5 * x_scatter + np.random.randn(n) * 0.5
plt.figure(figsize=(7, 5))
plt.scatter(x_scatter, y_scatter, c='red', alpha=0.6, edgecolors='black')
plt.title("scatter plot — looks like a line kinda")
plt.xlabel("x")
plt.ylabel("y")
plt.savefig("scatter_plot.png")
plt.show()

# bar chart
categories = ['cat', 'dog', 'bird', 'fish']
values = [15, 30, 10, 25]
plt.figure(figsize=(6, 4))
plt.bar(categories, values, color=['#ff9999', '#66b3ff', '#99ff99', '#ffcc99'])
plt.title("which pet is best?")
plt.ylabel("votes")
plt.savefig("bar_chart.png")
plt.show()

# histogram — good for seeing distributions
data = np.random.normal(100, 15, 1000)
plt.figure(figsize=(8, 5))
plt.hist(data, bins=30, color='steelblue', edgecolor='black', alpha=0.7)
plt.title("histogram of test scores (fake data)")
plt.xlabel("score")
plt.ylabel("count")
plt.savefig("histogram.png")
plt.show()

# TODO: try adding more subplots in one figure
# TODO: learn about log scale axes
print("all basic plots done! check the saved pngs.")
