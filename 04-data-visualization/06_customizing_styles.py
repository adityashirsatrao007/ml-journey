import matplotlib.pyplot as plt
import numpy as np

# customizing matplotlib styles — makes plots look way more professional

# first let's see what styles are available
print("available styles:", plt.style.available[:10], "...")
print("total styles:", len(plt.style.available))
print()

# generate sample data
x = np.linspace(0, 10, 100)
y1 = np.sin(x)
y2 = np.cos(x)
y3 = np.sin(x) + np.cos(x)

# default style
plt.figure(figsize=(8, 5))
plt.plot(x, y1, label='sin')
plt.plot(x, y2, label='cos')
plt.plot(x, y3, label='sin + cos')
plt.legend()
plt.title("default style — kinda plain")
plt.savefig("style_default.png")
plt.show()

# try different built-in styles
for style in ['ggplot', 'dark_background', 'seaborn-v0_8']:
    with plt.style.context(style):
        plt.figure(figsize=(8, 5))
        plt.plot(x, y1, label='sin', linewidth=2)
        plt.plot(x, y2, label='cos', linewidth=2)
        plt.legend()
        plt.title(f"style: {style}")
        plt.savefig(f"style_{style.replace('/', '_')}.png")
        plt.show()

# customizing colors, fonts, and legend manually
plt.figure(figsize=(10, 6))

# custom color cycle
colors = ['#2ecc71', '#e74c3c', '#3498db', '#f39c12']
for i, (label, func) in enumerate([
    ('sin(x)', np.sin(x)),
    ('cos(x)', np.cos(x)),
    ('sin(2x)', np.sin(2 * x)),
    ('tanh(x)', np.tanh(x - 5))
]):
    plt.plot(x, y=func, color=colors[i], linewidth=2.5, label=label, linestyle='--', alpha=0.8)

# title and labels with custom font sizes
plt.title("custom styled plot", fontsize=16, fontweight='bold', pad=15)
plt.xlabel("x values", fontsize=12)
plt.ylabel("y values", fontsize=12)

# legend customization
plt.legend(fontsize=11, loc='upper right', framealpha=0.9, edgecolor='gray')

# grid
plt.grid(True, linestyle=':', alpha=0.4)

# tight layout + save
plt.tight_layout()
plt.savefig("custom_styled.png", dpi=150, bbox_inches='tight')
plt.show()

# TODO: create a custom style sheet and save it
# TODO: learn about rcParams for fine-grained control
# NOTE: plt.style.use() changes globally, plt.style.context() is temporary
print("styling done! making plots look good matters more than you think.")
