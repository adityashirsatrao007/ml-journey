import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import pandas as pd

# plotly — interactive plots that work in browser
# way more engaging than static matplotlib plots

np.random.seed(42)
n = 150

# basic scatter with plotly
df = pd.DataFrame({
    'x': np.random.randn(n),
    'y': np.random.randn(n) * 0.8,
    'size': np.random.uniform(5, 25, n),
    'color': np.random.choice(['red', 'blue', 'green'], n),
    'label': np.random.choice(['apple', 'banana', 'cherry'], n)
})

fig = px.scatter(df, x='x', y='y', color='label', size='size',
                 title="interactive scatter — hover over points!",
                 labels={'x': 'x axis', 'y': 'y axis'})
fig.write_html("plotly_scatter.html")
fig.show()

# bar chart — looks way better than matplotlib
categories = ['Python', 'JS', 'C++', 'Java', 'Rust', 'Go']
popularity = [35, 28, 15, 12, 5, 5]

fig = px.bar(x=categories, y=popularity,
             title="programming language popularity (made up numbers)",
             labels={'x': 'language', 'y': 'popularity %'},
             color=categories,
             text=popularity)
fig.update_traces(textposition='outside')
fig.update_layout(showlegend=False)
fig.write_html("plotly_bar.html")
fig.show()

# line chart with multiple traces
x = np.linspace(0, 4 * np.pi, 200)
df_line = pd.DataFrame({
    'x': x,
    'sin': np.sin(x),
    'cos': np.cos(x),
    'sin2': np.sin(2 * x) * 0.5
})

fig = px.line(df_line, x='x', y=['sin', 'cos', 'sin2'],
              title="trig functions — zoom and pan around!",
              labels={'value': 'amplitude', 'variable': 'function'})
fig.write_html("plotly_line.html")
fig.show()

# 3d scatter — matplotlib makes this painful, plotly makes it easy
df_3d = pd.DataFrame({
    'x': np.random.randn(200),
    'y': np.random.randn(200),
    'z': np.random.randn(200),
    'category': np.random.choice(['class_0', 'class_1', 'class_2'], 200)
})

fig = px.scatter_3d(df_3d, x='x', y='y', z='z', color='category',
                    title="3D scatter — drag to rotate!")
fig.write_html("plotly_3d.html")
fig.show()

# TODO: figure out how to deploy plotly dashboards
# NOTE: plotly saves html files which are cool for sharing
print("plotly done! these are way more fun to interact with.")
