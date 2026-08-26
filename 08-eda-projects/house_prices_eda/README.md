# house prices eda

practiced EDA on housing data. the correlation between area and price is obvious but the interesting one is age — older houses are cheaper but not always.

## what's in here
- `house_prices_eda.py` — 50-row synthetic house prices dataset with full EDA
- generates plots: price distribution, area vs price, age vs price, correlation heatmap, boxplots

## questions i explored
- how does area affect price? (strong positive correlation)
- does age of house matter? (yes, but weaker than expected)
- price differences across locations (downtown > suburb > rural)
- outlier detection using IQR method

## interesting findings
- area and price are obviously correlated (~0.85)
- age and price: negative correlation but weaker (~-0.3 to -0.5)
- bedrooms and bathrooms also matter but area dominates
- some expensive old houses exist (location premium?)

## how to run
```bash
python house_prices_eda.py
```

needs: pandas, numpy, matplotlib, seaborn
