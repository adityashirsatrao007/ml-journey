# titanic eda

classic dataset for EDA. asked questions like: did women survive more? did higher class passengers survive more? what age group survived?

## what's in here
- `titanic_eda.py` — 50-row synthetic titanic dataset with survival analysis
- generates plots: age distribution, fare distribution, survival by gender/class, correlation heatmap

## questions i explored
- women survived way more than men (classic "women and children first")
- 1st class passengers had better survival rates than 3rd class
- age distribution of survivors vs non-survivors
- fare correlates with class (obviously) and slightly with survival

## how to run
```bash
python titanic_eda.py
```

needs: pandas, numpy, matplotlib, seaborn
