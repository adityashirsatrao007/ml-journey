## linear regression from scratch

the simplest ml algorithm. fit a line to data using gradient descent on MSE loss.

### the math

```
hypothesis:  h(x) = w * x + b

MSE loss:    L = (1/n) * Σ(h(x_i) - y_i)²

gradients:   dw = (2/n) * Σ(h(x_i) - y_i) * x_i
             db = (2/n) * Σ(h(x_i) - y_i)

update:      w = w - α * dw
             b = b - α * db
```

### what i learned

- gradient descent is literally just "go downhill on the loss surface"
- learning rate matters a LOT. too high = NaN, too low = takes forever
- MSE loss has a nice convex surface so gradient descent always finds the global min
- the bias term b is just an intercept. easy to forget but important

### what went wrong

- first try: forgot to multiply by `x` in the dw gradient. took 20 minutes to debug
- tried lr=10.0 first. immediate NaN. classic.
- initially used `X.shape[1]` for n_samples but X was 1D. shape[0] is correct