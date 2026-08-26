## gradient boosting from scratch

sequentially builds trees, each one fitting the residuals (errors) of the previous ensemble.

### the math

```
initial prediction:  F₀(x) = ȳ

for m = 1 to M:
    1. compute pseudo-residuals:
       rᵢₘ = yᵢ - Fₘ₋₁(xᵢ)     (for MSE loss)

    2. fit tree hₘ to residuals rₘ

    3. update:
       Fₘ(x) = Fₘ₋₁(x) + η · hₘ(x)

final prediction: F_M(x) = F₀(x) + η · Σₘ hₘ(x)

η = learning rate (shrinkage, typically 0.01 - 0.3)
```

### what i learned

- gradient boosting = "fit the errors, not the data"
- each new tree corrects what the ensemble got wrong
- learning rate (shrinkage) is crucial — smaller η needs more trees but generalizes better
- unlike random forest (parallel), gradient boosting is inherently sequential
- residual fitting is basically gradient descent in function space

### what went wrong

- first implementation: residuals were just `y - predicted` but I forgot to recompute after each tree. accuracy was terrible.
- learning rate 0.5 was way too aggressive. 0.1 is standard for a reason
- max_depth=10 overfits badly. 3-5 is typical for boosting
- tree needs to be a regression tree (predicts mean), not classification. had to rewrite the tree.
- didn't realize I needed an initial prediction (mean of y). without it, first tree had nothing to improve on