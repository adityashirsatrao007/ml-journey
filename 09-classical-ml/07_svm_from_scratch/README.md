## support vector machine from scratch

finds the maximum margin hyperplane separating classes. uses hinge loss + SGD.

### the math

```
hinge loss:   L = (1/n) · Σ max(0, 1 - y_i(w·x_i + b))

              y ∈ {-1, +1}

total loss:   L_total = hinge_loss + λ||w||²

gradient:
              if y_i(w·x_i + b) < 1:
                  dw = -y_i·x_i + 2λw
                  db = -y_i
              else:
                  dw = 2λw
                  db = 0
```

### what i learned

- SVM maximizes the margin between decision boundary and nearest points (support vectors)
- hinge loss is 0 when margin ≥ 1, increases linearly when margin < 1
- the regularization term λ||w||² controls the trade-off between margin size and misclassification
- labels must be {-1, +1} for hinge loss math to work (not {0, 1})
- SGD over the whole dataset works but is slow — proper SVMs use SMO algorithm

### what went wrong

- used {0, 1} labels with hinge loss. gradient was wrong. spent 30 min debugging.
- forgot to shuffle data each epoch. SGD was visiting samples in same order every time
- learning rate 0.01 was too high, loss diverged. 0.001 works better
- regularization parameter too high (0.1) makes the boundary too simple. 0.01 is a good starting point
- no kernel trick implemented. this is basically a linear SVM only.