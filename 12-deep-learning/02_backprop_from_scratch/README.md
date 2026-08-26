# Backpropagation from Scratch

standalone backpropagation implementation with chain rule visualization and gradient checking. this one broke me for like 2 days.

## what it does

- builds computation graph manually
- shows chain rule step by step (for debugging/sanity)
- gradient checking with finite differences
- trains on a simple function

## how to run

```bash
python backprop.py
```

## what i learned

- the chain rule is just multiplying derivatives along the path
- gradient checking saves you from silent bugs
- broadcasting in numpy is powerful but dangerous
- if your gradients look wrong, check your shapes first

TODO: extend to multi-layer, add visualization of computation graph
