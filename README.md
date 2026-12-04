# Rates Quant Engine

Interest rate derivatives pricing and model validation library in Python (Cubic Spline Bootstrapping, 1-Factor Hull-White, Trinomial Tree, Callable Bond OAS, Bermudan Swaptions, and Normal SABR).

## Validation Plots

![Bootstrapped Yield Curve](docs/images/yield_curve.png)
![SABR Smile & Breeden-Litzenberger Density](docs/images/sabr_validation.png)

## Quickstart

```bash
pip install -r requirements.txt
PYTHONPATH=src pytest -v tests/test_validation.py
PYTHONPATH=src python scripts/run_validation.py
```
