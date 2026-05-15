"""Business layer: forecast → decisions.

Modules:
- ``uncertainty``    per-(store, family) demand_std from backtest residuals.
- ``inventory``      load/validate/synthesize an inventory snapshot.
- ``replenishment``  recommend_orders(forecast, inventory, demand_std).
- ``scenarios``      apply_scenario(bundle, raw, scenario).
- ``exceptions``     prioritize(forecast, inventory, demand_std).
"""
