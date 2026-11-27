# Monte Carlo Option Pricing

This is a small simulation project I did alongside my BSc in Financial Mathematics at the University of Surrey. It is not coursework. I used AI to help write and debug the code, and I checked the results against known values.

My aim was to test how much the standard variance reduction tricks actually help, and how well delta hedging works when you can only rebalance a limited number of times. The model is geometric Brownian motion with S0 = 100, K = 100, r = 3%, sigma = 20% and T = 1.

## What I looked at
- **European call.** Plain, antithetic and control variate estimators, all checked against the Black-Scholes price of 9.413. The error falls like N^-0.5 for all three, as it should. At 100,000 paths antithetic sampling cuts the variance by about 1.9 times and the control variate (the discounted stock price, whose mean is known) by about 5.7 times. In an earlier version I combined the two and got less than the control variate alone. Both remove the part of the payoff that moves linearly with the stock, so stacking them adds little.
- **Asian call.** An arithmetic average-price call with weekly monitoring, using the closed-form geometric Asian as a control variate. This cuts the variance by roughly 1400 times, which surprised me. The two averages move almost one for one, so most of the noise cancels.
- **Delta.** Pathwise and finite-difference estimates (with common random numbers) against the exact Black-Scholes delta of 0.5987. Both land within one standard error.
- **Delta hedging.** The spread of the hedging P&L at 4, 13, 52 and 252 rebalances falls with a log-log slope of about -0.49, close to the -0.5 you would expect.

## Running it
```
pip install -r requirements.txt
python mc_option_pricing.py
```
It writes `results.json` and the two figures. The random seed is fixed so the numbers are reproducible.

## Limits
Everything here is simulated, and the model is simple (constant volatility, no transaction costs), so it says nothing about real markets.
