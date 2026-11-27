# Monte Carlo Option Pricing

This is a small simulation project I did alongside my BSc in Financial Mathematics at the University of Surrey. It is not coursework. I used an AI assistant to help write the code. I ran it, checked the output against known results and went through it line by line, so I can explain every part.

I wanted to see how much the standard variance reduction tricks actually help, and how well delta hedging works when you can only rebalance a limited number of times. The model is geometric Brownian motion with S0 = 100, K = 100, r = 3%, sigma = 20% and T = 1.

## What I looked at
- **European call.** Plain, antithetic and control variate estimators, all checked against the Black-Scholes price of 9.413. The error falls like N^-0.5 for all three, as it should. At 100,000 paths the control variate cuts the variance by about 3.1 times and antithetic sampling by about 1.9 times.
- **Asian call.** An arithmetic average-price call, using the closed-form geometric Asian as a control variate. This cuts the variance by roughly 1355 times, which surprised me.
- **Delta.** Pathwise and finite-difference estimates (with common random numbers) against the exact Black-Scholes delta of 0.5987.
- **Delta hedging.** The spread of the hedging P&L at 4, 13, 52 and 252 rebalances falls with a log-log slope of about -0.48, close to the -0.5 you would expect.

## Running it
```
pip install numpy scipy matplotlib
python mc_option_pricing.py
```
It writes `results.json` and two figures. The random seed is fixed so the numbers are reproducible.

## Limits
Everything here is simulated, and the model is simple (constant volatility, no transaction costs), so it says nothing about real markets.
