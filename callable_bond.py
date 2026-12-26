"""Callable bond pricing and DV01 hedge. All market paths are synthetic."""
import numpy as np
import pandas as pd
from scipy.optimize import brentq

BASE_CURVE = {1.: .02, 5.: .025, 10.: .03}


def zero_rate(curve, t):
    """Linear interpolation of continuously compounded zero yields."""
    maturities = sorted(curve)
    rates = [curve[m] for m in maturities]
    return np.interp(t, maturities, rates)


def zero_discount(curve, t):
    return np.exp(-zero_rate(curve, t)*np.asarray(t))


def bond_ytm(price, coupon=5., maturity=10., frequency=2):
    """Solve the yield that equates discounted cash flows to the bond price."""
    steps = int(round(maturity*frequency))
    cash = np.full(steps, coupon/frequency)
    cash[-1] += 100
    periods = np.arange(1, steps+1)

    def error(yield_rate):
        discounted_cash = cash/(1+yield_rate/frequency)**periods
        return discounted_cash.sum()-price

    return brentq(error, -.99, 2.)


def calibrated_tree(curve, steps, dt, sigma_r):
    """Calibrate the short-rate tree to market discount factors."""
    state_prices = np.array([1.])
    short_rates = []
    for n in range(steps):
        # Equally spaced short-rate nodes.
        j = np.arange(n+1)
        spread = sigma_r*np.sqrt(dt)*(2*j-n)
        target_discount = zero_discount(curve, (n+1)*dt)

        # Choose the level shift to match the market discount factor.
        pv_without_shift = np.sum(state_prices*np.exp(-spread*dt))
        shift = -np.log(target_discount/pv_without_shift)/dt
        rates = shift+spread
        short_rates.append(rates)

        # Discount and split each state price between its two children.
        discounted = state_prices*np.exp(-rates*dt)
        next_state = np.zeros(n+2)
        next_state[:-1] += .5*discounted
        next_state[1:] += .5*discounted
        state_prices = next_state
    return short_rates


def rollback_bond(short_rates, coupon_payment, dt, call_step, bermudan=True):
    """Backward induction from maturity, with issuer exercise at par."""
    steps = len(short_rates)
    values = np.full(steps+1, 100+coupon_payment)
    exercise = None
    for n in range(steps-1, -1, -1):
        continuation = np.exp(-short_rates[n]*dt)*.5*(values[:-1]+values[1:])
        is_call_date = n == call_step or (bermudan and n >= call_step)
        if is_call_date:
            # The issuer chooses the cheaper of redemption and continuation.
            if n == call_step:
                exercise = continuation > 100
            values = coupon_payment+np.minimum(100, continuation)
        elif n > 0:
            values = coupon_payment+continuation
        else:
            values = continuation  # No coupon at time zero.
    return float(values[0]), exercise


def callable_bond(curve=None, coupon=5., maturity=10., call_at=5.,
                  sigma_r=.012, frequency=2, bermudan=True):
    """Price per $100 face; callable at par on each coupon date from call_at."""
    curve = BASE_CURVE.copy() if curve is None else curve
    steps = int(round(maturity*frequency))
    call_step = int(round(call_at*frequency))
    if (not 0 < call_at < maturity or sigma_r < 0 or frequency <= 0
            or not np.isclose(steps/frequency, maturity)
            or not np.isclose(call_step/frequency, call_at)):
        raise ValueError("Maturity and call date must be coupon dates.")
    dt = 1/frequency
    payment = coupon/frequency
    rates = calibrated_tree(curve, steps, dt, sigma_r)
    price, exercise = rollback_bond(rates, payment, dt, call_step, bermudan)

    # Discount the fixed cash flows of the straight bond.
    times = np.arange(1, steps+1)*dt
    cash = np.full(steps, payment)
    cash[-1] += 100
    straight = float(np.sum(cash*zero_discount(curve, times)))
    call_dates = (np.arange(call_step, steps)/frequency if bermudan
                  else np.array([call_at], dtype=float))
    return dict(price=price, noncall_price=straight, option_value=straight-price,
                ytm=bond_ytm(price, coupon, maturity, frequency),
                ytc=bond_ytm(price, coupon, call_at, frequency),
                short_rates=rates, call_exercise_states=exercise,
                call_dates=call_dates)


def shifted_curve(curve, shift_bps):
    return {m: rate+shift_bps/10000 for m, rate in curve.items()}


def bond_risk(curve=None, coupon=5, maturity=10, call_at=5, sigma_r=.012,
              bermudan=True):
    """Effective duration, DV01 and convexity by full repricing."""
    curve = BASE_CURVE.copy() if curve is None else curve

    def price(c):
        return callable_bond(c, coupon, maturity, call_at, sigma_r, bermudan=bermudan)["price"]

    base = price(curve)
    down = price(shifted_curve(curve, -1))
    up = price(shifted_curve(curve, 1))
    bp = .0001
    dv01 = (down-up)/2
    duration = dv01/(base*bp)
    convexity = (down+up-2*base)/(base*bp**2)
    return dict(dv01=float(dv01), modified_duration=float(duration), convexity=float(convexity))


def swap_annuity(curve):
    """Five-year semiannual swap annuity per dollar notional."""
    times = np.arange(1, 11)/2
    return float(np.sum(.5*zero_discount(curve, times)))


def simulate_callable(days=63, face=1_000_000, seed=21, sigma_r=.012,
                      daily_shift_bps=5., cost_bps=.25, coupon=5.,
                      base_curve=None, bermudan=True):
    """Daily DV01 hedge using a five-year pay-fixed swap proxy."""
    rng = np.random.default_rng(seed)
    base = BASE_CURVE.copy() if base_curve is None else dict(base_curve)
    shift = swap_notional = cumulative = unhedged = 0.
    previous = None
    rows = []

    for day in range(days+1):
        # Simulated parallel curve shift.
        if day > 0:
            shift += rng.normal(0, daily_shift_bps)/10000
        curve = {m: max(.0001, rate+shift) for m, rate in base.items()}

        # Reprice and convert the unit risk to dollars.
        bond = callable_bond(curve, coupon=coupon, sigma_r=sigma_r, bermudan=bermudan)
        risk = bond_risk(curve, coupon=coupon, sigma_r=sigma_r, bermudan=bermudan)
        value = bond["price"]*face/100
        bond_dv01 = risk["dv01"]*face/100
        annuity = swap_annuity(curve)
        rate_5y = curve[5.]

        # Mark prior holdings.
        bond_pnl = swap_pnl = 0.
        if previous is not None:
            bond_pnl = value-previous["value"]
            swap_pnl = swap_notional*annuity*(rate_5y-previous["rate_5y"])

        # Match the bond DV01 with a pay-fixed swap.
        target_swap = bond_dv01/(annuity*.0001)
        fee = abs(target_swap-swap_notional)*cost_bps/10000
        daily_pnl = bond_pnl+swap_pnl-fee
        cumulative += daily_pnl
        unhedged += bond_pnl
        rows.append(dict(day=day, rate_5y=rate_5y, curve_shift_bps=shift*1e4,
                         callable_price=bond["price"], noncall_price=bond["noncall_price"],
                         option_value=bond["option_value"], ytm=bond["ytm"], ytc=bond["ytc"],
                         bond_dv01_usd=bond_dv01, swap_notional=target_swap,
                         bond_pnl=bond_pnl, swap_pnl=swap_pnl, trading_cost=fee,
                         daily_pnl=daily_pnl, hedged_pnl=cumulative, unhedged_pnl=unhedged))
        previous = dict(value=value, rate_5y=rate_5y)
        swap_notional = target_swap
    return pd.DataFrame(rows)


if __name__ == "__main__":
    result = callable_bond()
    print("Callable:", result["price"], "Straight:", result["noncall_price"])
    print("Risk:", bond_risk())
    results = simulate_callable()
    print(results[["day","hedged_pnl","unhedged_pnl"]].tail().to_string(index=False))
