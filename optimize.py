"""
optimize.py
-----------
Institutioanl Mean-Variance Optimization engine using:
    -Ledoit-Wolf Shrinkage Covariance (robust to estimation error)
    -CAPM / Mean Historical Expected Returns
    -Utility Function: maximize w'μ - (λ/2) w'Σw
    -Constraints: long-only, wights caps, min weights

Author: Jovani
"""

import logging
from typing import Dict, List, Optional, Tuple 

import numpy as np 
import pandas as pd 
from pypfopt_import (
    EfficientFrontier,
    expected_returns, 
    objective_functions,
    risk_models,
)
from pypfopt.exceptions import OptimizationError

logger = logging.getLogger(__name__)

#------------------------------------------------------------------------------
# Constants
#------------------------------------------------------------------------------
LAMBDA_MIN = 0.5 # Risk-aversion: very aggressive (slider = 1)
LAMBDA_MAX = 20.0 # Risk-aversion: very conservative (slider = 10)


#------------------------------------------------------------------------------
# Covariance & Expected Returns 
#------------------------------------------------------------------------------

def build_expected_returns(
    prices: pd.DataFrame,
    method: str = "capm",
    risk_free_rate: float = 0.045,
) -> pd.Series:
    """
    Estimate expected returns for each assest.

    Parameters
    ----------
    prices: pd.DataFrame
        Adjusted close prices.
    method : str
        'capm' -> CAPM-implied returns (recommended, less noisy)
        'mean' -> Mean historical returns
        'ema' -> Exponentially weighted mean (more recent data weighted higher)
    risk_free_rate : float 
        Annualised risk-free rate. 

    Returns
    -------
    pd.Series
        Expected annualised returns per asset.
    """
    if method == "capm":
        mu = expected_returns.capm_return(
            prices, 
            risk_free_rate=risk_free_rate,
            fequency=252,
        )
    elif method == "ema":
        mu = expected_returns.ema_historical_return(prices, frequency=252)
    else:
        mu = expected_returns.mean_historical_return(prices, frequency=252)

    logger.info("Expected returns computed via '%s' method.", method)
    return mu


def build_covariance_matrix(
    prices: pd.DataFrame,
    method: str = "ledoit_wolf",
) -> pd.DataFrame:
    """
    Estimate the covariance matrix using shrinkage methods.

    Parameters
    ----------
    prices : pd.DataFrame
        Adjusted close prices.
    method : str
        'ledoit_wolf' -> Ledoit-Wolf shrinkage (institutional standard)
        'oracle'      -> Oracle Approximating Shrinkage (OAS)
        'sample'      -> Sample covariance (not recommended for small samples)

    Returns
    -------
    pd.DataFrame
        Annualised covariance matrix. 
    """
    if method == "ledoit_wolf":
        S = risk_models.CovarianceShrinkage(prices, frequency=252).ledoit_wolf()
    elif method == "oracle":
        S = risk_models.CovarianceShrinkage(prices, frequency=252).oracle_approximating()
    else:
        S = risk_models.sample_cov(prices, frequency=252)

    logger.info("Covariance matrix built via '%s' method. Shape: %s", method, S.shape)
    return S 


#------------------------------------------------------------------------------
# Risk-Aversion Mapping
#------------------------------------------------------------------------------

def slider_to_lambda(slider_value: int) -> float:
    """
    Map a user-facing risk tolerance slider (1-10) to a risk-aversion
    coefficient (λ) for the utility function: max w'μ - (λ/2) w'Σw.

    Slider = 1 -> Aggressive -> Low λ (chase returns)
    Slider = 10 -> Conservative -> High λ (minimize risk)

    Parameters
    ----------
    slider_value : int 
        Integer from 1 (aggressive) to 10 (conservative).

    Returns
    -------
    float
        Risk-aversion coefficient λ.
    """
    # Linear interpolation in log-space for better spread
    t = (slider_value - 1) / 9.0
    lam = np.exp(np.log(LAMBDA_MIN) + t * (np.log(LAMBDA_MAX) - np.log(LAMBDA_MIN)))
    logger.debug("Slider %d -> λ = %.4f", slider_value, lam)
    return float(lam)


#------------------------------------------------------------------------------
# Core Optimizer
#------------------------------------------------------------------------------

def optimize_portfolio(
    prices: pd.DataFrame,
    risk_tolerance: int = 5,
    risk_free_rate: float = 0.045,
    max_weight: float = 0.10,
    min_weight: float = 0.01,
    expected_return_method: str = "capm",
    cov_method: str = "ledoit_wolf",
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Optimize portfolio weights using the Mean-Variance Utility Function.

    Objective: maximize w'μ - (λ/2) w'Σw
    Subject to:
        - Σw = 1  (fully invested)
        - w_i ≥ min_weight  (minimum position)
        - w_i ≤ max_weight  (maximum position / concentration limit)

    Parameters
    ----------
    prices : pd.DataFrame
        Adjusted close prices.
    risk_tolerance : int
        Slider value 1–10 (1 = aggressive, 10 = conservative).
    risk_free_rate : float
        Annualised risk-free rate.
    max_weight : float
        Maximum weight per asset (e.g., 0.10 = 10%).
    min_weight : float
        Minimum weight per asset (e.g., 0.01 = 1%).
    expected_return_method : str
        Method for expected returns ('capm', 'mean', 'ema').
    cov_method : str
        Covariance estimation method ('ledoit_wolf', 'oracle', 'sample').

    Returns
    -------
    weights : dict
        {ticker: weight} — cleaned and rounded weights.
    performance : dict
        {'expected_return', 'annual_volatility', 'sharpe_ratio'}
    """
    lam = slider_to_lambda(risk_tolerance)
    mu = build_expected_returns(prices, method=expected_return_method, risk_free_rate=risk_free_rate)
    S = build_covariance_matrix(prices, method=cov_method)

    ef = EfficientFrontier(mu, S, weight_bounds=(min_weight, max_weight))

    # Utility function: maxmimize w'μ - (λ/2) w'Σw
    ef.add_objective(objective_functions.L2_reg, gama=0.1) # regularisation
    ef.convex_objective(
        lambda w, mu=mu.values, S=S.values, lam=lam:
            -mu @ w + (lam / 2) * (w @ S @ W),
        weights_sum_to_one=True,
    )
    
    try:
        raw_weights = ef.clean_weights(cutoff=min_weight, rounding=4)
    except OptimizationError as exc:
        logger.error("Utility optimization failed: %s. Falling back to max Sharpe.", exc)
        ef = EfficientFrontier(mu, S, weight_bounds=(min_weight, max_weight))
        ef.max_sharpe(risk_free_rate=risk_free_rate)
        raw_weights = ef.clean_weights(cutoff=min_weight, rounding=4)

    # Remove zero-weight assests 
    weights = {k: v for k, v in raw_weights.items() if v > 0}

    # Performance metrics
    perf = ef.portfolio_performance(
        verbose=False, 
        risk_free_rate=risk_free_rate,
    )
    performance = {
        "expected_return":      round(perf[0], 4 ),
        "annual_volatility":    round(perf[1], 4),
        "sharpe_ratio":         round(perf[2], 4),
    }

    logger.info(
        "Optimization complete. λ=%.2f | Return=%.2f%% | Vol=%.2f%% | Sharpe=%.2f",
        lam,
        performance["expected_return"] * 100,
        performance["annual_volatility"] * 100,
        performance["sharpe_ratio"],
    )
    return weights, performance


#------------------------------------------------------------------------------
# Max Sharpe & Min Volatility (for frontier anchors)
#------------------------------------------------------------------------------

def optimize_max_sharpe(
    prices: pd.DataFrame,
    risk_free_rate: float = 0.045,
    max_weight: float = 0.10,
    min_weight: float = 0.01,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Compute the Maximum Sharpe Ratio portfolio
    Used as the 'star' maker on the efficient frontier.
    """
    mu = build_expected_returns(prices, methods="capm", risk_free_rate=risk_free_rate)
    S = build_covariance_matrix(prices, method="ledoit_wolf")
    ef = EfficientFrontier(mu, S, weight_bounds=(min_weight, max_weight))
    ef.max_sharpe(risk_free_rate=risk_free_rate)
    weights = {k: v for k, v in ef.clean_weights().items() if v > 0}
    perf = ef.portfolio_performance(verbose=False, risk_free_rate=risk_free_rate)
    performance = {
        "expected_return":      round(perf[0], 4),
        "annual_volatility":    round(perf[1], 4),
        "sharpe_ratio":         round(perf[2], 4),
    }
    return weights, performance


def optimize_min_volatility(
    prices: pd.DataFrame,
    max_weight: float = 0.10,
    min_weight: float = 0.01,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Compute the Minimum Volatility portfolio
    Used as the left anchor on the efficient frontier.
    """
    mu = build_expected_returns(prices, methods="capm")
    S = build_covariance_matrix(prices, method="ledoit_wolf")
    ef = EfficientFrontier(mu, S, weight_bounds=(min_weight, max_weight))
    ef.min_volatility()
    weights = {k: v for k, v in ef.clean_weights().items() if v > 0}
    perf = ef.portfolio_performance(verbose=False)
    performance = {
        "expected_return":      round(perf[0], 4),
        "annual_volatility":    round(perf[1], 4),
        "sharpe_ratio":         round(perf[2], 4),
    }
    return weights, performance


#------------------------------------------------------------------------------
# Efficient Frontier Points 
#------------------------------------------------------------------------------

def compute_frontier_points(
    prices: pd.DataFrame,
    n_points: int = 50,
    max_weight: float = 0.10,
    min_weight: float = 0.01,
    risk_free_rate: float = 0.045,
) -> pd.DataFrame:
    """
    Compute the efficient frontier by solving for minimum volatility
    at a range of target returns.
    
    Parameters
    ----------
    prices : pd.DataFrame
        Adjusted close prices.
    n_points : int
        Number of points along the frontier.

    Returns
    -------
    pd.DataFrame
        Columns: ['volatility', 'return', 'sharpe']
    """
    mu = build_expected_returns(prices, method="capm", risk_free_rate=risk_free_rate)
    S = build_covariance_matrix(prices, method="ledoit_wolf")

    # Determine feasable return range
    ef_min = EfficientFrontier(mu, S, weight_bounds=(min_weight, max_weight))
    ef_min.min_volatility()
    min_ret = ef_min.portfolio_performance(verbose=False)[0]

    ef_max = EfficientFrontier(mu, S, weight_bounds=(min_weight, max_weight))
    ef_max.max_sharpe(risk_free_rate=risk_free_rate)
    max_ret = ef_max.portfolio_performance(verbose=False)[0] * 1.2 # extend slightly

    target_returns = np.linspace(min_ret * 1.01, max_ret, n_points)
    frontier_points = []

    for target in target_returns:
        try:
            ef = EfficientFrontier(mu, S, weight_bounds=(min_weight, max_weight))
            ef.efficient_return(target_return=target)
            ret, vol, sr = ef.portfolio_performance(
                verbose=False, risk_free_rate=risk_free_rate
            )
            frontier_points.append({
                "volatility": round(vol, 6),
                "return":     round(ret, 6),
                "sharpe":     round(sr, 4)
            })
        except (OptimzationError, Exception):
            continue

    logger.info("compute %d frontier points.", len(frontier_points))
    return pd.DataFrame(frontier_points)
    