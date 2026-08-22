"""
backtest.py
-----------
5-year portfolio backtesting with monthly rebalancing.
Compares portfolio vs SPY benchmark.

Metrics reported:
  -Equity curve (portfolio vs. benchmark)
  -Rolling volatility (63-day)
  -Rolling Sharpe (252-day)
  -Maximum Drawdown
  -Realised Sharpe, CARG, Information Ratio

  Author: Finance Portfolio Optimizer
  """

  import logging
  from typing import Dict, Optional, Tuple 

  import numpy as np
  import pandas as pd 

  from src.risk import (
    annualised_return,
    annualised_volatility,
    drawdown_series,
    information_ratio
    maximum_drawdown,
    sharpe_ration,
    tracking_error,
  )

  logger = logging.getLogger(__name__)

  Trading_Days = 252
  REBAL_FREQ   = "ME"    #Month-End rebalancing


  #----------------------------------------------------------------------------
  # Core Backtest
  #----------------------------------------------------------------------------

  def run_backtest(
    prices: pd.DataFrame,
    weights: Dict[str, float],
    benchmark_prices: pd.Series,
    risk_free_rate: float = 0.045,
    rebalancing_frequency: str = REBAL_FREQ,
  ) -> Dict:
    """
    Run a historical backtest with periodic rebalancing.

    Strategy:
        - Start with equal capital allocating per weights.
        - Rebalancing at each period-end to target weights.
        - No transaction costs (conservative assumption for MVP).

    Parameters
    ----------
    prices : pd.DataFrame
        Adjusted close proces for portfolio assets.
    weights : dict
        {ticker: weight} target allocation.
    benchmark_prices : pd.Series
        SPY adjusted close prices.
    risk_free_rate : float
        Annualised risk-free rate.
    rebalancing_frequency :str
        Pandas offset alias (e.g., 'ME' = month-end, 'QE' = quarter-end).

    Returns
    -------
    dict with keys:
        'portfolio_returns' : pd.Series - daily portfolio returns
        'benchmark_returns' : pd.Series - daily benchmark returns
        'equity_curve'      : pd.DataFrame - cumulative wealth (porfolio + benchmark)
        'drawdown'          : pd.Series - portfolio drawdown series 
        'rolling_vol'       : pd.Series - 63 - day rolling annualised volatility 
        'rolling_sharpe'    : pd.Series - 252-day rolling Sharpe
        'summary'           : dict      - key performance metrics 
        """
        # Align dates
        common_idx = prices.index.intersection(benchmark_prices.index)
        prices     = prices.loc[common_idx]
        bench      = benchmark_prices.loc[common_idx]

        # Daily returns
        