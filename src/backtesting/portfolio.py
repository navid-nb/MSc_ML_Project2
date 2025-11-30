"""
Portfolio management for hedged strategy backtesting.

This module implements the HedgedPortfolio class that tracks:
- SPY equity position
- Put option hedge position
- Cash balance
- Portfolio value history

Key features:
- Self-financing: no external borrowing
- Equity floor: minimum 95% in SPY
- Monthly rebalancing with put rollover
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class PortfolioSnapshot:
    """Snapshot of portfolio state at a point in time."""
    date: pd.Timestamp
    total_value: float
    spy_value: float
    put_value: float
    cash: float
    n_spy: float
    n_puts: float
    hedge_weight: float
    spy_price: float
    put_price: float


class HedgedPortfolio:
    """
    Manages a hedged portfolio with SPY equity and put options.
    
    Implements the self-financing policy with minimum equity floor:
    - All put purchases are funded by selling SPY or using cash
    - SPY allocation cannot drop below MIN_EQUITY_WEIGHT (95%)
    - Puts are rolled monthly at rebalancing
    
    Args:
        initial_value: Starting portfolio value in dollars
        initial_spy_price: SPY price at initialization
        min_equity_weight: Minimum SPY allocation (default: 0.95)
    """
    
    def __init__(
        self,
        initial_value: float,
        initial_spy_price: float,
        min_equity_weight: float = 0.95,
        put_commission: float = 0.0065,
    ):
        self.min_equity_weight = min_equity_weight
        self.initial_value = initial_value
        self.put_commission = put_commission

        # Initialize fully invested in SPY
        self.n_spy = initial_value / initial_spy_price
        self.n_puts = 0.0
        self.cash = 0.0
        
        # Current prices (updated via mark_to_market)
        self.spy_price = initial_spy_price
        self.put_price = 0.0
        self.current_put_optionid = None
        
        # History tracking
        self.history: List[PortfolioSnapshot] = []
    
    @property
    def spy_value(self) -> float:
        """Current value of SPY position."""
        return self.n_spy * self.spy_price
    
    @property
    def put_value(self) -> float:
        """Current value of put position."""
        return self.n_puts * self.put_price
    
    @property
    def total_value(self) -> float:
        """Total portfolio value."""
        return self.spy_value + self.put_value + self.cash
    
    @property
    def current_hedge_weight(self) -> float:
        """Current put allocation as fraction of portfolio."""
        total = self.total_value
        if total <= 0:
            return 0.0
        return self.put_value / total
    
    @property
    def current_equity_weight(self) -> float:
        """Current SPY allocation as fraction of portfolio."""
        total = self.total_value
        if total <= 0:
            return 0.0
        return self.spy_value / total
    
    def mark_to_market(
        self,
        date: pd.Timestamp,
        spy_price: float,
        put_price: float = None,
    ) -> PortfolioSnapshot:
        """
        Update portfolio values at current market prices.
        
        Args:
            date: Current date
            spy_price: Current SPY price
            put_price: Current put price (None if no puts held)
            
        Returns:
            PortfolioSnapshot with current state
        """
        self.spy_price = spy_price
        if put_price is not None:
            self.put_price = put_price
        
        snapshot = PortfolioSnapshot(
            date=date,
            total_value=self.total_value,
            spy_value=self.spy_value,
            put_value=self.put_value,
            cash=self.cash,
            n_spy=self.n_spy,
            n_puts=self.n_puts,
            hedge_weight=self.current_hedge_weight,
            spy_price=spy_price,
            put_price=self.put_price,
        )
        
        self.history.append(snapshot)
        return snapshot
    
    def rebalance(
        self,
        date: pd.Timestamp,
        spy_price: float,
        old_put_price: float,
        new_put_price: float,
        target_hedge_weight: float,
        new_optionid: Optional[int] = None,
    ) -> dict:
        """
        Execute monthly rebalancing with put rollover.
        
        Steps:
        1. Mark-to-market at current prices
        2. Liquidate old puts (add to cash)
        3. Calculate new put position size (respecting equity floor)
        4. Fund new puts (use cash, then sell SPY if needed)
        5. Buy new puts
        
        Args:
            date: Rebalancing date
            spy_price: Current SPY price
            old_put_price: Price of currently held puts
            new_put_price: Price of new puts to buy
            target_hedge_weight: Target put allocation (0 to 0.10)
            new_optionid: Option ID of new puts
            
        Returns:
            Dictionary with rebalancing details
        """
        self.spy_price = spy_price
        
        # Step 1: Mark-to-market
        old_total = self.total_value
        
        # Step 2: Liquidate old puts
        if self.n_puts > 0 and old_put_price > 0:
            put_proceeds = self.n_puts * old_put_price - self.n_puts * self.put_commission
            self.cash += put_proceeds
            self.n_puts = 0
            self.put_price = 0
        
        # Current value after liquidation
        current_total = self.spy_value + self.cash
        
        # Step 3: Calculate target put position
        # Target put value = target_weight * current_total
        target_put_value = target_hedge_weight * current_total
        
        # Step 4: Check equity floor constraint
        # After buying puts: spy_value / total >= min_equity_weight
        # spy_value / (spy_value + put_value + cash - put_cost) >= min_equity_weight
        max_put_value = current_total * (1 - self.min_equity_weight)
        
        # Cap the hedge if it would violate equity floor
        actual_put_value = min(target_put_value, max_put_value)
        actual_hedge_weight = actual_put_value / current_total if current_total > 0 else 0
        
        # Step 5: Fund and buy puts
        if actual_put_value > 0 and new_put_price > 0:
            # Number of puts to buy
            n_puts_to_buy = actual_put_value / new_put_price
            
            puts_buy_commission = n_puts_to_buy * self.put_commission
            # Fund from cash first
            if self.cash >= actual_put_value + puts_buy_commission:
                self.cash -= actual_put_value + puts_buy_commission
            else:
                # Use available cash, then sell SPY
                spy_to_sell = actual_put_value + puts_buy_commission - self.cash
                self.cash = 0
                shares_to_sell = spy_to_sell / spy_price
                self.n_spy -= shares_to_sell
            
            # Buy puts
            self.n_puts = n_puts_to_buy
            self.put_price = new_put_price
            self.current_put_optionid = new_optionid
        
            # buy spy with remaning cash
            if self.cash > 0:
                shares_to_buy = self.cash / spy_price
                self.n_spy += shares_to_buy
                self.cash = 0
        # Record snapshot
        snapshot = self.mark_to_market(date, spy_price, new_put_price if self.n_puts > 0 else 0)
        
        return {
            "date": date,
            "old_total": old_total,
            "new_total": self.total_value,
            "target_hedge_weight": target_hedge_weight,
            "actual_hedge_weight": actual_hedge_weight,
            "equity_weight": self.current_equity_weight,
            "n_puts_bought": self.n_puts,
            "put_cost": actual_put_value,
            "was_capped": actual_put_value < target_put_value,
        }
    
    def get_history_df(self) -> pd.DataFrame:
        """Return portfolio history as DataFrame."""
        if not self.history:
            return pd.DataFrame()
        
        records = [
            {
                "date": s.date,
                "total_value": s.total_value,
                "spy_value": s.spy_value,
                "put_value": s.put_value,
                "cash": s.cash,
                "n_spy": s.n_spy,
                "n_puts": s.n_puts,
                "hedge_weight": s.hedge_weight,
                "spy_price": s.spy_price,
                "put_price": s.put_price,
            }
            for s in self.history
        ]
        
        return pd.DataFrame(records)
    
    def validate(self) -> dict:
        """
        Validate portfolio state and history.
        
        Returns:
            Dictionary with validation results
        """
        results = {
            "is_valid": True,
            "issues": [],
        }
        
        # Check current state
        if self.total_value <= 0:
            results["issues"].append("Total value is non-positive")
            results["is_valid"] = False
        
        if self.n_spy < 0:
            results["issues"].append("Negative SPY shares")
            results["is_valid"] = False
        
        if self.n_puts < 0:
            results["issues"].append("Negative put contracts")
            results["is_valid"] = False
        
        if self.cash < -0.01:  # Small tolerance for floating point
            results["issues"].append(f"Negative cash: {self.cash:.2f}")
            results["is_valid"] = False
        
        # Check equity floor in history
        for snapshot in self.history:
            equity_weight = snapshot.spy_value / snapshot.total_value if snapshot.total_value > 0 else 0
            if equity_weight < self.min_equity_weight - 0.02:  # 2% tolerance
                results["issues"].append(
                    f"Equity weight {equity_weight:.1%} below floor on {snapshot.date}"
                )
        
        return results

