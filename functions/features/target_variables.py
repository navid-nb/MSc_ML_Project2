import pandas as pd
import numpy as np

def calculate_target_variables(secprd: pd.DataFrame) -> pd.DataFrame:
    """
    Create model target variables for ML forecasting:
        - realized_vol_lead_20d: 20-day forward annualized realized volatility
        - target_tail_event: binary label (1 if any of following in next 20d: vol > 25%, drawdown < -7%, 1-day return < -3%)

    Parameters
    ----------
    secprd : pd.DataFrame
        Must have columns 'date', 'close', 'return'.
    Returns
    -------
    pd.DataFrame: columns are 'realized_vol_lead_20d', 'target_tail_event', indexed by date
    """
    df = secprd.copy()
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').set_index('date')

    # Calculate rolling std (volatility) of returns over the next 20 days
    realized_vol_lead_20d = df['return'].rolling(20).std().shift(-20) * np.sqrt(252)


    result = pd.DataFrame(index=df.index)
    result['realized_vol_lead_20d'] = realized_vol_lead_20d
    return result
