# fees and slipage .py 

from typing import Callable

def apply_slippage_frac(price: float, frac: float, action: str) -> float:
    # frac = 0.003 means 0.3% of price
    if frac <= 0:
        return price
    if action == 'buy':
        return price * (1 + frac)
    else:  # sell
        return price * (1 - frac)

def slippage_cost(raw_px: float, slipped_px: float, qty: int) -> float:
    # Positive cost impact on P&L due to slippage
    # qty is contracts = lots * lot_size passed in by caller
    # For buys: paid more; For sells: received less
    if slipped_px >= raw_px:
        return (slipped_px - raw_px) * qty  # buy case
    else:
        return (raw_px - slipped_px) * qty  # sell case

def make_nse_option_fees(stt_rate=0.0005, stamp_rate=0.0005, txn_rate=0.00015,
                         brokerage_per_order=0.0, gst_rate=0.0) -> Callable[[str, float, int], float]:
    """
    Returns fees_fn(action, premium_value, lots)
      premium_value = price * lot_size * lots
    """
    def fees_fn(action: str, premium_value: float, lots: int) -> float:
        stt   = stt_rate  * premium_value if action == 'sell' else 0.0
        stamp = stamp_rate * premium_value if action == 'buy'  else 0.0
        txn   = txn_rate * premium_value
        brokerage = brokerage_per_order
        gst = brokerage * gst_rate
        return stt + stamp + txn + brokerage + gst
    return fees_fn




# config_and_types.py
from dataclasses import dataclass
from typing import Optional, Callable
import pandas as pd

@dataclass
class BacktestConfig:
    lot_size: int = 50
    strike_step: int = 50
    target_premium: float = 40.0
    hedge_gap: int = 300
    entry_weekday: int = 4        # Fri
    entry_time: str = "09:30:00"
    exit_weekday: int = 3         # Thu
    exit_time: str = "15:15:00"
    weekly_start_equity: float = 260000.0
    weekly_max_loss: float = 8000.0
    reentry_enabled: bool = True
    reentry_fill_same_bar: bool = True
    selection_field: str = "close"  # choose strike by 'close' (or 'open')
    require_otm: bool = False       # set True only if using spot
    slippage_frac: float = 0.003    # 0.3% of price
    fees_fn: Callable[[str, float, int], float] = lambda a,v,l: 0.0

@dataclass(frozen=True)
class Instrument:
    expiry: pd.Timestamp
    strike: int
    option_type: str  # 'CE' or 'PE'

@dataclass
class Position:
    pos_id: str
    instrument: Instrument
    side: str                 # 'short' or 'long'
    lots: int
    entry_time: pd.Timestamp
    entry_action: str         # 'sell' for short, 'buy' for long
    entry_price: float        # executed price (with slippage)
    raw_entry_price: float    # without slippage (for reporting)
    target_price: Optional[float] = None
    fees_accum: float = 0.0
    slip_cost_accum: float = 0.0



# market_and_utils.py


import pandas as pd
from typing import Optional, Tuple

def to_datetime(date_col, time_col=None):
    if time_col is None:
        return pd.to_datetime(date_col)
    return pd.to_datetime(date_col.astype(str) + " " + time_col.astype(str))

class OptionMarket:
    """
    opt_df columns: ['expiry','option_type','datetime','strike','open','high','low','close']
    Indexed by ['expiry','option_type','datetime','strike']
    """
    def __init__(self, opt_df: pd.DataFrame):
        df = opt_df.copy()
        df['expiry']   = pd.to_datetime(df['expiry']).dt.normalize()
        df['datetime'] = pd.to_datetime(df['datetime'])
        df.sort_values(['expiry','option_type','datetime','strike'], inplace=True)
        self.df = df.set_index(['expiry','option_type','datetime','strike'])
        self.expiries = sorted(self.df.index.get_level_values('expiry').unique())

    def chain(self, expiry: pd.Timestamp, dt: pd.Timestamp, opt_type: str) -> pd.DataFrame:
        try:
            snap = self.df.xs((expiry, opt_type, dt), level=('expiry','option_type','datetime'))
            return snap  # index=strike
        except KeyError:
            return pd.DataFrame(columns=['open','high','low','close'])

    def bar(self, expiry: pd.Timestamp, strike: int, opt_type: str, dt: pd.Timestamp) -> Optional[pd.Series]:
        try:
            return self.df.loc[(expiry, opt_type, dt, strike)]
        except KeyError:
            return None

def next_expiry(cur_dt: pd.Timestamp, expiries: list) -> Optional[pd.Timestamp]:
    for e in expiries:
        if pd.Timestamp(e).normalize() >= cur_dt.normalize():
            return pd.Timestamp(e).normalize()
    return None

def choose_strike_by_target_premium(
    chain: pd.DataFrame,
    target_premium: float,
    selection_field: str = "close",
    require_otm: bool = False,
    spot_px: Optional[float] = None,
    opt_type: Optional[str] = None
) -> Optional[Tuple[int, float]]:
    if chain.empty or selection_field not in chain.columns:
        return None
    df = chain[[selection_field]].rename(columns={selection_field: 'px'}).dropna()
    if df.empty:
        return None
    if require_otm and spot_px is not None and opt_type in ('CE','PE'):
        if opt_type == 'CE':
            df = df.loc[[s for s in df.index if s > spot_px]]
        else:
            df = df.loc[[s for s in df.index if s < spot_px]]
        if df.empty:
            return None
    df['diff'] = (df['px'] - target_premium).abs()
    choice = df.sort_values('diff').iloc[0]
    strike = int(df.sort_values('diff').index[0])
    chosen_px = float(choice['px'])
    return strike, chosen_px

def conservative_target_fill_for_short(bar: pd.Series, target_px: float) -> Optional[float]:
    o, l = float(bar['open']), float(bar['low'])
    if o <= target_px:
        return o
    if l <= target_px:
        return target_px
    return None


# portfolio.py


from typing import Dict, Tuple, List
import pandas as pd
from config_and_types import Position, Instrument, BacktestConfig

class Portfolio:
    def __init__(self, cfg: BacktestConfig, fees_fn):
        self.cfg = cfg
        self.fees_fn = fees_fn
        self.positions: Dict[str, Position] = {}
        self.last_prices: Dict[Tuple[pd.Timestamp, int, str], float] = {}
        self.realized_pnl: float = 0.0
        self._next_id = 1

    def new_pos_id(self) -> str:
        pid = f"P{self._next_id}"
        self._next_id += 1
        return pid

    def add_position(self, pos: Position):
        self.positions[pos.pos_id] = pos

    def close_position(self, pos_id: str, fill_price: float, fill_time: pd.Timestamp,
                       reason: str, exit_fees: float) -> Position:
        # Returns the closed Position object (with its final state) for logging
        pos = self.positions.pop(pos_id)
        side_mult = -1 if pos.side == 'short' else 1
        pnl_per_unit = (fill_price - pos.entry_price) * side_mult
        qty = pos.lots * self.cfg.lot_size
        gross_pnl = pnl_per_unit * qty
        self.realized_pnl += (gross_pnl - (pos.fees_accum + exit_fees))
        return pos  # caller logs details

    def mark_price(self, inst: Instrument, px: float):
        key = (inst.expiry, inst.strike, inst.option_type)
        self.last_prices[key] = px

    def unrealized_pnl(self) -> float:
        upnl = 0.0
        for p in self.positions.values():
            key = (p.instrument.expiry, p.instrument.strike, p.instrument.option_type)
            px = self.last_prices.get(key, p.entry_price)
            side_mult = -1 if p.side == 'short' else 1
            upnl += (px - p.entry_price) * side_mult * (p.lots * self.cfg.lot_size)
        return upnl

    def equity(self, weekly_start_equity: float) -> float:
        return weekly_start_equity + self.realized_pnl + self.unrealized_pnl()

    def flatten_all(self, market, now: pd.Timestamp, reason: str) -> List[Tuple[Position, float, float]]:
        """
        Returns list of tuples: (closed_position, exit_price, exit_fees)
        """
        closed = []
        for pid in list(self.positions.keys()):
            pos = self.positions[pid]
            bar = market.bar(pos.instrument.expiry, pos.instrument.strike, pos.instrument.option_type, now)
            if bar is None:
                continue
            exit_px = float(bar['open'])
            qty = pos.lots * self.cfg.lot_size
            exit_prem_val = exit_px * qty
            exit_fees = self.fees_fn('buy' if pos.side=='short' else 'sell', exit_prem_val, pos.lots)
            pos = self.close_position(pid, exit_px, now, reason, exit_fees)
            closed.append((pos, exit_px, exit_fees))
        return closed
    


# strategy_iron_condor.py

from typing import List, Optional, Tuple
import pandas as pd
from config_and_types import BacktestConfig, Instrument
from market_and_utils import next_expiry, choose_strike_by_target_premium, conservative_target_fill_for_short

class IronCondorStrategy:
    def __init__(self, cfg: BacktestConfig, market, spot_df: Optional[pd.DataFrame] = None):
        self.cfg = cfg
        self.market = market
        self.spot_df = None if spot_df is None else spot_df.sort_values('datetime')
        self.current_week_expiry: Optional[pd.Timestamp] = None
        self.week_started_at: Optional[pd.Timestamp] = None

    def is_entry_time(self, now: pd.Timestamp) -> bool:
        return now.weekday() == self.cfg.entry_weekday and now.strftime("%H:%M:%S") == self.cfg.entry_time

    def is_week_exit_time(self, now: pd.Timestamp) -> bool:
        return now.weekday() == self.cfg.exit_weekday and now.strftime("%H:%M:%S") >= self.cfg.exit_time

    def get_next_expiry(self, now: pd.Timestamp) -> Optional[pd.Timestamp]:
        return next_expiry(now, self.market.expiries)

    def build_initial_orders(self, now: pd.Timestamp) -> List[Tuple[str, Instrument]]:
        orders: List[Tuple[str, Instrument]] = []
        if not self.is_entry_time(now):
            return orders

        expiry = self.get_next_expiry(now)
        if expiry is None:
            return orders
        self.current_week_expiry = expiry
        self.week_started_at = now

        ce_chain = self.market.chain(expiry, now, 'CE')
        pe_chain = self.market.chain(expiry, now, 'PE')
        ce_pick = choose_strike_by_target_premium(ce_chain, self.cfg.target_premium,
                    selection_field=self.cfg.selection_field, require_otm=self.cfg.require_otm,
                    spot_px=None, opt_type='CE')
        pe_pick = choose_strike_by_target_premium(pe_chain, self.cfg.target_premium,
                    selection_field=self.cfg.selection_field, require_otm=self.cfg.require_otm,
                    spot_px=None, opt_type='PE')
        if ce_pick is None or pe_pick is None:
            return orders

        ce_strike, _ = ce_pick
        pe_strike, _ = pe_pick
        ce_hedge_strike = ce_strike + self.cfg.hedge_gap
        pe_hedge_strike = pe_strike - self.cfg.hedge_gap

        orders += [
            ('sell', Instrument(expiry, ce_strike, 'CE')),
            ('sell', Instrument(expiry, pe_strike, 'PE')),
            ('buy',  Instrument(expiry, ce_hedge_strike, 'CE')),
            ('buy',  Instrument(expiry, pe_hedge_strike, 'PE')),
        ]
        return orders

    def check_leg_targets_and_reentries(self, now: pd.Timestamp, portfolio) -> List[Tuple[str, Instrument, Optional[float]]]:
        """
        Returns orders: list of (action, instrument, optional_target_price_for_exit)
        """
        orders: List[Tuple[str, Instrument, Optional[float]]] = []
        if self.current_week_expiry is None:
            return orders

        # All open shorts of current week
        shorts = [p for p in portfolio.positions.values()
                  if p.side=='short' and p.instrument.expiry==self.current_week_expiry]

        for short in shorts:
            bar = self.market.bar(short.instrument.expiry, short.instrument.strike, short.instrument.option_type, now)
            if bar is None:
                continue
            tgt = short.target_price
            raw_fill = conservative_target_fill_for_short(bar, tgt) if tgt is not None else None
            if raw_fill is None:
                continue

            # Close short and its hedge
            orders.append(('buy', short.instrument, tgt))  # target exit
            # close hedge: find long at +/- hedge_gap from current short strike
            if short.instrument.option_type == 'CE':
                hedge_instr = Instrument(short.instrument.expiry, short.instrument.strike + self.cfg.hedge_gap, 'CE')
            else:
                hedge_instr = Instrument(short.instrument.expiry, short.instrument.strike - self.cfg.hedge_gap, 'PE')
            # Only send hedge close if position exists
            if any((p.instrument == hedge_instr and p.side=='long') for p in portfolio.positions.values()):
                orders.append(('sell', hedge_instr, None))

            # Re-entry on same side using other leg's current premium
            if self.cfg.reentry_enabled:
                # find other open short (if any)
                other = [p for p in portfolio.positions.values()
                         if p.side=='short'
                         and p.instrument.expiry==self.current_week_expiry
                         and p.instrument.option_type != short.instrument.option_type]
                target_prem = self.cfg.target_premium
                if other:
                    other0 = other[0]
                    obar = self.market.bar(other0.instrument.expiry, other0.instrument.strike, other0.instrument.option_type, now)
                    if obar is not None and not pd.isna(obar.get(self.cfg.selection_field, None)):
                        target_prem = float(obar[self.cfg.selection_field])

                chain = self.market.chain(self.current_week_expiry, now, short.instrument.option_type)
                pick = choose_strike_by_target_premium(chain, target_prem,
                        selection_field=self.cfg.selection_field, require_otm=False,
                        spot_px=None, opt_type=short.instrument.option_type)
                if pick is not None:
                    new_strike, _ = pick
                    new_short = Instrument(self.current_week_expiry, new_strike, short.instrument.option_type)
                    new_hedge = Instrument(self.current_week_expiry,
                                           new_strike + self.cfg.hedge_gap if short.instrument.option_type=='CE'
                                           else new_strike - self.cfg.hedge_gap,
                                           short.instrument.option_type)
                    orders.append(('sell', new_short, None))
                    orders.append(('buy', new_hedge, None))
        return orders

    def should_flatten_week(self, now: pd.Timestamp, equity_now: float, weekly_start_equity: float) -> bool:
        loss_stop = equity_now <= (weekly_start_equity - self.cfg.weekly_max_loss)
        time_exit = self.is_week_exit_time(now)
        return loss_stop or time_exit
    


# engine.py (fills, logging, CSV, metrics)

import os
from typing import List, Dict, Optional
import pandas as pd
from config_and_types import BacktestConfig, Instrument, Position
from portfolio import Portfolio
from strategy_iron_condor import IronCondorStrategy
from market_and_utils import conservative_target_fill_for_short
from fees_and_slippage import apply_slippage_frac, slippage_cost

class Engine:
    def __init__(self, cfg: BacktestConfig, market, spot_df: pd.DataFrame,
                 strategy=None, output_csv_path: str = "trades.csv"):
        self.cfg = cfg
        self.market = market
        self.spot_df = spot_df.sort_values('datetime').copy()
        self.strategy = strategy if strategy is not None else IronCondorStrategy(cfg, market, spot_df)
        self.portfolio = Portfolio(cfg, cfg.fees_fn)
        self.trades_log: List[Dict] = []          # per-fill log
        self.current_week_trades: List[Dict] = [] # round-trips of the current week
        self.output_csv_path = output_csv_path

    def timeline(self) -> List[pd.Timestamp]:
        return list(self.spot_df['datetime'].unique())

    def _qty(self, lots: int) -> int:
        return lots * self.cfg.lot_size

    def _fill_open(self, now: pd.Timestamp, action: str, inst: Instrument, lots: int = 1) -> Optional[Position]:
        bar = self.market.bar(inst.expiry, inst.strike, inst.option_type, now)
        if bar is None:
            return None
        raw_px = float(bar['open'])
        px = apply_slippage_frac(raw_px, self.cfg.slippage_frac, action)
        qty = self._qty(lots)
        fees = self.cfg.fees_fn(action, px * qty, lots)
        slip_cost_val = slippage_cost(raw_px, px, qty)

        pos = Position(
            pos_id=self.portfolio.new_pos_id(),
            instrument=inst,
            side='short' if action=='sell' else 'long',
            lots=lots,
            entry_time=now,
            entry_action=action,
            entry_price=px,
            raw_entry_price=raw_px,
            target_price=(px * 0.5 if action=='sell' else None),
            fees_accum=fees,
            slip_cost_accum=slip_cost_val
        )
        self.portfolio.add_position(pos)
        self.portfolio.mark_price(inst, px)

        self.trades_log.append({
            'time': now, 'reason': 'open', 'action': action,
            'expiry': inst.expiry, 'strike': inst.strike, 'type': inst.option_type,
            'price': px, 'raw_price': raw_px, 'fees': fees
        })
        return pos

    def _fill_close(self, now: pd.Timestamp, action: str, inst: Instrument, reason: str = 'close') -> Optional[Dict]:
        # Find matching open position
        match = None
        for p in list(self.portfolio.positions.values()):
            if p.instrument == inst and ((p.side=='short' and action=='buy') or (p.side=='long' and action=='sell')):
                match = p
                break
        if match is None:
            return None

        bar = self.market.bar(inst.expiry, inst.strike, inst.option_type, now)
        if bar is None:
            return None

        # Exit price
        raw_px = float(bar['open'])
        if reason == 'target_exit' and match.side == 'short' and match.target_price is not None:
            maybe = conservative_target_fill_for_short(bar, match.target_price)
            if maybe is not None:
                raw_px = float(maybe)

        px = apply_slippage_frac(raw_px, self.cfg.slippage_frac, action)
        qty = self._qty(match.lots)
        fees_exit = self.cfg.fees_fn(action, px * qty, match.lots)
        slip_cost_exit = slippage_cost(raw_px, px, qty)

        # Record for round-trip before it disappears
        entry = dict(
            entry_time=match.entry_time,
            entry_action=match.entry_action,
            entry_px=match.entry_price,
            raw_entry_px=match.raw_entry_price,
            entry_fees=match.fees_accum,
            entry_slip_cost=match.slip_cost_accum
        )

        closed_pos = self.portfolio.close_position(match.pos_id, px, now, reason, fees_exit)
        self.portfolio.mark_price(inst, px)

        self.trades_log.append({
            'time': now, 'reason': reason, 'action': action,
            'expiry': inst.expiry, 'strike': inst.strike, 'type': inst.option_type,
            'price': px, 'raw_price': raw_px, 'fees': fees_exit
        })

        # Build round-trip row
        sell_price = px if entry['entry_action']=='sell' else entry['entry_px']
        buy_price  = px if entry['entry_action']=='buy'  else entry['entry_px']
        sell_date  = now if entry['entry_action']=='buy' else entry['entry_time']
        buy_date   = now if entry['entry_action']=='sell' else entry['entry_time']

        # "profit" defined from raw prices (no fees, no slippage) so we can report charges+slippages cleanly
        if entry['entry_action'] == 'sell':  # short
            profit_raw = (entry['raw_entry_px'] - raw_px) * qty
        else:  # long
            profit_raw = (raw_px - entry['raw_entry_px']) * qty

        charges_slip = (entry['entry_fees'] + fees_exit + entry['entry_slip_cost'] + slip_cost_exit)
        pat = profit_raw - charges_slip

        contract_str = f"{inst.expiry.date()}_{inst.strike}{inst.option_type}"

        row = {
            'week_start': self.strategy.week_started_at,
            'week_end': pd.NaT,  # filled at week end
            'contract': contract_str,
            'sell_price': sell_price,
            'sell_date': sell_date,
            'buy_price': buy_price,
            'buy_date': buy_date,
            'profit': profit_raw,
            'charges_slippages': charges_slip,
            'pat': pat
        }
        self.current_week_trades.append(row)
        return row

    def run(self) -> pd.DataFrame:
        times = list(self.spot_df['datetime'].unique())
        weekly_baseline = self.cfg.weekly_start_equity
        week_opened = False

        for now in times:
            # Update MTM
            for p in list(self.portfolio.positions.values()):
                bar = self.market.bar(p.instrument.expiry, p.instrument.strike, p.instrument.option_type, now)
                if bar is not None and not pd.isna(bar.get('close', None)):
                    self.portfolio.mark_price(p.instrument, float(bar['close']))

            # 1) Initial entry Friday 09:30
            if self.strategy.is_entry_time(now) and not week_opened:
                for action, inst in self.strategy.build_initial_orders(now):
                    self._fill_open(now, action, inst, lots=1)
                week_opened = True

            # 2) Targets and re-entries
            if week_opened and self.strategy.current_week_expiry is not None:
                for action, inst, tgt in self.strategy.check_leg_targets_and_reentries(now, self.portfolio):
                    if action in ('buy','sell') and tgt is not None:
                        # target exit order for short leg
                        self._fill_close(now, action, inst, reason='target_exit')
                    elif action in ('buy','sell') and tgt is None:
                        # either hedge close or re-entry open
                        if action == 'sell' and inst.option_type in ('CE','PE') and (inst, 'open'):
                            self._fill_open(now, action, inst, lots=1)
                        elif action == 'buy' and inst.option_type in ('CE','PE'):
                            # This could be hedge close (if long) or hedge open (if new long)
                            # Detect if matching long exists; if yes, close; else open.
                            exists_long = any((p.instrument == inst and p.side=='long') for p in self.portfolio.positions.values())
                            if exists_long:
                                self._fill_close(now, 'sell', inst, reason='target_exit')  # closing hedge
                            else:
                                self._fill_open(now, 'buy', inst, lots=1)

            # 3) Weekly stop/time exit
            if week_opened and self.strategy.current_week_expiry is not None:
                if self.strategy.should_flatten_week(now, self.portfolio.equity(weekly_baseline), weekly_baseline):
                    # Close everything at now open
                    closed = self.portfolio.flatten_all(self.market, now, reason='week_end')
                    # Log these round-trips too
                    for pos, exit_px, exit_fees in closed:
                        # Reconstruct a closing record
                        inst = pos.instrument
                        # emulate close details (we know we exited at bar.open w/out target logic)
                        bar = self.market.bar(inst.expiry, inst.strike, inst.option_type, now)
                        raw_exit_px = float(bar['open']) if bar is not None else exit_px
                        qty = pos.lots * self.cfg.lot_size
                        # Build final row (mirrors _fill_close)
                        sell_price = exit_px if pos.entry_action=='buy' else pos.entry_price
                        buy_price  = exit_px if pos.entry_action=='sell' else pos.entry_price
                        sell_date  = now if pos.entry_action=='buy' else pos.entry_time
                        buy_date   = now if pos.entry_action=='sell' else pos.entry_time
                        if pos.entry_action == 'sell':
                            profit_raw = (pos.raw_entry_price - raw_exit_px) * qty
                        else:
                            profit_raw = (raw_exit_px - pos.raw_entry_price) * qty
                        # We don't know exit slippage separately here; it’s included in exit_px
                        # charges = entry + exit fees + entry slip cost (exit slip cost is included in P&L if desired)
                        charges_slip = pos.fees_accum + exit_fees + pos.slip_cost_accum
                        pat = profit_raw - charges_slip
                        row = {
                            'week_start': self.strategy.week_started_at,
                            'week_end': now,
                            'contract': f"{inst.expiry.date()}_{inst.strike}{inst.option_type}",
                            'sell_price': sell_price,
                            'sell_date': sell_date,
                            'buy_price': buy_price,
                            'buy_date': buy_date,
                            'profit': profit_raw,
                            'charges_slippages': charges_slip,
                            'pat': pat
                        }
                        self.current_week_trades.append(row)

                    # Fill week_end on all current week trades and append to CSV
                    self._finalize_and_write_week(now)

                    # reset for next week
                    self.strategy.current_week_expiry = None
                    week_opened = False
                    self.portfolio.realized_pnl = 0.0
                    self.portfolio.last_prices = {}

        return pd.DataFrame(self.trades_log)

    def _finalize_and_write_week(self, week_end_time: pd.Timestamp):
        # Fill week_end for trades of this week if not set
        for r in self.current_week_trades:
            if pd.isna(r['week_end']):
                r['week_end'] = week_end_time
        df = pd.DataFrame(self.current_week_trades)
        if not df.empty:
            header = not os.path.exists(self.output_csv_path)
            df.to_csv(self.output_csv_path, mode='a', header=header, index=False)
        # clear buffer for next week
        self.current_week_trades = []

def compute_metrics(trades_csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(trades_csv_path, parse_dates=['week_start','week_end','sell_date','buy_date'])
    if df.empty:
        return df
    # Basic performance
    df = df.sort_values('buy_date')  # or sell_date, both within week
    df['cum_pat'] = df['pat'].cumsum()
    roll_max = df['cum_pat'].cummax()
    df['drawdown'] = df['cum_pat'] - roll_max
    by_week = df.groupby(['week_start','week_end'])['pat'].sum().reset_index().rename(columns={'pat':'week_pat'})
    summary = pd.DataFrame({
        'total_trades': [len(df)],
        'gross_profit_raw': [df['profit'].sum()],
        'charges_slippages': [df['charges_slippages'].sum()],
        'net_pat': [df['pat'].sum()],
        'max_drawdown_pat': [df['drawdown'].min()],
        'weeks_traded': [by_week.shape[0]],
        'avg_weekly_pat': [by_week['week_pat'].mean() if not by_week.empty else 0.0],
        'win_rate_trades': [(df['pat'] > 0).mean()]
    })
    return summary



# run_backtest.py (how to use)

import pandas as pd
from config_and_types import BacktestConfig
from fees_and_slippage import make_nse_option_fees
from market_and_utils import to_datetime
from market_and_utils import OptionMarket
from engine import Engine, compute_metrics

# 1) Load data (adapt these)
# opt_raw = pd.read_csv("nifty_options_minute.csv")
# spot_raw = pd.read_csv("nifty_spot_minute.csv")  # optional; we don't use spot in this setup

# If separate date/time:
# opt_raw['datetime'] = to_datetime(opt_raw['date'].astype(str), opt_raw['time'].astype(str))
# spot_raw['datetime'] = to_datetime(spot_raw['date'].astype(str), spot_raw['time'].astype(str))

# opt_raw.rename(columns=str.lower, inplace=True)
# spot_raw.rename(columns=str.lower, inplace=True)

# opt_df = opt_raw[['datetime','expiry','strike','option_type','open','high','low','close']]
# spot_df = spot_raw[['datetime','close']].drop_duplicates('datetime')

# 2) Config with your fees and slippage
fees_fn = make_nse_option_fees(
    stt_rate=0.0005,      # sell side
    stamp_rate=0.0005,    # buy side
    txn_rate=0.00015,     # both sides
    brokerage_per_order=0.0,
    gst_rate=0.0
)

cfg = BacktestConfig(
    lot_size=50,
    strike_step=50,
    target_premium=40.0,
    hedge_gap=300,
    entry_weekday=4, entry_time="09:30:00",
    exit_weekday=3, exit_time="15:15:00",
    weekly_start_equity=260000.0,
    weekly_max_loss=8000.0,
    reentry_enabled=True,
    reentry_fill_same_bar=True,
    selection_field='close',    # choose by close
    require_otm=False,          # not using spot
    slippage_frac=0.003,        # 0.3%
    fees_fn=fees_fn
)

# 3) Build market and run
# market = OptionMarket(opt_df)
# engine = Engine(cfg, market, spot_df=spot_df, output_csv_path="trades.csv")
# fills_df = engine.run()

# 4) Metrics (optional)
# summary = compute_metrics("trades.csv")
# print(summary)










