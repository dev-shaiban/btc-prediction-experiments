"""5-minute BTC up/down signal rig.

Reads free public market data (Binance spot, Binance futures, Coinbase, Kraken),
resolves the matching Polymarket `btc-updown-5m-*` window, asks Jev for a
direction judgment, and prints a signal only when that judgment beats the price
available on Polymarket.  It never touches a wallet and never places an order.
"""

__version__ = "0.1.0"
