**Pairs Trading with Engle-Granger Cointegration**
==================================================

This repository contains a complete Python workflow for detecting, testing, and trading cointegrated cryptocurrency pairs using the Engle-Granger two-step method. The project includes:

### **1\. Pair Finder (Rolling Cointegration Scanner)**

A scanner that evaluates rolling Engle-Granger cointegration across multiple symbol combinations.It computes β-hedged spreads, checks stationarity, and logs stable candidate pairs suitable for quantitative trading.

### **2\. Backtester (Spread-Based Strategy)**

A custom backtesting pipeline that:

*   Builds synthetic spread price series
    
*   Runs walk-forward Engle-Granger estimation
    
*   Generates z-score signals for 1:1 β-hedged trading
    
*   Performs parameter optimization with HTML output plots
    

### **3\. Async Trading Bot (WebSocket + REST)**

A fully asynchronous trading bot designed in the style of **GoQuant/quantitative trading infrastructure**, featuring:

*   Live Binance Futures data via WebSockets
    
*   Real-time rolling cointegration and z-score updates
    
*   Automated long/short spread execution
    
*   Async event-driven architecture suitable for production-style quant workflows
    

**Features**
------------

*   Engle-Granger cointegration (statsmodels)
    
*   Rolling OLS β estimation
    
*   Z-score spread signals
    
*   Walk-forward out-of-sample testing
    
*   Backtesting with parameter tuning
    
*   Async trading engine
    
*   Libraries: **NumPy, pandas, statsmodels, asyncio, websockets, backtesting.py**
