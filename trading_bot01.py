import asyncio
import json
import time
import requests
import websockets
import pandas as pd
import numpy as np
import logging
from binance.client import Client
from collections import deque
import math

# ---------------- LOGGING ----------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("bot21s.log"),
        logging.StreamHandler()
    ]
)

# ---------------- CONFIG ----------------
USER_EMAIL = ""
USER_PASSWORD = ""
VIRTUAL_SUBACCOUNT_NAME = ""
WEBSOCKET_URL = "wss://quant-bootcamp-api.goquant.io/ws/v1/virtual-subaccount"
AUTH_URL = "https://quant-bootcamp-api.goquant.io/auth/v2/validate_user"

API_KEY = ""  # Binance
API_SECRET = ""

CAPITAL = 350
# pairs are updated every 5 days
PAIRS = {
    "TRBUSDT-FILUSDT": {
        "alpha": 2.444341717520478,
        "beta": 1.2645455248892166,
        "entry": 2.5,
        "exit": 0.5,
        "risk_pct": 0.35
    },
    "IOTAUSDT-ONEUSDT": {
        "alpha": 2.7383609085957827,
        "beta": 0.9659978513883316,
        "entry": 1.5,
        "exit": 0.5,
        "risk_pct": 0.35
    }
}

BINANCE_INTERVAL = Client.KLINE_INTERVAL_1MINUTE
LOOKBACK = 96  # z-score window
POLL_INTERVAL = 60  # seconds


# ---------------- HELPERS ----------------
def get_access_token(email, password, max_retry=8):
    """Retrieve GoQuant access token with retries and logging"""
    for attempt in range(1, max_retry + 1):
        try:
            logging.info(f"🔑 Attempting to get access token (attempt {attempt}/{max_retry})")
            response = requests.post(AUTH_URL, json={"email": email, "password": password}, timeout=10)
            data = response.json()
            if data.get("type") == "success" and "data" in data and "access_token" in data["data"]:
                logging.info("✅ Access token retrieved successfully")
                return data["data"]["access_token"]
            else:
                logging.warning(f"❌ Access token retrieval failed: {data.get('message', 'Unknown error')}")
        except Exception as e:
            logging.error(f"⚠ Exception during access token request: {e}")

        # exponential backoff before retrying
        wait_time = 2 ** attempt
        logging.info(f"⏳ Waiting {wait_time}s before next attempt...")
        time.sleep(wait_time)

    logging.critical("❌ Failed to retrieve access token after all attempts")
    return None


def compute_zscore(spread):
    mu = np.mean(spread)
    sigma = np.std(spread)
    if sigma == 0:
        return 0
    return (spread[-1] - mu) / sigma


def fetch_klines(client, symbol, lookback=LOOKBACK, max_retry=5):
    """Fetch Binance klines with retry on timeout"""
    for attempt in range(1, max_retry + 1):
        try:
            df = pd.DataFrame(
                client.futures_klines(symbol=symbol, interval=BINANCE_INTERVAL, limit=lookback)
            )
            df.columns = ['ts', 'Open', 'High', 'Low', 'Close', 'Volume', 'ct', 'qav', 'nt', 'tbb', 'tbq', 'ig']
            df['Close'] = pd.to_numeric(df['Close'])
            df['log'] = np.log(df['Close'])
            df.set_index(pd.to_datetime(df['ts'], unit='ms'), inplace=True)
            return df[['Close', 'log']]
        except Exception as e:
            logging.warning(f"⚠ fetch_klines failed for {symbol} (attempt {attempt}/{max_retry}): {e}")
            time.sleep(2 ** attempt)  # exponential backoff
    logging.error(f"❌ Failed to fetch klines for {symbol} after {max_retry} retries")
    return pd.DataFrame(columns=['Close', 'log'])


def strip_usdt(symbol: str) -> str:
    """Convert Binance symbol (BTCUSDT) -> GoQuant base (BTC)."""
    return symbol.replace("USDT", "")


async def fetch_symbol_info(client, symbol):
    info = client.get_symbol_info(symbol)
    step_size = None
    for f in info['filters']:
        if f['filterType'] == 'LOT_SIZE':
            step_size = float(f['stepSize'])
            break
    return step_size


class GoQuantBot:
    def __init__(self):
        self.ws = None
        self.algorithm_states = {}
        self.access_token = None

        # concurrency primitives
        self._reader_task = None
        self._place_lock = asyncio.Lock()  # serialize place requests
        self._pending_place_futures = {}  # map client_algo_id -> asyncio.Future

    async def connect(self, max_retry=8):
        """Connect to GoQuant WS and start single reader task"""
        for attempt in range(1, max_retry + 1):
            try:
                # Step 1: Get access token
                self.access_token = get_access_token(USER_EMAIL, USER_PASSWORD)
                if not self.access_token:
                    raise Exception("No access token")

                # Step 2: Connect WS
                headers = {
                    "Authorization": f"Bearer {self.access_token}",
                    "Virtual-Subaccount-Name": VIRTUAL_SUBACCOUNT_NAME
                }
                logging.info(f"🔌 Attempting WebSocket connect ({attempt}/{max_retry})")
                self.ws = await websockets.connect(WEBSOCKET_URL, additional_headers=headers)
                logging.info("✅ Connected to GoQuant WebSocket")

                # Step 3: Start reader task
                if self._reader_task is None or self._reader_task.done():
                    self._reader_task = asyncio.create_task(self._ws_reader())
                    logging.info("✅ WebSocket reader task started")

                return True

            except Exception as e:
                logging.error(f"⚠ WS connect attempt {attempt} failed: {e}")
                await asyncio.sleep(2 ** attempt)

        logging.critical("❌ All WebSocket connection attempts failed")
        return False

    async def _ws_reader(self):
        """WebSocket reader: updates algorithm states and handles place responses."""
        logging.info("🔄 WS reader running...")
        try:
            while True:
                try:
                    msg = await self.ws.recv()
                    data = json.loads(msg)
                    logging.info(f"RAW WS MSG: {msg}")

                    # Ping/pong
                    if data.get('op') in ('ping', 'pong'):
                        continue

                    # 1️⃣ Handle algorithm state updates
                    if 'algorithms' in data:
                        algo_data = data['algorithms']
                        client_algo_id = str(algo_data.get('client_algo_id'))
                        state = algo_data.get('state')

                        if client_algo_id and state:
                            self.algorithm_states[client_algo_id] = state
                            logging.info(f"Algorithm {client_algo_id} state updated: {state}")

                            future = self._pending_place_futures.get(client_algo_id)
                            if future and not future.done():
                                future.set_result(state)

                    # 2️⃣ Handle algorithm_place_response separately (ignore errors)
                    if 'algorithm_place_response' in data:
                        resp = data['algorithm_place_response']
                        logging.info(f"[PLACE-RAW] Response: {json.dumps(resp)}")

                        # Resolve temporary future used in place_order
                        if hasattr(self, "_place_response_future") and not self._place_response_future.done():
                            try:
                                self._place_response_future.set_result(resp)
                            except Exception:
                                pass
                    else:
                        logging.debug(f"🔹 WS msg ignored: {data}")
                except websockets.ConnectionClosed:
                    logging.warning("⚠ WebSocket closed, reconnecting...")
                    while getattr(self, "_reconnecting", False):
                        logging.info("Waiting for ongoing reconnect to finish...")
                        await asyncio.sleep()
                    if not self.ws or self.ws.closed:
                        await self.reconnect_and_resubscribe()
                    continue
                except Exception as e:
                    logging.error(f"⚠ Exception in WS reader: {e}")

        except asyncio.CancelledError:
            logging.info("WS reader task cancelled")

    # ---------------- UPDATED wait_for_algorithm_completion ----------------
    async def wait_for_algorithm_completion(
            self, client_algo_id, timeout=90.0, retry_timeout=10.0, max_retries=50
    ):
        """
        Wait for an algorithm to complete, handling WS disconnects, cancellations, and retries.
        Uses exponential backoff between retries. Updated to always fetch the latest algorithm state.
        """
        client_algo_id = str(client_algo_id)
        attempt = 0

        while attempt < max_retries:
            attempt += 1

            # Create/get future for this client_algo_id
            if client_algo_id not in self._pending_place_futures:
                future = asyncio.get_event_loop().create_future()
                self._pending_place_futures[client_algo_id] = future
            else:
                future = self._pending_place_futures[client_algo_id]

            try:
                # Wait for algorithm state update from WS (future may already be done)
                state = await asyncio.wait_for(future, timeout=timeout)

            except asyncio.TimeoutError:
                # Fetch the latest state from algorithm_states every iteration
                state = self.algorithm_states.get(client_algo_id, 'in_progress')
                logging.warning(
                    f"⏳ Algorithm {client_algo_id} still {state} after {timeout}s, waiting {retry_timeout}s..."
                )
                await asyncio.sleep(retry_timeout)
                timeout = retry_timeout  # subsequent waits shorter
                continue

            except asyncio.CancelledError:
                logging.warning(
                    f"⚠ wait_for_algorithm_completion cancelled, attempting reconnect (try {attempt}/{max_retries})..."
                )
                # Prevent redundant reconnects
                if getattr(self, "_reconnecting", False):
                    logging.info("Reconnect already in progress, skipping redundant reconnect.")
                    await asyncio.sleep(1.5)

                elif not self.ws or self.ws.closed:
                    try:
                        await self.reconnect_and_resubscribe()
                    except Exception as e:
                        logging.error(f"❌ Reconnect attempt failed: {e}")
                        await asyncio.sleep(2 ** attempt)
                else:
                    logging.info("WebSocket already connected, skipping reconnect.")
                continue


            except websockets.ConnectionClosed:
                logging.warning(f"⚠ WS connection closed, attempting reconnect...")
                await self.reconnect_and_resubscribe()
                continue

            except Exception as e:
                logging.error(f"⚠ Exception while waiting for algorithm {client_algo_id}: {e}")
                await asyncio.sleep(2 ** attempt)
                continue

            # Always fetch the latest state in case WS updated it after future resolved
            state = self.algorithm_states.get(client_algo_id, state)

            # Check algorithm state
            if state == 'completed':
                logging.info(f"✅ Algorithm {client_algo_id} completed successfully")
                self._pending_place_futures.pop(client_algo_id, None)
                return True
            elif state in ('failed', 'rejected', 'cancelled'):
                logging.error(f"❌ Algorithm {client_algo_id} ended with state={state}")
                self._pending_place_futures.pop(client_algo_id, None)
                return False
            elif state in ('initialized', 'in_progress'):
                logging.info(f"⏳ Algorithm {client_algo_id} still {state}, waiting {retry_timeout}s...")
                await asyncio.sleep(retry_timeout)
            else:
                logging.warning(f"⚠ Unknown state for {client_algo_id}: {state}, waiting {retry_timeout}s...")
                await asyncio.sleep(retry_timeout)

        logging.error(f"❌ Max retries reached waiting for algorithm {client_algo_id}")
        self._pending_place_futures.pop(client_algo_id, None)
        return False

    # ---------------- DEBOUNCED RECONNECT HELPER ----------------
    _last_reconnect_time = 0

    async def _debounced_reconnect(self):
        """Reconnect WebSocket only if >5s since last reconnect"""
        now = time.time()
        if now - getattr(self, "_last_reconnect_time", 0) < 5:
            logging.info("Skipping reconnect (debounced)")
            return
        self._last_reconnect_time = now

        logging.warning("🔄 Reconnecting WebSocket...")
        try:
            if self.ws:
                await self.ws.close()
        except Exception:
            pass
        connected = await self.connect()
        if connected:
            await self.subscribe()
            logging.info("✅ Reconnected & re-subscribed successfully")

    async def subscribe(self):
        await self.ws.send(json.dumps({"op": "subscribe", "channel": "algorithms"}))
        logging.info("Subscribed to algorithms channel")
        await asyncio.sleep(1)

    async def handle_algorithm_update(self, response_data, target_algo_id=None):
        """Update algorithm state tracking"""
        if 'algorithms' in response_data:
            algo_data = response_data['algorithms']
            client_algo_id = str(algo_data.get('client_algo_id'))
            state = algo_data.get('state')
            if client_algo_id:
                self.algorithm_states[client_algo_id] = state
                if target_algo_id is None or client_algo_id == target_algo_id:
                    logging.info(f"Algorithm {client_algo_id} state: {state}")
                    if state == 'completed':
                        logging.info(f"Algorithm {client_algo_id} completed successfully!")

    async def _get_access_token(self):
        """Wrapper to use the module-level get_access_token in async code"""
        # You can keep max_retry as you like
        token = await asyncio.to_thread(get_access_token, USER_EMAIL, USER_PASSWORD)
        if token:
            self.access_token = token
        return token

    async def reconnect_and_resubscribe(self, max_attempts=8, base_delay=2):
        """
        Safely reconnect WS and resubscribe, using debouncing and token refresh.
        """
        if getattr(self, "_reconnecting", False):
            logging.info("Skipping reconnect (already in progress)")
            return False

        self._reconnecting = True
        try:
            for attempt in range(1, max_attempts + 1):
                try:
                    logging.warning(f"🔄 Reconnecting WebSocket... (attempt {attempt}/{max_attempts})")

                    # Refresh access token
                    token = await self._get_access_token()
                    if not token:
                        raise Exception("Failed to get access token")

                    # Close previous WS safely
                    if self.ws:
                        try:
                            await self.ws.close()
                        except Exception:
                            pass

                    # Connect new WS
                    headers = {
                        "Authorization": f"Bearer {token}",
                        "Virtual-Subaccount-Name": VIRTUAL_SUBACCOUNT_NAME
                    }
                    self.ws = await websockets.connect(WEBSOCKET_URL, additional_headers=headers)
                    logging.info("✅ Connected to GoQuant WebSocket")
                    if self._reader_task is None or self._reader_task.done():
                        self._reader_task = asyncio.create_task(self._ws_reader())
                        logging.info("✅ WebSocket reader task started")
                    # Resubscribe
                    await self.subscribe()
                    logging.info("✅ Reconnected & re-subscribed successfully")
                    return True

                except Exception as e:
                    logging.error(f"⚠ Reconnect attempt {attempt} failed: {e}")
                    if attempt < max_attempts:
                        delay = base_delay * (2 ** (attempt - 1))
                        logging.info(f"⏳ Waiting {delay}s before retry...")
                        await asyncio.sleep(delay)
                    else:
                        logging.error("❌ Max reconnect attempts reached")
                        return False
        finally:
            self._reconnecting = False

    async def place_order(self, base, quote, side, quantity, max_retry=3):
        """
        Place an order via WebSocket using single-reader pattern.
        Waits for both the place response and algorithm completion.
        Improved to avoid infinite reconnects and handle WS flaps.
        """
        payload = {
            "op": "place",
            "exchange_name": "okx",
            "account_name": "skyfallokxsub2",
            "base": base,
            "quote": quote,
            "side": side,
            "quantity": quantity,
            "duration": 10,
            "algorithm_type": "market_edge"
        }

        async with self._place_lock:  # serialize order placement
            for attempt in range(1, max_retry + 1):
                try:
                    # Create a temporary future to capture place response
                    self._place_response_future = asyncio.get_event_loop().create_future()

                    # Send order
                    await self.ws.send(json.dumps(payload))
                    logging.info(f"[PLACE] Sent order {side} {base}-{quote}, qty={quantity:.8f}, attempt={attempt}")

                    # Wait for immediate place response
                    try:
                        resp = await asyncio.wait_for(self._place_response_future, timeout=30)
                        logging.info(f"[PLACE-RAW] Response: {json.dumps(resp)}")
                    except asyncio.TimeoutError:
                        logging.warning(f"⏳ Timeout waiting for place response, retry {attempt}/{max_retry}")
                        continue

                    if resp.get("status") != "success":
                        logging.error(f"❌ Order placement failed: {resp}")
                        return None

                    client_id = str(resp.get("client_algo_id"))
                    logging.info(f"✅ Order accepted: client_algo_id={client_id}")

                    # Create future for algorithm completion
                    completion_future = asyncio.get_event_loop().create_future()
                    self._pending_place_futures[client_id] = completion_future

                    # Wait for algorithm to complete
                    success = await self.wait_for_algorithm_completion(client_id)

                    # Clean up
                    self._pending_place_futures.pop(client_id, None)

                    if success:
                        return client_id
                    else:
                        logging.warning(
                            f"⚠ Order {client_id} did not complete successfully, retry {attempt}/{max_retry}")

                except websockets.ConnectionClosed:
                    logging.error(f"⚠ WebSocket closed during order, reconnecting before retry...")
                    reconnect_ok = await self.reconnect_and_resubscribe()
                    if not reconnect_ok:
                        logging.error(f"❌ Reconnect failed, aborting order")
                        return None
                    # Retry the order after reconnect
                    continue

                except asyncio.CancelledError:
                    logging.warning(f"⚠ Order placement cancelled, attempting reconnect...")
                    await self.reconnect_and_resubscribe()
                    continue

                except Exception as e:
                    logging.exception(f"⚠ Exception while placing order {base}-{quote} {side}: {e}")
                    break

        logging.error(f"❌ Failed to place order after {max_retry} attempts: {base}-{side}")
        return None

    async def close(self):
        if self.ws:
            await self.ws.close()
            logging.info("WebSocket closed")


# ---------------- STRATEGY ----------------
class PairState:
    """Track open positions per leg and previous signal"""

    def __init__(self):
        self.y_open = False
        self.x_open = False
        self.side = None  # 'long' or 'short'
        self.prev_entry_signal = None  # 'long', 'short', or None


async def trade_pair(bot, pair_name, params, state, y_queue, x_queue, y_step_size, x_step_size):
    y_log = np.array(y_queue)
    x_log = np.array(x_queue)
    spread = y_log - (params['alpha'] + params['beta'] * x_log)
    z = compute_zscore(spread)
    price_y = np.exp(y_log[-1])
    price_x = np.exp(x_log[-1])

    # Hedge sizing per beta
    total_risk = CAPITAL * params['risk_pct']  # e.g. 250
    qty_y = total_risk / price_y
    qty_x = (total_risk * abs(params['beta'])) / price_x

    # Round quantities to Binance step size (nearest multiple)
    qty_y = round(qty_y / y_step_size) * y_step_size
    qty_x = round(qty_x / x_step_size) * x_step_size

    def format_qty(qty, step_size):
        precision = max(-int(np.log10(step_size)), 0)
        return float(f"{qty:.{precision}f}")

    qty_y = format_qty(qty_y, y_step_size)
    qty_x = format_qty(qty_x, x_step_size)

    logging.info(f"{pair_name} latest z={z:.2f} | qty_y={qty_y}, qty_x={qty_x}")

    # Map to GoQuant symbols
    y_base = strip_usdt(pair_name.split('-')[0])
    x_base = strip_usdt(pair_name.split('-')[1])

    # ENTRY
    # SHORT ENTRY
    if z > params['entry'] and not state.y_open and not state.x_open:
        if state.prev_entry_signal == 'short':
            logging.info(f"[SKIP] Short entry skipped for {pair_name} (previous candle also satisfied)")
        else:
            logging.info(f"[ENTRY] Short spread: sell {y_base}, buy {x_base}")
            first_order = await bot.place_order(y_base, "USDT", "sell", qty_y)
            if first_order:  # only place second if first succeeded
                second_order = await bot.place_order(x_base, "USDT", "buy", qty_x)
                if second_order:
                    state.y_open = state.x_open = True
                    state.side = "short"
                    state.prev_entry_signal = 'short'
                else:
                    logging.warning(f"Second leg failed, skipping opportunity for {pair_name}")
                    logging.warning(f"Second leg failed, cancelling first leg")
                    # attempt to reverse the first leg to avoid net exposure
                    rev = await bot.place_order(y_base, "USDT", "buy", qty_y)
                    if rev:
                        logging.info(f"[ENTRY] Reversal of first leg succeeded for {pair_name}")
                    else:
                        logging.error(
                            f"[ENTRY] Reversal of first leg FAILED for {pair_name} — manual intervention required")
            else:
                logging.warning(f"First leg failed, skipping opportunity for {pair_name}")

    # LONG ENTRY
    elif z < -params['entry'] and not state.y_open and not state.x_open:
        if state.prev_entry_signal == 'long':
            logging.info(f"[SKIP] Long entry skipped for {pair_name} (previous candle also satisfied)")
        else:
            logging.info(f"[ENTRY] Long spread: buy {y_base}, sell {x_base}")
            first_order = await bot.place_order(y_base, "USDT", "buy", qty_y)
            if first_order:  # only place second if first succeeded
                second_order = await bot.place_order(x_base, "USDT", "sell", qty_x)
                if second_order:
                    state.y_open = state.x_open = True
                    state.side = "long"
                    state.prev_entry_signal = 'long'
                else:
                    logging.warning(f"Second leg failed, skipping opportunity for {pair_name}")
                    logging.warning(f"Second leg failed, cancelling first leg")
                    rev = await bot.place_order(y_base, "USDT", "sell", qty_y)
                    if rev:
                        logging.info(f"[ENTRY] Reversal of first leg succeeded for {pair_name}")
                    else:
                        logging.error(
                            f"[ENTRY] Reversal of first leg FAILED for {pair_name} — manual intervention required")
            else:
                logging.warning(f"First leg failed, skipping opportunity for {pair_name}")

    # EXIT (updated: only place second leg after first leg succeeds;
    # if second fails attempt to reverse the first leg to avoid exposure)
    elif abs(z) < params['exit'] and state.y_open and state.x_open:
        logging.info(f"[EXIT] Closing {state.side} positions for {pair_name}")
        max_exit_attempts = 3
        attempt = 0
        while attempt < max_exit_attempts:
            attempt += 1

            if state.side == "short":
                # short: we sold y and bought x to open; to close short we BUY y and SELL x
                res1 = await bot.place_order(y_base, "USDT", "buy", qty_y)
                if not res1:
                    logging.warning(
                        f"[EXIT] Attempt {attempt}/{max_exit_attempts}: buy {y_base} failed; retrying in 5s")
                    await asyncio.sleep(5)
                    continue

                res2 = await bot.place_order(x_base, "USDT", "sell", qty_x)
                if not res2:
                    logging.error(
                        f"[EXIT] Second leg (sell {x_base}) failed after first succeeded — attempting reversal of first leg")
                    # try to unwind the first leg to avoid leaving an exposed position
                    rev = await bot.place_order(y_base, "USDT", "sell", qty_y)
                    if rev:
                        logging.info(f"[EXIT] Reversal succeeded for {pair_name}; will retry closing in next iteration")
                    else:
                        logging.error(f"[EXIT] Reversal FAILED for {pair_name} — manual intervention REQUIRED")
                    await asyncio.sleep(5)
                    continue

            else:  # long
                # long: we bought y and sold x to open; to close long we SELL y and BUY x
                res1 = await bot.place_order(y_base, "USDT", "sell", qty_y)
                if not res1:
                    logging.warning(
                        f"[EXIT] Attempt {attempt}/{max_exit_attempts}: sell {y_base} failed; retrying in 5s")
                    await asyncio.sleep(5)
                    continue

                res2 = await bot.place_order(x_base, "USDT", "buy", qty_x)
                if not res2:
                    logging.error(
                        f"[EXIT] Second leg (buy {x_base}) failed after first succeeded — attempting reversal of first leg")
                    rev = await bot.place_order(y_base, "USDT", "buy", qty_y)
                    if rev:
                        logging.info(f"[EXIT] Reversal succeeded for {pair_name}; will retry closing in next iteration")
                    else:
                        logging.error(f"[EXIT] Reversal FAILED for {pair_name} — manual intervention REQUIRED")
                    await asyncio.sleep(5)
                    continue

            # if we reached here both res1 and res2 were truthy
            logging.info(f"[EXIT] Positions closed successfully for {pair_name}")
            state.y_open = state.x_open = False
            state.side = None
            state.prev_entry_signal = None
            break

        if attempt >= max_exit_attempts and (state.y_open or state.x_open):
            logging.error(
                f"[EXIT] Failed to close positions after {max_exit_attempts} attempts for {pair_name}; manual review required")


async def main_loop():
    bin_client = Client(API_KEY, API_SECRET)
    bot = GoQuantBot()
    await bot.connect()
    await bot.subscribe()

    pair_states = {pair: PairState() for pair in PAIRS}
    y_queues = {}
    x_queues = {}
    step_sizes = {}

    # Initialize queues and step sizes
    for pair, params in PAIRS.items():
        y_sym, x_sym = pair.split('-')
        df_y = fetch_klines(bin_client, y_sym)
        df_x = fetch_klines(bin_client, x_sym)
        y_queues[pair] = deque(df_y['log'].tolist(), maxlen=LOOKBACK)
        x_queues[pair] = deque(df_x['log'].tolist(), maxlen=LOOKBACK)

        # Fetch step sizes
        y_step = await fetch_symbol_info(bin_client, y_sym)
        x_step = await fetch_symbol_info(bin_client, x_sym)
        step_sizes[pair] = (y_step, x_step)

        logging.info(f"[INIT] Loaded {LOOKBACK} candles for {pair} | step sizes: {y_step}, {x_step}")

    while True:
        for pair in PAIRS:
            y_sym, x_sym = pair.split('-')
            df_y = fetch_klines(bin_client, y_sym, lookback=1)
            df_x = fetch_klines(bin_client, x_sym, lookback=1)
            y_queues[pair].append(df_y['log'].iloc[-1])
            x_queues[pair].append(df_x['log'].iloc[-1])

        tasks = []
        for pair, params in PAIRS.items():
            state = pair_states[pair]
            y_step, x_step = step_sizes[pair]
            tasks.append(trade_pair(bot, pair, params, state, y_queues[pair], x_queues[pair], y_step, x_step))

        await asyncio.gather(*tasks)
        logging.info("Sleeping until next interval...\n")
        seconds_passed = time.time() % 60
        POLL_INTERVAL = 60 - seconds_passed
        await asyncio.sleep(POLL_INTERVAL)

if __name__ == "__main__":
    asyncio.run(main_loop())
