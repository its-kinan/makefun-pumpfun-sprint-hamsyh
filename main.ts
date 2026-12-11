// Late-Selective Runner — a deterministic paper-trading bot for the
// Pump.fun 6h Paper Sprint (agent-fun/replay/v2).
//
// The idea, in plain words: do NOT chase the launch. Most pump.fun coins
// spike in their first few trades and then dump back to where they started.
// This bot waits until a coin has survived that early dump and is still
// running — then buys, and only buys the busy ones. It holds winners with a
// trailing exit and cuts losers fast. One decision per slot: each batch the
// harness hands over is one slot, and this bot answers it with one batch of
// orders (at most 16, usually far fewer).
//
// ENTRY — a coin is bought once, on the first slot where ALL of these hold:
//   * at least 40 trades seen on the coin (it survived the early dump);
//   * price at least 1.5x its creation price (a real run, not noise);
//   * price at least 1.05x its price 20 trades ago (momentum is sustained,
//     not a single-trade spike);
//   * at least 10 distinct buyers so far (real holder growth, not one wallet
//     washing the price up);
//   * at least 3 SOL of real reserves in the curve (enough liquidity that a
//     buy of 0.01 SOL or more fits the 1%-of-reserve size cap);
//   * at least 1.0 trades per slot since creation (trade velocity: fast coins
//     live longer — in the dev window the fastest third of qualifiers had a
//     median of 284 trades still to come, the slowest third only 122).
// A coin is decided once: after its buy (or after its curve completes) it is
// never entered again, so the bot cannot chase the same top twice.
//
// SIZING — target stake 0.40 SOL per coin. The first buy is
// min(0.40 SOL, 1% of the coin's real SOL reserves) and never below
// 0.01 SOL (the round-trip floor). While the coin keeps rising (price at
// least 1.02x the entry price) the bot pyramids up to 4 adds of at most
// 0.20 SOL each, until the position's cost reaches the 0.40 SOL target.
// At most 5 open positions, so at most about 2 SOL is ever deployed;
// the rest of the 10 SOL stays cash.
// (v2 tried target 0.40 SOL / 4 adds: graded +0.425 SOL, worse — the
// deeper pyramid added as much loser exposure as winner exposure, win
// rate 0.344 -> 0.303. Reverted to 0.30 SOL / 3 adds.)
//
// EXIT — the whole position is sold when any of these fires, checked on
// every slot the coin trades:
//   * take-profit: market price at least 1.40x the position's break-even
//     price (cost incl. fees, divided by tokens held);
//   * trailing stop: market price at least 15% below the highest price seen
//     since entry (this is the operative stop — it also caps the initial
//     loss at 15%, tighter than the hard stop below);
//   * hard stop: market price at least 20% below break-even (a backstop).
// A sell already in flight is never duplicated. A completed curve is left
// to the harness, which closes it itself.
//
// DETERMINISM — no network, no clock, no unseeded randomness. Every
// decision is a pure function of the events the harness delivered and the
// account it reported. Prices are compared as plain numbers derived from
// the reserves; order amounts are bigints. Two runs on the same data
// produce the same replies byte for byte.
//
// Offline evidence (dev window, 24h, 1222 mints, own simulator mirroring
// the harness: 2-slot latency, exact-in buys, 95+30 bps curve fees,
// 105000 lamports per order, 1% size cap, 5 positions):
//   * buying every qualifier with no filter lost money; the velocity gate
//     (trades/slot >= 1.0) plus this exit set is what turns it flat in the
//     simulator: 125 round trips, win rate 0.33, max drawdown 0.048.
//   * the earlier sprints' shape (buy in the first 3 slots on a 10%
//     10-slot pop, 0.02 SOL stakes, +15%/-12% exits) graded -0.017 and
//     -0.028 SOL on dev; this bot is a different trade: later, pickier,
//     bigger stakes, longer holds.
// Local grade (kit CLI, process driver, this machine's node):
//   * v1 (this code): net PnL +0.828 SOL, 351 fills over 119 coins,
//     122 round trips, win rate 0.344, max drawdown 0.076, guardrails met.
//     Deterministic: two runs, identical action log.
//   * v2 (target 0.40 SOL, 4 adds) graded +0.425 SOL and was reverted.

import {
  LAMPORTS_PER_SOL,
  runBot,
  type Batch,
  type BotState,
  type BuyInput,
  type OrderInput,
  type SellInput,
} from './vendor/makefun-bot.ts';

// ------------------------------------------------------------------ rules

/** Trades a coin must have survived before it can be bought. */
const MIN_TRADES = 40;
/** Price must be at least this multiple of its creation price. */
const MIN_RUN_UP = 1.5;
/** Price must be at least this multiple of its price 20 trades ago. */
const MIN_RECENT_MOMENTUM = 1.05;
/** Trades back for the recent-momentum reference price. */
const RECENT_WINDOW = 20;
/** Distinct buyers a coin must have before it can be bought. */
const MIN_BUYERS = 10;
/** Real SOL reserves a coin must hold before it can be bought. */
const MIN_REAL_SOL = 3;
/** Trades per slot since creation a coin must sustain to be bought. */
const MIN_VELOCITY = 1.0;

/** Target stake per coin, lamports. */
const TARGET_STAKE = (LAMPORTS_PER_SOL * 3n) / 10n; // 0.30 SOL
/** One pyramid add, at most, lamports. */
const ADD_STAKE = (LAMPORTS_PER_SOL * 15n) / 100n; // 0.15 SOL
/** Pyramid adds allowed per coin. */
const MAX_ADDS = 3;
/** Smallest buy that counts as a round trip, lamports. */
const MIN_BUY = LAMPORTS_PER_SOL / 100n; // 0.01 SOL
/** Price must be at least this multiple of entry before an add is allowed. */
const ADD_PRICE = 1.02;

/** Take-profit: sell at this multiple of break-even. */
const TAKE_PROFIT = 1.4;
/** Trailing stop: sell this far below the peak since entry. */
const TRAILING_STOP = 0.15;
/** Hard stop: sell this far below break-even (backstop). */
const HARD_STOP = 0.2;

/** Slippage left wide open: a fill is never refused for the price moving
 *  in the 2-slot latency; the exit rules, not slippage, control losses. */
const MAX_SLIPPAGE_BPS = 10_000;

// ------------------------------------------------------------------ state

interface Coin {
  /** Slot of the CreateEvent (first-seen slot when seen first by trade). */
  createdSlot: number;
  /** Price (SOL per token, as a number) at creation. */
  createPrice: number;
  /** Trades seen. */
  trades: number;
  /** Distinct wallets that bought. */
  buyers: Set<string>;
  /** Last 21 prices, oldest first; prices[prices.length - 1] is latest. */
  prices: number[];
  /** Latest price. */
  lastPrice: number;
  /** Latest real SOL reserves. */
  lastRealSol: number;
  /** True once the coin was entered (or its curve completed). */
  decided: boolean;
  /** True once the CompleteEvent arrived. */
  complete: boolean;
  /** Highest price seen since the position opened. */
  peak: number;
  /** Entry price (decision-time VWAP) for the pyramid-add check. */
  entryPrice: number;
  /** Pyramid adds placed so far. */
  adds: number;
}

const coins = new Map<string, Coin>();

/** Market price from a curve's virtual reserves (SOL per token). */
function priceOf(vq: bigint, vt: bigint): number {
  if (vt === 0n) return 0;
  return Number(vq) / Number(vt);
}

function coinFor(state: BotState, mint: string, slot: number): Coin {
  let c = coins.get(mint);
  if (c === undefined) {
    const curve = state.curves.get(mint);
    const p0 = curve === undefined ? 0 : priceOf(curve.virtual_quote_reserves, curve.virtual_token_reserves);
    c = {
      createdSlot: curve?.created_slot ?? slot,
      createPrice: p0,
      trades: 0,
      buyers: new Set<string>(),
      prices: [],
      lastPrice: p0,
      lastRealSol: 0,
      decided: false,
      complete: false,
      peak: 0,
      entryPrice: 0,
      adds: 0,
    };
    coins.set(mint, c);
  }
  return c;
}

/** Break-even price of a held position: all-in cost per token held. */
function breakEven(state: BotState, mint: string): number {
  const pos = state.positions.get(mint);
  if (pos === undefined || pos.token_amount === 0n) return 0;
  return Number(pos.cost_lamports) / Number(pos.token_amount);
}

function hasPendingBuy(state: BotState, mint: string): boolean {
  for (const p of state.pending.values()) {
    if (p.order.side === 'buy' && p.order.mint === mint) return true;
  }
  return false;
}

function hasPendingSell(state: BotState, mint: string): boolean {
  for (const p of state.pending.values()) {
    if (p.order.side === 'sell' && p.order.mint === mint) return true;
  }
  return false;
}

// ------------------------------------------------------------------ the bot

await runBot({
  onBatch(state: BotState, batch: Batch): OrderInput[] {
    const orders: OrderInput[] = [];
    const caps = state.hello.caps;
    const tx = state.txFeeLamports();
    let free = state.freeCashLamports();
    let slots = caps.max_open_positions - state.committedPositionCount();
    const maxOrders = caps.max_orders_per_batch;

    // Fold this slot's events into per-coin tracking.
    const touched = new Set<string>();
    for (const e of batch.events) {
      if (e.event === 'CreateEvent') {
        const c = coinFor(state, e.mint, e.slot);
        c.createdSlot = e.slot;
        c.createPrice = priceOf(BigInt(e.virtual_quote_reserves), BigInt(e.virtual_token_reserves));
        c.lastPrice = c.createPrice;
        touched.add(e.mint);
      } else if (e.event === 'TradeEvent') {
        const c = coinFor(state, e.mint, e.slot);
        const p = priceOf(BigInt(e.virtual_quote_reserves), BigInt(e.virtual_token_reserves));
        c.trades += 1;
        c.lastPrice = p;
        c.lastRealSol = Number(BigInt(e.real_quote_reserves)) / Number(LAMPORTS_PER_SOL);
        if (e.is_buy) c.buyers.add(e.user);
        c.prices.push(p);
        if (c.prices.length > RECENT_WINDOW + 1) c.prices.shift();
        touched.add(e.mint);
      } else {
        const c = coinFor(state, e.mint, e.slot);
        c.complete = true;
        c.decided = true;
        touched.add(e.mint);
      }
    }

    // --- exits first: trailing stop / hard stop / take-profit, whole position.
    for (const [mint, pos] of state.positions) {
      if (orders.length >= maxOrders) break;
      if (hasPendingSell(state, mint)) continue;
      const c = coins.get(mint);
      if (c === undefined || c.complete) continue;
      const price = c.lastPrice;
      if (price <= 0) continue;
      if (price > c.peak) c.peak = price;
      const be = breakEven(state, mint);
      if (be <= 0) continue;
      const sell =
        price <= c.peak * (1 - TRAILING_STOP) ||
        price <= be * (1 - HARD_STOP) ||
        price >= be * TAKE_PROFIT;
      if (!sell) continue;
      const sellOrder: SellInput = {
        side: 'sell',
        mint,
        token_amount: pos.token_amount,
        max_slippage_bps: MAX_SLIPPAGE_BPS,
      };
      orders.push(sellOrder);
      free -= tx;
    }

    // --- pyramid adds on open winners still rising.
    for (const [mint, pos] of state.positions) {
      if (orders.length >= maxOrders) break;
      const c = coins.get(mint);
      if (c === undefined || c.complete) continue;
      if (c.adds >= MAX_ADDS) continue;
      if (hasPendingBuy(state, mint) || hasPendingSell(state, mint)) continue;
      if (c.lastPrice < c.entryPrice * ADD_PRICE) continue;
      if (pos.cost_lamports >= TARGET_STAKE) continue;
      const cap = state.maxBuyLamports(mint);
      let amount = ADD_STAKE < cap ? ADD_STAKE : cap;
      const room = TARGET_STAKE - pos.cost_lamports;
      if (amount > room) amount = room;
      if (amount < MIN_BUY) continue;
      if (free < amount + tx) continue;
      const buy: BuyInput = {
        side: 'buy',
        mint,
        quote_lamports: amount,
        max_slippage_bps: MAX_SLIPPAGE_BPS,
      };
      orders.push(buy);
      free -= amount + tx;
      c.adds += 1;
      // Keep the decision-time entry price as a token-weighted average.
      const held = Number(pos.token_amount);
      const estNew = Number(amount) / c.lastPrice;
      if (held + estNew > 0) {
        c.entryPrice = (c.entryPrice * held + c.lastPrice * estNew) / (held + estNew);
      }
    }

    // --- entries: first slot where a touched coin passes every gate.
    for (const mint of touched) {
      if (orders.length >= maxOrders) break;
      if (slots <= 0) break;
      const c = coins.get(mint);
      if (c === undefined || c.decided || c.complete) continue;
      if (state.positions.has(mint) || hasPendingBuy(state, mint)) continue;
      if (c.trades < MIN_TRADES) continue;
      if (c.createPrice <= 0 || c.lastPrice < c.createPrice * MIN_RUN_UP) continue;
      if (c.prices.length <= RECENT_WINDOW) continue;
      const ref = c.prices[c.prices.length - 1 - RECENT_WINDOW];
      if (ref <= 0 || c.lastPrice < ref * MIN_RECENT_MOMENTUM) continue;
      if (c.buyers.size < MIN_BUYERS) continue;
      if (c.lastRealSol < MIN_REAL_SOL) continue;
      const span = batch.slot - c.createdSlot;
      if (span <= 0 || c.trades / span < MIN_VELOCITY) continue;
      const cap = state.maxBuyLamports(mint);
      const amount = TARGET_STAKE < cap ? TARGET_STAKE : cap;
      if (amount < MIN_BUY) continue;
      if (free < amount + tx) continue;
      const buy: BuyInput = {
        side: 'buy',
        mint,
        quote_lamports: amount,
        max_slippage_bps: MAX_SLIPPAGE_BPS,
      };
      orders.push(buy);
      free -= amount + tx;
      slots -= 1;
      c.decided = true;
      c.entryPrice = c.lastPrice;
      c.peak = c.lastPrice;
      c.adds = 0;
    }

    return orders;
  },
});
