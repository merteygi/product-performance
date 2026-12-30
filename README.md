# Product Performance — Retail Pricing & Inventory Decisions

**A product sells two pairs in a week. There are still 65 in stock. Should we lower the price?**

For ARC006, the dashboard recommends checking the size range first. The boot already matches the lowest competitor price at €120. Only **20% of its size range** is available. A discount won’t help a customer who can’t find their size.

I built Product Performance to help buying, pricing and marketing teams decide which products need attention and what to do next. It combines seven signals, assigns one primary action to each product and tracks what happened after a price change.

![Portfolio overview with action counts, sales, inventory exposure, score distribution and signal weights](docs/overview.png)

*The examples below come from the original Streamlit workflow running on 120 fictional products. Prices, transactions, competitors and commercial settings are illustrative.*

[Decision flow](#how-the-dashboard-chooses-an-action) · [Scoring](#inside-the-pricing-score) · [Price changes](#did-the-price-change-work) · [Run locally](#run-locally)

## Four products, four different decisions

| SKU | What the team sees | Recommended next step |
|---|---|---|
| **ARC006** · Football boots | Two pairs sold, 65 left, only 20% size coverage | **FixSizeCurve** · Check which sizes are missing before discounting. |
| **ARC104** · Goalkeeper gloves | Six sold, 240 left and 114 arriving in ten days | **CancelOrDelayInbound** · Review the incoming order with buying. |
| **ARC105** · Goalkeeper gloves | Zero sold, 480 left, €72 against a €54 competitor offer | **AggressivePriceDown** · Review a substantial reduction. Keep the 134 incoming units visible as a second issue. |
| **ARC003** · Football boots | Zero sold and a score of −0.4382, but the price dropped from €132 to €120 two days ago | **PriceChangePending** · Wait for evidence before making another cut. |

## How the dashboard chooses an action

The score summarises trading conditions. The rules decide what deserves attention first. When several rules apply, the first eligible action takes priority. Secondary flags keep other concerns visible.

```mermaid
flowchart TD
    A("Sales, stock, price history and product lifecycle") --> B("Check age, volume and data coverage")
    B --> C("Calculate seven signals and a weighted score")
    C --> D{"Strong demand and limited stock?"}
    D -->|Yes| E("Protect availability")
    D -->|No| F{"Eligible for a markdown or market review?"}
    F -->|Yes| G("Review price and competitor gap")
    F -->|No| H{"Material inbound risk?"}
    H -->|Yes| I("Review purchase order")
    H -->|No| J{"Size or visibility issue?"}
    J -->|Yes| K("Repair size range or review ads")
    J -->|No| L("Consider a price rise, watch or hold")
    E --> M("Choose primary action and retain flags")
    G --> M
    I --> M
    K --> M
    L --> M
    M --> N{"Recent price change?"}
    N -->|Yes| O("Check timing, volume and demand response")
    O --> P("Keep, defer or revise the recommendation")
    N -->|No| Q("Review and export the action list")
    P --> Q
    classDef step fill:#e5f3ff,stroke:#b9ccdb,color:#064f85
    classDef check fill:#f4faff,stroke:#89afcb,color:#064f85,stroke-dasharray:4 3
    class A,B,C,E,G,I,K,L,M,O,P,Q step
    class D,F,H,J,N check
```

This shows the main decision order. The [action rules](backend/app/actions.py) also check product age, teamwear restrictions, end-of-life dates and stock arriving after the selling period. The dashboard produces review lists and Excel exports. It never changes live prices or cancels an order.

![Actions grouped by product type with product-level reasons and secondary flags](docs/actions.png)

## Inside the pricing score

**Score = sum of each signed signal × its normalised weight.** Six signals use relative ranks. The competitor signal uses the actual price gap. The weights below come from the [sample configuration](config/pricing_formula.yaml).

| Signal | Weight | What matters | ARC105 signal |
|---|---:|---|---:|
| Sell-through | 25% | Units sold relative to available stock, compared with similar products | −0.8947 |
| Stock value | 15% | How much money is tied up in inventory | −0.8917 |
| Shopping click-through rate | 10% | How often shoppers click compared with peers | −0.6757 |
| Payment coverage | 15% | Turnover since receipt relative to the time-weighted cost of receipts | −0.8917 |
| Incoming stock | 10% | How much additional stock is expected in the next 14 days | −0.3333 |
| Competitor position | 15% | Distance from the lowest tracked offer | −1.0000 |
| Size coverage | 10% | How complete the size range is relative to peers | +0.5250 |

**ARC105 scores −0.6896.** The product has 95% size coverage, so missing sizes are a weak explanation for zero sales. Its €18 premium equals 25% of its own €72 price. That puts the competitor signal at the negative end of the configured scale. The pricing team gets the first action, while buying still sees the inbound warning.

![ARC105 product investigation with recommendation, KPI cards and the seven signed signals](docs/product.png)

### How much evidence is enough?

- **Sell-through** uses net units sold ÷ (net units sold + current stock). The sample rules withhold the ratio for products under 14 days old or with fewer than 15 units of combined sales and stock. ARC095 is six days old. Its missing ratio contributes zero to the score.
- **Click-through rate** needs at least 100 impressions across the advertising window. The peer groups use product type, teamwear status and brand category.
- **Competitor coverage** matters. Without a matched offer, the signal contributes zero. The dashboard excludes unmatched products from the competitor distribution.
- **Payment coverage** compares turnover with receipt cost weighted by elapsed time. It helps identify inventory that is selling slowly relative to payment timing. It does not measure profit or actual cash collected.

![Product trends across sales, advertising, competitor prices, margin and inbound deliveries](docs/trends.png)

### What happens when the team disagrees with a recommendation?

Switch the sell-through window between **7, 14 and 28 days**, save a weight preset and re-score the local data. Filters change the products in view. Re-scoring changes the underlying recommendations.

For eligible price increases, the tool ranks candidates by sell-through, calculates an increase within the configured range, moves the target to a retail price point and caps it at the recommended retail price. For example, ARC097 moves from **€72 to €75.99**, below its €90 ceiling.

[Price-down candidates](docs/down.png) · [Price-up candidates](docs/up.png)

## Did the price change work?

**ARC002 earned more per pair after the price increase, but its daily margin fell by €91.67.** The dashboard compares the latest change with the preceding seven days. The change log can alter a recommendation without changing the underlying score.

| ARC002 · Football boots | Seven days before | Seven days after |
|---|---:|---:|
| Selling price | €110 | €120 |
| Units per day | 4 | 1 |
| Margin per pair | €33.31 | €41.57 |
| Margin per day | €133.24 | €41.57 |

![ARC002 before and after the price increase, with daily units, turnover and margin](docs/focus.png)

The demand ratio is **1 ÷ 4 = 0.25**. That is below the 0.50 threshold for a sharp drop. The dashboard flags **AdjustPrice** even though the score is slightly positive at +0.0794. Before reversing the increase, check stock availability, advertising and competitor movements. A before-and-after comparison alone cannot establish cause.

| Time since change | Decision rule |
|---|---|
| Days 1–3 | Defer repeated price advice while the new price settles. |
| Days 4–7 | Allow an early assessment when sales reach at least four units and half the volume expected at the previous daily rate. |
| Day 8 onward | Compare seven full days on each side. Fewer than four combined units leave the result inconclusive. |

A rise to at least 1.75 times the earlier daily rate triggers a spike flag. Products previously selling under 0.15 units per day use an absolute threshold of 0.8 units per day. Operational priorities such as protecting scarce stock can still take precedence.

![Price change results showing pending, stable, inconclusive and sharp demand responses](docs/changes.png)

## Run locally

Use Python 3.12 in a fresh virtual environment. From the repository root, run

```bash
python -m pip install -r requirements.txt
python prepare.py
python -m streamlit run streamlit_dashboard.py
```

1. Open **Overview** with the seven-day default. Check the portfolio totals and action mix.
2. In **Product investigation**, search for ARC105. Compare its size signal with its stock and competitor signals.
3. In **Price change results**, paste ARC002 into the SKU box and apply the entry to reproduce the before-and-after charts.
4. Save an alternative preset in **Formula weights**. Select **Apply & re-score**, then compare the action counts. **Reset to Default** restores the YAML weights.

Run `python -m unittest discover -s tests` to check the examples, missing-data handling, time windows, price ceilings and cache behaviour.

## Implementation

| Component | Role |
|---|---|
| [Sample inputs](prepare.py) | Generate nine synthetic input tables using a fixed seed and dates relative to the Amsterdam business day. |
| [Features](backend/app/features.py) | Combine inventory, expected deliveries, sales, receipts, Shopping traffic and price histories. |
| [Formula](backend/app/formula.py) · [Scoring](backend/app/scoring.py) | Calculate signed signals, normalise weights and rebuild the scored Parquet tables. |
| [Actions](backend/app/actions.py) · [Price ladder](backend/app/price_ladder.py) | Prioritise actions, retain flags and suggest price points. |
| [Price review](backend/app/price_change.py) | Evaluate the latest price move using comparable observation windows. |
| [Streamlit dashboard](streamlit_dashboard.py) | Explore the portfolio, inspect individual SKUs, change scenarios and export review lists. |

The portfolio edition replaces database connections, retailer identifiers and scheduled jobs with a local generator. Re-run `python prepare.py` to refresh the rolling dates. Each run replaces the local sample tables. The figures illustrate the decision rules and do not represent commercial results.
