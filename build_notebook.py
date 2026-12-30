"""
build_notebook.py
-----------------
Assembles sales_analysis.ipynb from the cell list below (using nbformat).
Keeping the notebook source in one script makes it easy to edit and rebuild.

Usage:
    python build_notebook.py
    jupyter nbconvert --to notebook --execute --inplace sales_analysis.ipynb
    jupyter nbconvert --to html sales_analysis.ipynb
"""
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

cells = []
md = lambda s: cells.append(new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(new_code_cell(s.strip("\n")))

# ---------------------------------------------------------------------------
md(r"""
# Sales Trend & Customer Churn Analysis
**InternCircle Project 03 (Intermediate): Customer Churn / Sales Trend Analysis**

> ⚠️ **All data in this notebook is simulated.** It comes from a generator written below, using documented
> assumptions. The *methods* carry over to real data; the *numbers* describe the simulation, not a real business.

## Business context
**Business:** *DesiKart* (fictional), a small Indian online store selling **Electronics, Fashion, Home and Books**.
It sells only through its website and app, and all amounts are in **Indian Rupees (₹)**.

**The manager wants four questions answered:**
1. Which **months** and **categories** earn the most?
2. Who are our **best customers**? Does a small group bring in most of the money?
3. Are we **losing customers**? How many, and how much revenue is at stake?
4. What should we **do next**?

**Units used throughout:** amounts in ₹. Large totals are shown in **₹ lakh** (1 lakh = ₹1,00,000), the usual unit in Indian business reports.
""")

md(r"""
## Step 1: The business question, in plain language

> *"Over the last 12 months, when and where did we make our money, which customers matter most,
> which customers have gone quiet, and what three things should we do about it?"*

Writing the question down **before** touching data keeps the analysis focused. Each later step maps to one part of it:

| Part of the question | Notebook step | Output |
|---|---|---|
| When do we make money? | Step 4: Monthly trend | Revenue by month + month-over-month growth |
| Where do we make money? | Step 5: Categories | Totals, averages, month × category pivot |
| Which customers matter most? | Step 6: Pareto | Revenue share of top 10% / 20% of customers |
| Who has gone quiet? | Step 7: Churn | Customers with no order in 90+ days |
| What should we do? | Step 8: Recommendations | 3 actions, each backed by a number |
""")

code(r"""
# --- Imports and global settings -------------------------------------------
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

pd.set_option("display.float_format", lambda v: f"{v:,.2f}")
pd.set_option("display.width", 120)

# All charts go into charts/ next to this notebook
CHART_DIR = "charts"
os.makedirs(CHART_DIR, exist_ok=True)

# One consistent, quiet chart style: thin marks, light y-grid, no top/right box
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    "figure.figsize": (10, 5),
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid.axis": "y",
    "grid.color": "#e6e6e6",
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
})

# Colour roles (fixed, colour-blind-safe order): blue = main series, orange = highlight, grey = reference
BLUE, ORANGE, GREY, INK = "#257de0", "#f47230", "#9a9a9a", "#333333"

def save_chart(fig, filename):
    # Every chart is laid out with tight_layout() and saved at 150 dpi in charts/
    fig.tight_layout()
    path = os.path.join(CHART_DIR, filename)
    fig.savefig(path, dpi=150)
    print(f"Saved -> {path}")

def lakh(rupees):
    # Format a rupee amount as '₹12.3 lakh' (1 lakh = 1,00,000)
    return f"₹{rupees / 1e5:,.1f} lakh"
""")

# ---------------------------------------------------------------------------
md(r"""
## Step 0: Building the synthetic dataset (simulated data)

### Why not just use uniform random numbers?
If every customer, month and category were drawn **uniformly at random**, the data would contain **no real patterns**.
Any "best month" or "top customer" we found would be pure noise and would change completely with a different random seed.
So the generator below builds in **realistic, written-down assumptions**. The analysis then has real signal to find,
and we can check whether our methods **recover what we put in**.

### Every assumption in the generator
| # | Assumption | Value used | Why it is realistic |
|---|---|---|---|
| A1 | Time window | 1 Jan 2025 to 31 Dec 2025 (12 months) | One full trading year |
| A2 | Customer base | 400 customers | Small online store |
| A3 | **Customer skew**: 3 segments with different yearly order rates | *Loyal* 10% of customers, about 28 orders/yr; *Regular* 50%, about 6/yr; *Occasional* 40%, about 2/yr | A few loyal buyers order very often, which makes the 80/20 test meaningful |
| A4 | Order counts are random around each segment's rate | Poisson draw, scaled to the time the customer is active; at least 1 order each | Real customers vary around a typical rate |
| A5 | **Seasonality** (relative order volume by month) | Jan 1.00, Feb 0.95, Mar 1.00, Apr 0.90, May 0.80, **Jun 0.70, Jul 0.70**, Aug 0.85, Sep 0.95, **Oct 1.50, Nov 1.70**, Dec 1.15 | Festive spike (Navratri/Diwali) in Oct–Nov, slow monsoon mid-year |
| A6 | Weekend effect | Sat/Sun get 1.15× the orders of a weekday | People shop more on weekends |
| A7 | **Category mix** (share of orders) | Fashion 38%, Home 25%, Electronics 22%, Books 15% | Fashion sells most often, Books least |
| A8 | Festive gifting | In Oct–Nov, Electronics is 1.6× more likely to be chosen | Diwali electronics sales |
| A9 | **Different price ranges per category** (median unit price, log-normal spread) | Electronics ₹7,500, Home ₹2,200, Fashion ₹1,400, Books ₹450 | Gadgets cost far more than books; prices are right-skewed |
| A10 | Quantity per order | 1 item (75%), 2 (18%), 3 (7%) | Most online orders are single-item |
| A11 | **Churn**: some customers stop buying partway through the year | 30% of Regular/Occasional and 5% of Loyal customers get a random "stop date" between 1 Apr and 15 Sep, with no orders after it | Models customers lost to competitors or bad experiences |
| A12 | Late joiners | 20% of non-loyal customers make their first possible order between 1 Feb and 31 Aug | The customer base grows during the year |
| A13 | Extra columns | City (8 metro cities), payment method (UPI 50%, Card 25%, COD 15%, NetBanking 10%) | Typical Indian e-commerce fields |
| A14 | **Deliberate data issues** | about 1.5% missing `unit_price`, about 3% missing `city`, about 0.5% missing `customer_id`, 25 exact duplicate rows, dates stored as text | Makes the cleaning step real |
| A15 | Reproducibility | `SEED = 42` (NumPy `default_rng`) | Anyone re-running the notebook gets identical numbers |

The generator also keeps a **hidden "truth" table** (each customer's segment and whether they really churned).
It is **not** used in the analysis. It appears only once, at the end of Step 7, to check how well the 90-day churn rule works.
""")

code(r"""
# --- Synthetic data generator (all assumptions A1-A15 live here) -----------
SEED = 42
rng = np.random.default_rng(SEED)

START, END = pd.Timestamp("2025-01-01"), pd.Timestamp("2025-12-31")      # A1
N_CUSTOMERS = 400                                                          # A2

SEGMENTS = {                     # A3: share of customers, expected orders per full year
    "Loyal":      {"share": 0.10, "orders_per_year": 28},
    "Regular":    {"share": 0.50, "orders_per_year": 6},
    "Occasional": {"share": 0.40, "orders_per_year": 2},
}
MONTH_WEIGHT = {1: 1.00, 2: 0.95, 3: 1.00, 4: 0.90, 5: 0.80, 6: 0.70,   # A5
                7: 0.70, 8: 0.85, 9: 0.95, 10: 1.50, 11: 1.70, 12: 1.15}
WEEKEND_BOOST = 1.15                                                      # A6
CATEGORIES = {                   # A7 + A9: order share, median unit price (₹), log-normal spread
    "Electronics": {"share": 0.22, "median_price": 7500, "sigma": 0.60},
    "Fashion":     {"share": 0.38, "median_price": 1400, "sigma": 0.50},
    "Home":        {"share": 0.25, "median_price": 2200, "sigma": 0.55},
    "Books":       {"share": 0.15, "median_price": 450,  "sigma": 0.40},
}
FESTIVE_MONTHS, FESTIVE_ELECTRONICS_BOOST = (10, 11), 1.6                 # A8
QTY_VALUES, QTY_PROBS = [1, 2, 3], [0.75, 0.18, 0.07]                    # A10
CHURN_PROB = {"Loyal": 0.05, "Regular": 0.30, "Occasional": 0.30}        # A11
CHURN_WINDOW = (pd.Timestamp("2025-04-01"), pd.Timestamp("2025-09-15"))
LATE_JOIN_PROB = 0.20                                                     # A12
LATE_JOIN_WINDOW = (pd.Timestamp("2025-02-01"), pd.Timestamp("2025-08-31"))
CITIES = ["Mumbai", "Delhi", "Bengaluru", "Chennai", "Hyderabad", "Pune", "Kolkata", "Ahmedabad"]  # A13
PAYMENTS, PAYMENT_PROBS = ["UPI", "Card", "COD", "NetBanking"], [0.50, 0.25, 0.15, 0.10]

# Daily "shopping intensity" for every day of the year (seasonality x weekend effect)
days = pd.date_range(START, END, freq="D")
day_weight = days.month.map(MONTH_WEIGHT).to_numpy() * np.where(days.dayofweek >= 5, WEEKEND_BOOST, 1.0)
day_weight = day_weight / day_weight.mean()          # normalise so an average day = 1


def random_date_between(lo, hi):
    # Uniformly random calendar date between two timestamps (inclusive)
    return lo + pd.Timedelta(days=int(rng.integers(0, (hi - lo).days + 1)))


def build_customers():
    # One row per customer: segment, active window [first_day, last_day], hidden churn flag
    seg_names = list(SEGMENTS)
    seg_probs = [SEGMENTS[s]["share"] for s in seg_names]
    rows = []
    for i in range(1, N_CUSTOMERS + 1):
        seg = rng.choice(seg_names, p=seg_probs)
        first_day = START
        if seg != "Loyal" and rng.random() < LATE_JOIN_PROB:                # A12
            first_day = random_date_between(*LATE_JOIN_WINDOW)
        churned = rng.random() < CHURN_PROB[seg]                             # A11
        last_day = END
        if churned:
            last_day = max(random_date_between(*CHURN_WINDOW), first_day + pd.Timedelta(days=30))
        rows.append({"customer_id": f"C{i:04d}", "segment": seg,
                     "first_day": first_day, "last_day": last_day, "truly_churned": churned})
    return pd.DataFrame(rows)


def pick_category(month):
    # Category choice, with Electronics boosted in festive months (A7, A8)
    names = list(CATEGORIES)
    w = np.array([CATEGORIES[c]["share"] for c in names])
    if month in FESTIVE_MONTHS:
        w[names.index("Electronics")] *= FESTIVE_ELECTRONICS_BOOST
    return rng.choice(names, p=w / w.sum())


def build_orders(customers):
    # Generate every order for every customer inside their active window
    orders = []
    for c in customers.itertuples():
        lo, hi = (c.first_day - START).days, (c.last_day - START).days
        window_w = day_weight[lo:hi + 1]
        # Expected orders = yearly rate x (share of the year's shopping intensity this customer is active for)  (A4)
        expected = SEGMENTS[c.segment]["orders_per_year"] * window_w.sum() / len(days)
        n_orders = max(1, rng.poisson(expected))
        day_idx = rng.choice(np.arange(lo, hi + 1), size=n_orders, p=window_w / window_w.sum())
        for d in day_idx:
            date = days[d]
            cat = pick_category(date.month)
            spec = CATEGORIES[cat]
            price = rng.lognormal(np.log(spec["median_price"]), spec["sigma"])   # A9: right-skewed prices
            orders.append({
                "customer_id": c.customer_id,
                "order_date": date.strftime("%Y-%m-%d"),          # stored as TEXT on purpose (A14)
                "category": cat,
                "quantity": int(rng.choice(QTY_VALUES, p=QTY_PROBS)),
                "unit_price": round(float(price), 0),
                "city": rng.choice(CITIES),
                "payment_method": rng.choice(PAYMENTS, p=PAYMENT_PROBS),
            })
    df = pd.DataFrame(orders).sort_values("order_date").reset_index(drop=True)
    df.insert(0, "order_id", [f"ORD{i:05d}" for i in range(1, len(df) + 1)])
    return df


def inject_data_issues(df):
    # A14: blank out a few values and double-log a few orders, like a messy real export
    df = df.copy()
    n = len(df)
    df.loc[rng.choice(n, size=int(0.015 * n), replace=False), "unit_price"] = np.nan
    df.loc[rng.choice(n, size=int(0.030 * n), replace=False), "city"] = np.nan
    df.loc[rng.choice(n, size=int(0.005 * n), replace=False), "customer_id"] = np.nan
    dupes = df.sample(n=25, random_state=SEED)                     # exact copies of 25 orders
    df = pd.concat([df, dupes]).sample(frac=1, random_state=SEED)  # shuffle so the copies are scattered
    return df.reset_index(drop=True)


customers_truth = build_customers()                  # hidden truth: used ONLY for the check in Step 7
raw = inject_data_issues(build_orders(customers_truth))
raw.to_csv("sales_raw.csv", index=False)             # save the raw export, as a real project would receive it
print(f"Generated {len(raw):,} raw order rows for {raw['customer_id'].nunique()} customers -> sales_raw.csv")
print(customers_truth["segment"].value_counts().to_string())
""")

# ---------------------------------------------------------------------------
md(r"""
## Step 2: Load and check the data
We now act like analysts who **received** `sales_raw.csv` and know nothing about how it was made.
Before any analysis we check four things:
- **shape**: how many rows and columns?
- **dtypes**: is each column stored as the right type? (Dates stored as text can't be grouped by month.)
- **missing values**: which columns have gaps, and how many?
- **duplicates**: are any orders logged twice? A duplicate would **double-count revenue**.
""")

code(r"""
df = pd.read_csv("sales_raw.csv")

print("Shape (rows, columns):", df.shape)
print("\nData types:")
print(df.dtypes.to_string())
df.head()
""")

code(r"""
# Missing values per column (count and %)
missing = pd.DataFrame({"missing": df.isna().sum(), "pct": (df.isna().mean() * 100).round(2)})
print(missing[missing["missing"] > 0])

# Exact duplicate rows (every column identical) and repeated order_ids
print("\nExact duplicate rows:", df.duplicated().sum())
print("Repeated order_id values:", df["order_id"].duplicated().sum())
""")

md(r"""
### Cleaning decisions, and why
| Issue | Fix | Reasoning |
|---|---|---|
| **Exact duplicate rows** | Drop them (`drop_duplicates`) | Every field is identical, **including `order_id`**, so it is the same order logged twice. Keeping it would inflate revenue and order counts. |
| **Missing `customer_id`** | Drop those rows | Without a customer we can't use the row for the Pareto or churn analysis. It is about 0.5% of rows, so the loss is tiny. (A real project would also ask the data owner why IDs went missing.) |
| **Missing `unit_price`** | Fill with the **median price of the same category** | Dropping would understate revenue. A *global* average would give a book an electronics-like price. The **median** is used instead of the mean because prices are right-skewed: a few very expensive items pull the mean up. |
| **Missing `city`** | Fill with `"Unknown"` | City isn't needed for the core questions, so we keep the row and label the gap honestly instead of guessing. |

**Order matters:** remove duplicates *first*, so the duplicate copies don't skew the category medians used for filling prices.
""")

code(r"""
rows_before = len(df)

# 1) Remove exact duplicates (same order logged twice)
df = df.drop_duplicates()
n_dupes_removed = rows_before - len(df)

# 2) Remove rows we cannot attribute to a customer
n_no_customer = df["customer_id"].isna().sum()
df = df.dropna(subset=["customer_id"])

# 3) Fill missing prices with the median price of that category
n_price_filled = df["unit_price"].isna().sum()
category_median = df.groupby("category")["unit_price"].transform("median")
df["unit_price"] = df["unit_price"].fillna(category_median)

# 4) Label missing cities honestly
n_city_filled = df["city"].isna().sum()
df["city"] = df["city"].fillna("Unknown")

df = df.reset_index(drop=True)
print(f"Duplicates removed:        {n_dupes_removed}")
print(f"Rows without customer:     {n_no_customer} (dropped)")
print(f"Prices filled (cat median):{n_price_filled:>4}")
print(f"Cities set to 'Unknown':   {n_city_filled}")
print(f"\nRows: {rows_before:,} -> {len(df):,}")
print("Remaining missing values:", int(df.isna().sum().sum()))
print("Remaining duplicate order_ids:", int(df['order_id'].duplicated().sum()))
""")

# ---------------------------------------------------------------------------
md(r"""
## Step 3: Feature engineering
The raw file has a *text* date and no revenue column. We add:
- `order_date` → real **datetime**, so we can do date arithmetic (needed for recency in Step 7)
- `month` (1–12) and `month_name`, for monthly trends
- `weekday`, to check the weekend effect
- `quarter` (Q1–Q4), for a higher-level seasonal view
- `order_value = quantity × unit_price`, the **revenue of each order**. Every money figure in this notebook is built from this column.
""")

code(r"""
df["order_date"] = pd.to_datetime(df["order_date"], format="%Y-%m-%d")
df["month"] = df["order_date"].dt.month
df["month_name"] = df["order_date"].dt.strftime("%b")
df["weekday"] = df["order_date"].dt.day_name()
df["quarter"] = "Q" + df["order_date"].dt.quarter.astype(str)
df["order_value"] = df["quantity"] * df["unit_price"]

print(df.dtypes.to_string())
print(f"\nDate range: {df['order_date'].min().date()} to {df['order_date'].max().date()}")
print(f"Orders: {len(df):,} | Customers: {df['customer_id'].nunique()} | Total revenue: ₹{df['order_value'].sum():,.0f} ({lakh(df['order_value'].sum())})")
df[["order_id", "order_date", "month", "month_name", "weekday", "quarter", "quantity", "unit_price", "order_value"]].head()
""")

code(r"""
# Quick sanity check of the new columns: revenue by quarter and by weekday
print(df.groupby("quarter")["order_value"].sum().map(lakh).to_string())
weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
avg_daily_orders = df.groupby(["weekday", "order_date"]).size().groupby("weekday").mean().reindex(weekday_order)
print("\nAverage orders per calendar day, by weekday:")
print(avg_daily_orders.round(2).to_string())
""")

# ---------------------------------------------------------------------------
md(r"""
## Step 4: Monthly revenue trend
We sum `order_value` by month, then use **`pct_change()`** for **month-over-month (MoM) growth**:

$$\text{MoM growth}_t = \frac{\text{Revenue}_t - \text{Revenue}_{t-1}}{\text{Revenue}_{t-1}} \times 100\%$$

January has no previous month, so its growth is `NaN`. That is expected, not an error.
""")

code(r"""
monthly = (df.groupby(["month", "month_name"], as_index=False)
             .agg(revenue=("order_value", "sum"), orders=("order_id", "count"))
             .sort_values("month")
             .reset_index(drop=True))
monthly["mom_growth_pct"] = monthly["revenue"].pct_change() * 100

best = monthly.loc[monthly["revenue"].idxmax()]
worst = monthly.loc[monthly["revenue"].idxmin()]
festive_share = monthly.loc[monthly["month"].isin([10, 11]), "revenue"].sum() / monthly["revenue"].sum() * 100
biggest_jump = monthly.loc[monthly["mom_growth_pct"].idxmax()]

display_tbl = monthly.assign(revenue_lakh=monthly["revenue"] / 1e5)[["month_name", "orders", "revenue_lakh", "mom_growth_pct"]]
print(display_tbl.to_string(index=False))
print(f"\nBest month : {best.month_name}  {lakh(best.revenue)}")
print(f"Worst month: {worst.month_name}  {lakh(worst.revenue)}")
print(f"Best month earned {best.revenue / worst.revenue:.1f}x the worst month")
print(f"Oct + Nov together = {festive_share:.1f}% of annual revenue (2 of 12 months)")
print(f"Biggest MoM jump: {biggest_jump.month_name} (+{biggest_jump.mom_growth_pct:.1f}%)")
""")

code(r"""
fig, ax = plt.subplots(figsize=(10, 5))
x = monthly["month_name"]
y = monthly["revenue"] / 1e5                                     # plot in ₹ lakh

ax.plot(x, y, color=BLUE, linewidth=2, marker="o", markersize=6, zorder=2)

# Mark and label the best and worst months only (selective labels, not every point)
for row, color, offset in [(best, BLUE, 14), (worst, ORANGE, -22)]:
    ax.scatter(row.month_name, row.revenue / 1e5, s=140, color=color, edgecolor="white", linewidth=2, zorder=3)
    label = f"{'Best' if row is best else 'Worst'}: {row.month_name} {lakh(row.revenue)}"
    ax.annotate(label, (row.month_name, row.revenue / 1e5), textcoords="offset points",
                xytext=(0, offset), ha="center", fontsize=10, fontweight="bold", color=INK)

ax.set_title(f"Revenue peaks in {best.month_name} (festive season) and bottoms out in {worst.month_name}")
ax.set_xlabel("Month (2025)")
ax.set_ylabel("Revenue (₹ lakh)")
ax.set_ylim(0, y.max() * 1.2)
save_chart(fig, "01_monthly_revenue_trend.png")
plt.show()
""")

md(r"""
**What the monthly trend shows** *(numbers from the output above)*: - **Best month: November (₹12.9 lakh). Worst: July (₹4.5 lakh).** The best month earned **2.9×** the worst.
- **October and November together bring in 26.4% of annual revenue** in just 2 of 12 months (an even spread would be 16.7%).
  October shows the **biggest month-over-month jump (+90.7%)**, the start of the festive season.
- **Mid-year is slow:** revenue drifts down from May to its July low. By quarter, Q3 is the weakest (₹17.2 lakh) and Q4 the strongest (₹31.9 lakh).
- **Weekends are busier:** Saturday (6.24) and Sunday (6.06) average more orders per day than any weekday (4.87–5.83).
- ⚠️ **Don't over-read single months.** January looks strong (₹10.4 lakh), but the generator gave January only an *average* weight (A5).
  Its high revenue is partly **random**: a handful of expensive Electronics orders can swing a month's total.
  Order *counts* follow the seasonal pattern more closely than revenue does.
- ✅ The analysis **recovered both patterns built into the data**: the Oct–Nov spike and the Jun–Jul slump.
""")

# ---------------------------------------------------------------------------
md(r"""
## Step 5: Category performance
**`groupby`** gives one summary row per category: total revenue, average order value and number of orders.
**`pivot_table`** then lays revenue out as a grid, **months down the side and categories across the top**,
so we can see *when* each category sells.
""")

code(r"""
by_cat = (df.groupby("category")["order_value"]
            .agg(total_revenue="sum", avg_order_value="mean", n_orders="count")
            .sort_values("total_revenue", ascending=False))
by_cat["revenue_share_pct"] = by_cat["total_revenue"] / by_cat["total_revenue"].sum() * 100
by_cat["order_share_pct"] = by_cat["n_orders"] / by_cat["n_orders"].sum() * 100
print(by_cat.to_string(float_format=lambda v: f"{v:,.1f}"))
""")

code(r"""
# Month x category revenue grid (₹ lakh). margins=True adds a 'Total' row and column.
pivot = pd.pivot_table(df, index=["month", "month_name"], columns="category", values="order_value",
                       aggfunc="sum", margins=True, margins_name="Total") / 1e5
print("Revenue by month and category (₹ lakh):")
print(pivot.to_string(float_format=lambda v: f"{v:.1f}"))

# Electronics share of revenue in festive months vs the rest of the year
is_festive = df["month"].isin([10, 11])
elec_share_festive = (df.loc[is_festive & (df["category"] == "Electronics"), "order_value"].sum()
                      / df.loc[is_festive, "order_value"].sum() * 100)
elec_share_rest = (df.loc[~is_festive & (df["category"] == "Electronics"), "order_value"].sum()
                   / df.loc[~is_festive, "order_value"].sum() * 100)
print(f"\nElectronics share of revenue: Oct-Nov {elec_share_festive:.1f}% vs other months {elec_share_rest:.1f}%")
""")

code(r"""
top_cat = by_cat.index[0]
fig, ax = plt.subplots(figsize=(10, 4.5))
plot_cat = by_cat.sort_values("total_revenue")                       # largest bar at the top
bars = ax.barh(plot_cat.index, plot_cat["total_revenue"] / 1e5, color=BLUE, height=0.6)

# Label each bar with its revenue share and order share, which tells the story
for bar, (cat, row) in zip(bars, plot_cat.iterrows()):
    ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
            f"{row.revenue_share_pct:.0f}% of revenue · {row.order_share_pct:.0f}% of orders",
            va="center", fontsize=10, color=INK)

ax.set_title(f"{top_cat} earns {by_cat.loc[top_cat, 'revenue_share_pct']:.0f}% of revenue "
             f"from only {by_cat.loc[top_cat, 'order_share_pct']:.0f}% of orders")
ax.set_xlabel("Total revenue, 2025 (₹ lakh)")
ax.set_ylabel("Category")
ax.grid(axis="x", color="#e6e6e6"); ax.grid(axis="y", visible=False)
ax.set_xlim(0, (by_cat["total_revenue"].max() / 1e5) * 1.55)
save_chart(fig, "02_revenue_by_category.png")
plt.show()
""")

md(r"""
**What the category view shows:** - **Electronics earns 64.7% of revenue from only 24.2% of orders**, because its average order (₹12,277) is about 19× a Books order (₹636).
- **Fashion is the busiest category (36.5% of orders) but earns only 16.4% of revenue.** It brings people in, but each order is small (₹2,059 on average).
- **Books: 14.8% of orders, just 2.1% of revenue.** That makes Books a traffic driver, not a profit centre.
- **Festive effect:** Electronics' share of revenue rises to **72.4% in Oct–Nov**, against 62.0% in other months.
- **groupby vs pivot_table:** the `groupby` table answers *"which category earns most overall?"*, while the pivot answers
  *"when does each category sell?"*. The Nov peak, for example, is almost entirely Electronics (₹9.7 of ₹12.9 lakh).
- **Risk to flag:** two-thirds of revenue depends on one category. A supply problem or a price war in Electronics would hit hard.
""")

# ---------------------------------------------------------------------------
md(r"""
## Step 6: Best customers (Pareto / 80-20 analysis)
The **Pareto principle** says that, very often, about **80% of results come from about 20% of causes**.
For a shop, that means *a small group of customers brings in most of the revenue*. It is a rule of thumb, not a law,
so we **measure** it instead of assuming it:
1. Total spend per customer, sorted from highest to lowest.
2. A **cumulative** share of revenue as we move down the list.
3. Read off the share held by the top 10% and the top 20% of customers.
""")

code(r"""
spend = (df.groupby("customer_id")
           .agg(total_spend=("order_value", "sum"), n_orders=("order_id", "count"))
           .sort_values("total_spend", ascending=False))
n_cust = len(spend)
spend["rank"] = np.arange(1, n_cust + 1)
spend["cum_revenue_pct"] = spend["total_spend"].cumsum() / spend["total_spend"].sum() * 100
spend["cum_customer_pct"] = spend["rank"] / n_cust * 100

n_top10, n_top20 = round(0.10 * n_cust), round(0.20 * n_cust)
top10_share = spend["total_spend"].iloc[:n_top10].sum() / spend["total_spend"].sum() * 100
top20_share = spend["total_spend"].iloc[:n_top20].sum() / spend["total_spend"].sum() * 100
top10_revenue = spend["total_spend"].iloc[:n_top10].sum()
avg_spend_top10 = spend["total_spend"].iloc[:n_top10].mean()
avg_spend_rest = spend["total_spend"].iloc[n_top10:].mean()
avg_orders_top10 = spend["n_orders"].iloc[:n_top10].mean()
avg_orders_rest = spend["n_orders"].iloc[n_top10:].mean()

print(f"Customers: {n_cust}")
print(f"Top 10% ({n_top10} customers) -> {top10_share:.1f}% of revenue ({lakh(top10_revenue)})")
print(f"Top 20% ({n_top20} customers) -> {top20_share:.1f}% of revenue")
print(f"Avg spend: top 10% ₹{avg_spend_top10:,.0f} vs everyone else ₹{avg_spend_rest:,.0f} "
      f"({avg_spend_top10 / avg_spend_rest:.1f}x)")
print(f"Avg orders: top 10% {avg_orders_top10:.1f} vs everyone else {avg_orders_rest:.1f}")
spend.head(10)
""")

code(r"""
fig, ax = plt.subplots(figsize=(10, 5.5))
xs = np.concatenate([[0], spend["cum_customer_pct"]])
ys = np.concatenate([[0], spend["cum_revenue_pct"]])
ax.plot(xs, ys, color=BLUE, linewidth=2, label="Actual cumulative revenue")
ax.plot([0, 100], [0, 100], color=GREY, linewidth=1.2, linestyle="--", label="If every customer spent the same")

# Mark the top-10% and top-20% cut-offs
for pct, share, color in [(10, top10_share, ORANGE), (20, top20_share, BLUE)]:
    ax.vlines(pct, 0, share, color=color, linestyle=":", linewidth=1.5)
    ax.hlines(share, 0, pct, color=color, linestyle=":", linewidth=1.5)
    ax.scatter(pct, share, s=90, color=color, edgecolor="white", linewidth=2, zorder=3)
    ax.annotate(f"Top {pct}% → {share:.1f}% of revenue", (pct, share), textcoords="offset points",
                xytext=(12, -14), fontsize=10, fontweight="bold", color=INK)

ax.set_title(f"The top 10% of customers bring in {top10_share:.0f}% of revenue; the top 20% bring {top20_share:.0f}%")
ax.set_xlabel("Customers, ranked by spend (cumulative % of all customers)")
ax.set_ylabel("Cumulative share of revenue (%)")
ax.set_xlim(0, 100); ax.set_ylim(0, 102)
ax.xaxis.set_major_formatter(mticker.PercentFormatter())
ax.yaxis.set_major_formatter(mticker.PercentFormatter())
ax.legend(loc="lower right", frameon=False)
save_chart(fig, "03_pareto_customer_revenue.png")
plt.show()
""")

md(r"""
**What the Pareto curve shows:** - **The top 10% of customers (40 people) bring in 52.0% of revenue (₹47.7 lakh).**
- **The top 20% (80 people) bring in 68.1%.** That is less extreme than a textbook 80/20, but still a strong concentration.
  The blue curve sits far above the grey "equal spend" line.
- On average, a top-10% customer spends **₹1,19,290 vs ₹12,251** for everyone else (**9.7×**) and places **22.2 orders vs 3.1**.
  They are worth more because they buy **more often**, not because each order is bigger.
- ✅ This matches the generator: about 8–10% of customers were "Loyal" buyers ordering about 28 times a year (A3).
- **Business meaning:** losing a single top-10% customer costs about as much as losing **10** ordinary ones.
""")

# ---------------------------------------------------------------------------
md(r"""
## Step 7: Churn (are we losing customers?)
**Recency** = days since a customer's last order, measured from a **snapshot date**.
Here the snapshot is the day after the last order in the data, as if we ran the report the next morning.

**Rule:** a customer with **no order in the last 90 days** is flagged **"at risk / churned"**.
90 days is a common e-commerce cut-off: long enough that a normal gap between orders rarely reaches it,
short enough to act before the customer is gone for good.

We report **how many** customers are flagged and **how much revenue they brought in** during the year, which is the revenue at stake.
""")

code(r"""
snapshot = df["order_date"].max() + pd.Timedelta(days=1)
CHURN_DAYS = 90

cust = df.groupby("customer_id").agg(
    first_order=("order_date", "min"),
    last_order=("order_date", "max"),
    n_orders=("order_id", "count"),
    revenue=("order_value", "sum"),
)
cust["recency_days"] = (snapshot - cust["last_order"]).dt.days
cust["status"] = np.where(cust["recency_days"] > CHURN_DAYS, "At risk / churned", "Active")
cust["top20"] = cust.index.isin(spend.index[:n_top20])           # high-value flag from Step 6

churn_summary = cust.groupby("status").agg(customers=("revenue", "size"), revenue=("revenue", "sum"))
churn_summary["customer_pct"] = churn_summary["customers"] / churn_summary["customers"].sum() * 100
churn_summary["revenue_pct"] = churn_summary["revenue"] / churn_summary["revenue"].sum() * 100

churned = cust[cust["status"] == "At risk / churned"]
n_churned, churned_revenue = len(churned), churned["revenue"].sum()
churned_pct = n_churned / len(cust) * 100
churned_rev_pct = churned_revenue / cust["revenue"].sum() * 100
n_churned_top20 = int(churned["top20"].sum())
churned_top20_revenue = churned.loc[churned["top20"], "revenue"].sum()

print(f"Snapshot date: {snapshot.date()}  |  churn rule: no order in > {CHURN_DAYS} days")
print(churn_summary.to_string(float_format=lambda v: f"{v:,.1f}"))
print(f"\nAt risk / churned: {n_churned} of {len(cust)} customers ({churned_pct:.1f}%)")
print(f"Revenue they brought in during 2025: {lakh(churned_revenue)} ({churned_rev_pct:.1f}% of total)")
print(f"Median recency of churned customers: {churned['recency_days'].median():.0f} days")
print(f"High-value (top 20%) customers among them: {n_churned_top20}, who spent {lakh(churned_top20_revenue)}")
""")

code(r"""
fig, ax = plt.subplots(figsize=(10, 5))
bins = np.arange(0, cust["recency_days"].max() + 15, 15)
active_r = cust.loc[cust["status"] == "Active", "recency_days"]
churn_r = cust.loc[cust["status"] != "Active", "recency_days"]
ax.hist([active_r, churn_r], bins=bins, stacked=True, color=[BLUE, ORANGE],
        edgecolor="white", linewidth=1.5, label=[f"Active ({len(active_r)})", f"At risk / churned ({len(churn_r)})"])
ax.axvline(CHURN_DAYS, color=INK, linestyle="--", linewidth=1.2)
ax.text(CHURN_DAYS + 3, ax.get_ylim()[1] * 0.92, "90-day cut-off", fontsize=10, color=INK)

ax.set_title(f"{n_churned} customers ({churned_pct:.0f}%) have not ordered in 90+ days; "
             f"together they spent {lakh(churned_revenue)} this year")
ax.set_xlabel("Recency: days since last order (as of " + snapshot.strftime("%d %b %Y") + ")")
ax.set_ylabel("Number of customers")
ax.legend(frameon=False)
save_chart(fig, "04_churn_recency.png")
plt.show()
""")

md(r"""
### Sanity check: how good is the 90-day rule? *(only possible because the data is simulated)*
In real life we never know for sure who has left. Here the generator kept a hidden truth table, so we can compare the rule against it.
This is **not** part of the business analysis. It tests whether our **method** works.
""")

code(r"""
check = cust[["status"]].join(customers_truth.set_index("customer_id")[["segment", "truly_churned"]])
confusion = pd.crosstab(check["status"], check["truly_churned"].map({True: "Truly churned", False: "Still active"}))
print(confusion.to_string())
flagged = check["status"] == "At risk / churned"
precision = check.loc[flagged, "truly_churned"].mean() * 100
recall = flagged[check["truly_churned"]].mean() * 100
print(f"\nOf the customers we flagged, {precision:.0f}% really had stopped buying (precision).")
print(f"Of the customers who really stopped, we caught {recall:.0f}% (recall).")
print("\nFalse alarms by segment (flagged but still active):")
print(check.loc[flagged & ~check["truly_churned"], "segment"].value_counts().to_string())
""")

md(r"""
**What the churn analysis shows:** - **181 of 400 customers (45.2%) have not ordered in 90+ days.** Together they spent **₹15.1 lakh (16.4% of revenue)** this year.
- Their share of *revenue* (16.4%) is much smaller than their share of *customers* (45.2%), so most of them were **low spenders**.
  But **9 are high-value (top 20%) customers** who spent ₹4.1 lakh, and they are the urgent ones.
- The median churned customer last ordered **231 days** ago. Many bought once early in the year and never returned.
- **How good is the 90-day rule?** In the simulation it caught **every** customer who really stopped (100% recall).
  But only **66%** of the flagged customers had really stopped (precision): 61 were false alarms, **49 of them occasional buyers**
  who order about twice a year and simply hadn't needed anything yet.
- **Lesson:** "at risk / churned" is a **list to investigate**, not a verdict. On real data we can't run this check,
  which is exactly why the caveats in Step 8 matter.
""")

# ---------------------------------------------------------------------------
md(r"""
## Step 8: Recommendations
Each action below is tied to a number computed above. The code prints them straight from the variables,
so the text can't drift from the analysis.
""")

code(r"""
recommendations = [
    f"1. Launch a VIP loyalty programme for the top 10% of customers ({n_top10} people). "
    f"They bring in {top10_share:.1f}% of all revenue ({lakh(top10_revenue)}) and spend "
    f"{avg_spend_top10 / avg_spend_rest:.1f}x more than an average other customer, so keeping even a few of them "
    f"matters more than any other single action.",

    f"2. Run a win-back campaign for the {n_churned} customers ({churned_pct:.1f}%) with no order in 90+ days. "
    f"They spent {lakh(churned_revenue)} ({churned_rev_pct:.1f}% of revenue) this year. Start with the "
    f"{n_churned_top20} of them who are in the top 20% by spend ({lakh(churned_top20_revenue)}).",

    f"3. Plan stock and marketing budget around the festive season. October and November alone produce "
    f"{festive_share:.1f}% of annual revenue, with {best.month_name} the best month ({lakh(best.revenue)}, "
    f"{best.revenue / worst.revenue:.1f}x {worst.month_name}), and Electronics' share of revenue rises to "
    f"{elec_share_festive:.1f}% in those months (vs {elec_share_rest:.1f}% otherwise). Stock up on Electronics "
    f"by September, and use slow {worst.month_name} for low-cost re-engagement offers.",
]
print("\n\n".join(recommendations))
""")

md(r"""
### Caveats (read before acting)
- **The data is simulated.** Every pattern above, including the festive peak, the loyal segment and churn, was *built into the generator*
  (assumptions A3, A5, A8, A11). This notebook shows that the **methods recover the patterns**; it does **not** show that a real store behaves this way.
- **Real data is messier.** It has returns and cancellations, discounts, repeat customers who log in with new IDs, and more.
- **The 90-day rule mixes two groups.** It flags genuinely lost customers *and* infrequent buyers who simply haven't needed anything yet
  (see the sanity check in Step 7). On real data, compare each customer's recency with *their own* usual gap between orders.
- **One year of data** can't separate a seasonal pattern from a one-off event. Two or more years are needed to confirm seasonality.
""")

code(r"""
# Key numbers in one place (used to write and check business_brief.md)
summary = {
    "Orders (clean)": f"{len(df):,}",
    "Customers": n_cust,
    "Total revenue": lakh(df["order_value"].sum()),
    "Best month": f"{best.month_name} ({lakh(best.revenue)})",
    "Worst month": f"{worst.month_name} ({lakh(worst.revenue)})",
    "Oct+Nov share of revenue": f"{festive_share:.1f}%",
    "Top category": f"{top_cat} ({by_cat.loc[top_cat, 'revenue_share_pct']:.1f}% of revenue, {by_cat.loc[top_cat, 'order_share_pct']:.1f}% of orders)",
    "Top 10% customers' revenue share": f"{top10_share:.1f}%",
    "Top 20% customers' revenue share": f"{top20_share:.1f}%",
    "At risk / churned customers": f"{n_churned} ({churned_pct:.1f}%)",
    "Revenue from churned customers": f"{lakh(churned_revenue)} ({churned_rev_pct:.1f}%)",
}
for k, v in summary.items():
    print(f"{k:<36} {v}")
""")

nb = new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["language_info"] = {"name": "python"}
nbformat.write(nb, "sales_analysis.ipynb")
print(f"Wrote sales_analysis.ipynb with {len(cells)} cells")
