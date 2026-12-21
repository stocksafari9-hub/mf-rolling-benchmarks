import requests
import pandas as pd
import numpy as np
import json
import time
from datetime import datetime, timezone
import warnings

warnings.filterwarnings("ignore")

# Primary dynamic search terms for pre-2020 physical index/debt proxies
BENCHMARK_SEARCH_TERMS = {
    "NIFTY 50": ["nifty 50", "index", "direct", "growth"],
    "NIFTY 500": ["nifty 500", "index", "direct", "growth"],
    "NIFTY MIDCAP 150": ["midcap 150", "index", "direct", "growth"],
    "NIFTY SMALLCAP 250": ["smallcap 250", "index", "direct", "growth"],
    "NASDAQ 100": ["nasdaq", "direct", "growth"],
    "NIFTY LIQUID INDEX": ["liquid", "direct", "growth"],
    "NIFTY GILT 10Y": ["constant maturity", "direct", "growth"],
}

# Verified pre-2020 fallback scheme codes in case AMFI naming variations miss dynamic discovery
FALLBACK_BENCHMARK_CODES = {
    "NASDAQ 100": {"code": "145552", "name": "Motilal Oswal Nasdaq 100 FOF - Direct Plan Growth"},
    "NIFTY 50": {"code": "120716", "name": "UTI Nifty 50 Index Fund - Direct Plan - Growth"},
    "NIFTY 500": {"code": "147625", "name": "Motilal Oswal Nifty 500 Index Fund - Direct Plan - Growth"},
    "NIFTY MIDCAP 150": {"code": "147622", "name": "Motilal Oswal Nifty Midcap 150 Index Fund - Direct Plan - Growth"},
    "NIFTY SMALLCAP 250": {"code": "147623", "name": "Motilal Oswal Nifty Smallcap 250 Index Fund - Direct Plan - Growth"},
    "NIFTY LIQUID INDEX": {"code": "119800", "name": "SBI Liquid Fund - Direct Plan - Growth"},
    "NIFTY GILT 10Y": {"code": "118387", "name": "Bandhan 10 year Constant Maturity Gilt Fund - Direct Plan - Growth"},
}

# Tier-3 Synthetic Hybrid Blends (Equity weight applied to NIFTY 50, remainder to NIFTY LIQUID INDEX)
SYNTHETIC_HYBRID_BLENDS = {
    "SYNTHETIC_AGGRESSIVE": 0.65,
    "SYNTHETIC_BAF": 0.50,
    "SYNTHETIC_MULTI_ASSET": 0.50,
    "SYNTHETIC_EQ_SAVINGS": 0.35,
    "SYNTHETIC_CONSERVATIVE": 0.15,
}

CATEGORY_TO_BENCHMARK = {
    "Large Cap": "NIFTY 50",
    "Large & Mid Cap": "SYNTHETIC_LARGE_MIDCAP",
    "Mid Cap": "NIFTY MIDCAP 150",
    "Small Cap": "NIFTY SMALLCAP 250",
    "Flexi Cap": "NIFTY 500",
    "Multi Cap": "NIFTY 500",
    "ELSS": "NIFTY 500",
    "Value/Contra": "NIFTY 500",
    "Focused": "NIFTY 500",
    "Gilt": "NIFTY GILT 10Y",
    "Liquid": "NIFTY LIQUID INDEX",
    "Overnight": "NIFTY LIQUID INDEX",
    "Money Market": "NIFTY LIQUID INDEX",
    "Ultra Short Duration": "NIFTY LIQUID INDEX",
    "Low Duration": "NIFTY LIQUID INDEX",
    "Short Duration": "NIFTY LIQUID INDEX",
    "Medium Duration": "NIFTY LIQUID INDEX",
    "Long Duration": "NIFTY LIQUID INDEX",
    "Corporate Bond": "NIFTY LIQUID INDEX",
    "Banking & PSU": "NIFTY LIQUID INDEX",
    "Credit Risk": "NIFTY LIQUID INDEX",
    "Dynamic Bond": "NIFTY LIQUID INDEX",
    "Floater": "NIFTY LIQUID INDEX",
    "Arbitrage": "SYNTHETIC_ARBITRAGE",
    "Aggressive Hybrid": "SYNTHETIC_AGGRESSIVE",
    "Balanced Advantage": "SYNTHETIC_BAF",
    "Multi Asset": "SYNTHETIC_MULTI_ASSET",
    "Equity Savings": "SYNTHETIC_EQ_SAVINGS",
    "Conservative Hybrid": "SYNTHETIC_CONSERVATIVE",
}

DEBT_AND_ARBITRAGE_CATEGORIES = {
    "Liquid", "Overnight", "Money Market", "Ultra Short Duration",
    "Low Duration", "Short Duration", "Medium Duration", "Long Duration",
    "Corporate Bond", "Banking & PSU", "Credit Risk", "Dynamic Bond",
    "Gilt", "Floater", "Arbitrage",
}


def get_secure_session():
    session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    })
    return session


def categorize_fund(name):
    n = " ".join(name.lower().split())

    # Require Direct Growth plans
    if not (("direct" in n or "dir" in n) and ("growth" in n or "gr" in n)):
        return None

    # Exclude Regular, Dividend/IDCW, Bonus, and Unclaimed plans
    exclude_plan_terms = [
        "regular", "reg", "idcw", "dividend", "div", "income distribution",
        "withdrawal", "bonus", "unclaimed", "i.e.f", "ief", "segregated"
    ]
    if any(x in n for x in exclude_plan_terms):
        return None

    # Exclude Passive/FOF/Solution-Oriented/International from active peer rankings
    exclude_type_terms = [
        "index", "idx", "etf", "exchange traded", "fof", "fund of fund",
        "child", "retirement", "series", "offshore", "global", "international"
    ]
    if any(x in n for x in exclude_type_terms):
        return None

    # Hybrid & Arbitrage
    if "arbitrage" in n:
        return "Arbitrage"
    if any(x in n for x in ["balanced advantage", "baf", "dynamic asset"]):
        return "Balanced Advantage"
    if "multi asset" in n:
        return "Multi Asset"
    if "equity savings" in n:
        return "Equity Savings"
    if any(x in n for x in ["aggressive hybrid", "balanced hybrid", "equity hybrid"]):
        return "Aggressive Hybrid"
    if any(x in n for x in ["conservative hybrid", "debt hybrid"]):
        return "Conservative Hybrid"

    # Equity
    if any(x in n for x in ["elss", "tax saver", "tax saving", "tax fund"]):
        return "ELSS"
    if any(x in n for x in ["large & mid", "large and mid", "large & midcap", "large and midcap", "largemidcap"]):
        return "Large & Mid Cap"
    if "small cap" in n or "smallcap" in n:
        return "Small Cap"
    if "mid cap" in n or "midcap" in n:
        return "Mid Cap"
    if any(x in n for x in ["large cap", "largecap", "bluechip", "blue chip"]):
        return "Large Cap"
    if "flexi cap" in n or "flexicap" in n:
        return "Flexi Cap"
    if "multi cap" in n or "multicap" in n:
        return "Multi Cap"
    if "value" in n or "contra" in n:
        return "Value/Contra"
    if "focused" in n or "focus" in n:
        return "Focused"

    # Debt
    if "liquid" in n:
        return "Liquid"
    if "overnight" in n:
        return "Overnight"
    if "money market" in n:
        return "Money Market"
    if "ultra short" in n:
        return "Ultra Short Duration"
    if "low duration" in n:
        return "Low Duration"
    if "short duration" in n or "short term" in n:
        return "Short Duration"
    if "medium duration" in n:
        return "Medium Duration"
    if any(x in n for x in ["long duration", "medium to long"]) or (
        "long term" in n and "advantage" not in n and "equity" not in n
    ):
        return "Long Duration"
    if "corporate bond" in n:
        return "Corporate Bond"
    if "banking & psu" in n or "banking and psu" in n:
        return "Banking & PSU"
    if "credit risk" in n:
        return "Credit Risk"
    if "dynamic bond" in n:
        return "Dynamic Bond"
    if "gilt" in n or "constant maturity" in n:
        return "Gilt"
    if "floater" in n or "floating rate" in n:
        return "Floater"

    return "Sectoral/Thematic"


def fetch_nav_robust(scheme_code, session):
    url = f"https://api.mfapi.in/mf/{scheme_code}"
    for attempt in range(1, 5):
        try:
            response = session.get(url, timeout=10)
            if response.status_code == 429:
                print("[HTTP 429 Triggered! Sleeping 3s...]", end=" ", flush=True)
                time.sleep(3)
                continue
            if response.status_code != 200:
                return None

            data = response.json().get("data", [])
            if not data:
                return None

            df = pd.DataFrame(data)
            df["date"] = pd.to_datetime(df["date"], format="%d-%m-%Y", errors="coerce")
            df["nav"] = pd.to_numeric(df["nav"], errors="coerce")

            # Strict sanitization: drop NaN, non-positive NAVs, and duplicate dates
            df = df.dropna(subset=["date", "nav"])
            df = df[df["nav"] > 0]
            df = df.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)

            if df.empty:
                return None
            return df
        except Exception:
            time.sleep(2)
    return None


def calc_3y_median(df, category=None):
    if df is None or len(df) < 500:
        return None

    max_date = df["date"].max()
    eval_start_date = max_date - pd.DateOffset(years=3)
    eval_df = df[df["date"] >= eval_start_date].copy()
    if eval_df.empty:
        return None

    eval_df["target_date"] = eval_df["date"] - pd.DateOffset(years=3)
    lookup_df = df[["date", "nav"]].rename(columns={"date": "lookup_date", "nav": "past_nav"})

    merged = pd.merge_asof(
        eval_df.sort_values("target_date"),
        lookup_df.sort_values("lookup_date"),
        left_on="target_date",
        right_on="lookup_date",
        direction="backward",
    )
    merged = merged.dropna(subset=["past_nav", "nav"])
    merged = merged[(merged["past_nav"] > 0) & (merged["nav"] > 0)]
    merged["gap_to_target"] = (merged["target_date"] - merged["lookup_date"]).dt.days
    valid_rolls = merged[merged["gap_to_target"] <= 15].copy()

    if len(valid_rolls) < 50:
        return None

    valid_rolls["exact_days"] = (valid_rolls["date"] - valid_rolls["lookup_date"]).dt.days
    valid_rolls = valid_rolls[valid_rolls["exact_days"] > 0]
    if valid_rolls.empty:
        return None

    valid_rolls["cagr"] = ((valid_rolls["nav"] / valid_rolls["past_nav"]) ** (365.25 / valid_rolls["exact_days"])) - 1
    valid_rolls = valid_rolls[np.isfinite(valid_rolls["cagr"])]
    if len(valid_rolls) < 50:
        return None

    med_val = float(valid_rolls["cagr"].median() * 100)
    if not np.isfinite(med_val):
        return None

    med_rounded = round(med_val, 2)

    # Sanity check against corrupted API glitches (e.g., 126.29% Overnight fund or 0.0% dead plans)
    if category in DEBT_AND_ARBITRAGE_CATEGORIES:
        if med_rounded <= 0.1 or med_rounded > 25.0:
            return None
    elif category is not None:
        if med_rounded < -50.0 or med_rounded > 80.0:
            return None

    return med_rounded


def build_synthetic_blend(df_a, df_b, weight_a, annual_spread=0.0):
    a = df_a[df_a["date"] >= "2019-12-01"][["date", "nav"]].copy()
    b = df_b[df_b["date"] >= "2019-12-01"][["date", "nav"]].copy()

    merged = pd.merge(a, b, on="date", how="outer", suffixes=("_a", "_b")).sort_values("date")
    merged = merged.ffill().dropna()

    merged["ret_a"] = merged["nav_a"].pct_change().fillna(0.0)
    merged["ret_b"] = merged["nav_b"].pct_change().fillna(0.0)

    daily_spread = (1.0 + annual_spread) ** (1.0 / 252.0) - 1.0 if annual_spread != 0.0 else 0.0
    merged["blend_ret"] = (merged["ret_a"] * weight_a) + (merged["ret_b"] * (1.0 - weight_a)) + daily_spread

    synthetic_navs = [100.0]
    for ret in merged["blend_ret"].iloc[1:]:
        synthetic_navs.append(synthetic_navs[-1] * (1.0 + ret))

    merged["nav"] = synthetic_navs
    final_df = merged[["date", "nav"]].copy()
    return final_df[final_df["date"] >= "2020-01-01"].reset_index(drop=True)


def df_to_history_array(df_2020):
    return [
        {"time": int(r["date"].timestamp() * 1000), "nav": round(float(r["nav"]), 4)}
        for _, r in df_2020.iterrows()
        if np.isfinite(r["nav"]) and r["nav"] > 0
    ]


def main():
    session = get_secure_session()
    print("1. Downloading AMFI Master List & Hunting for Established Proxies...")
    amfi_res = session.get("https://www.amfiindia.com/spages/NAVAll.txt", timeout=15)

    nav_dict = {}
    categorized_funds = {}
    all_raw_funds = []

    if amfi_res.status_code == 200:
        for line in amfi_res.text.split("\n"):
            cols = line.split(";")
            if len(cols) >= 6:
                nav_str, date_str, scheme_code = cols[-2].strip(), cols[-1].strip(), cols[0].strip()
                if nav_str and nav_str != "N.A.":
                    try:
                        nav_val = float(nav_str)
                        if not np.isfinite(nav_val) or nav_val <= 0:
                            continue

                        full_name = " ".join(" - ".join([c.strip() for c in cols[3:-2] if c.strip()]).split())
                        all_raw_funds.append({"code": scheme_code, "name": full_name})

                        isin1, isin2 = cols[1].strip().upper(), cols[2].strip().upper()
                        if isin1 and isin1 != "-":
                            nav_dict[isin1] = {"nav": nav_val, "date": date_str, "schemeCode": scheme_code}
                        if isin2 and isin2 != "-":
                            nav_dict[isin2] = {"nav": nav_val, "date": date_str, "schemeCode": scheme_code}

                        cat = categorize_fund(full_name)
                        if cat:
                            clean_name = " ".join(
                                full_name.replace("- Direct Plan", "")
                                .replace("- Direct", "")
                                .replace("- Growth Option", "")
                                .replace("- Growth", "")
                                .replace("Growth", "")
                                .strip()
                                .split()
                            )
                            if cat not in categorized_funds:
                                categorized_funds[cat] = []
                            if not any(f["code"] == scheme_code for f in categorized_funds[cat]):
                                categorized_funds[cat].append({"code": scheme_code, "name": clean_name})
                    except ValueError:
                        pass

    with open("latest_navs.json", "w") as f:
        json.dump(nav_dict, f, allow_nan=False)
    print(f"Saved latest_navs.json with {len(nav_dict)} ISINs")

    final_output = {
        "last_updated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "indices": {},
        "peer_groups": {},
        "fund_medians": {},
        "index_history": {},
    }

    index_dataframes = {}
    discovered_proxy_names = {}
    vintage_cutoff = pd.to_datetime("2020-01-15")

    print("\n2. Discovering Age-Aware Benchmarks (Must predate 2020-01-15)...")
    for b_key, terms in BENCHMARK_SEARCH_TERMS.items():
        found = False
        for fund in all_raw_funds:
            n_lower = fund["name"].lower()
            if any(bad in n_lower for bad in ["idcw", "dividend", "regular", "bonus", "unclaimed"]):
                continue
            if all(term in n_lower for term in terms):
                print(f" -> Testing [{b_key}] {fund['name']}...", end=" ", flush=True)
                df = fetch_nav_robust(fund["code"], session)
                if df is not None and df["date"].min() <= vintage_cutoff:
                    vintage_str = df["date"].min().strftime("%Y-%m-%d")
                    print(f"PASS (Vintage: {vintage_str})")
                    df_2020 = df[df["date"] >= "2020-01-01"].reset_index(drop=True)
                    index_dataframes[b_key] = df
                    discovered_proxy_names[b_key] = f"{fund['name']} (Since {vintage_str})"
                    med = calc_3y_median(df)
                    final_output["indices"][b_key] = {"rolling_3Y": med if med is not None else "-"}
                    final_output["index_history"][b_key] = df_to_history_array(df_2020)
                    found = True
                    break
                else:
                    print("REJECTED (Too young or API failed)")
                time.sleep(1)

        # Fallback to verified pre-2020 scheme code if dynamic search missed it
        if not found and b_key in FALLBACK_BENCHMARK_CODES:
            fb = FALLBACK_BENCHMARK_CODES[b_key]
            print(f" -> Fallback [{b_key}] {fb['name']} ({fb['code']})...", end=" ", flush=True)
            df = fetch_nav_robust(fb["code"], session)
            if df is not None and df["date"].min() <= vintage_cutoff:
                vintage_str = df["date"].min().strftime("%Y-%m-%d")
                print(f"PASS (Vintage: {vintage_str})")
                df_2020 = df[df["date"] >= "2020-01-01"].reset_index(drop=True)
                index_dataframes[b_key] = df
                discovered_proxy_names[b_key] = f"{fb['name']} (Since {vintage_str})"
                med = calc_3y_median(df)
                final_output["indices"][b_key] = {"rolling_3Y": med if med is not None else "-"}
                final_output["index_history"][b_key] = df_to_history_array(df_2020)
                found = True
            else:
                print("FAILED")
            time.sleep(1)

        if not found:
            print(f" -> WARNING: Could not establish pre-2020 proxy for {b_key}")

    print("\n3. Synthesizing Tier-3 Blends...")
    # Synthetic Large Midcap 250 (50% Nifty 50 / 50% Nifty Midcap 150)
    if "NIFTY 50" in index_dataframes and "NIFTY MIDCAP 150" in index_dataframes:
        syn_lm = build_synthetic_blend(index_dataframes["NIFTY 50"], index_dataframes["NIFTY MIDCAP 150"], 0.50)
        med = calc_3y_median(syn_lm)
        final_output["indices"]["SYNTHETIC_LARGE_MIDCAP"] = {"rolling_3Y": med if med is not None else "-"}
        final_output["index_history"]["SYNTHETIC_LARGE_MIDCAP"] = df_to_history_array(syn_lm)
        discovered_proxy_names["SYNTHETIC_LARGE_MIDCAP"] = "50% NIFTY 50 + 50% NIFTY MIDCAP 150 (Since 2020-01-01)"
        print(" -> Created SYNTHETIC_LARGE_MIDCAP (50% Nifty 50 / 50% Nifty Midcap 150)")

    # Synthetic Arbitrage (Liquid curve + 0.40% annual spread)
    if "NIFTY LIQUID INDEX" in index_dataframes:
        syn_arb = build_synthetic_blend(
            index_dataframes["NIFTY LIQUID INDEX"], index_dataframes["NIFTY LIQUID INDEX"], 1.0, annual_spread=0.004
        )
        med = calc_3y_median(syn_arb)
        final_output["indices"]["SYNTHETIC_ARBITRAGE"] = {"rolling_3Y": med if med is not None else "-"}
        final_output["index_history"]["SYNTHETIC_ARBITRAGE"] = df_to_history_array(syn_arb)
        discovered_proxy_names["SYNTHETIC_ARBITRAGE"] = "NIFTY LIQUID + 0.40% Spread (Since 2020-01-01)"
        print(" -> Created SYNTHETIC_ARBITRAGE (Liquid + 0.40% p.a. spread)")

    # Synthetic Hybrid Blends
    if "NIFTY 50" in index_dataframes and "NIFTY LIQUID INDEX" in index_dataframes:
        for s_key, eq_weight in SYNTHETIC_HYBRID_BLENDS.items():
            syn_df = build_synthetic_blend(index_dataframes["NIFTY 50"], index_dataframes["NIFTY LIQUID INDEX"], eq_weight)
            med = calc_3y_median(syn_df)
            final_output["indices"][s_key] = {"rolling_3Y": med if med is not None else "-"}
            final_output["index_history"][s_key] = df_to_history_array(syn_df)
            discovered_proxy_names[s_key] = f"{int(eq_weight*100)}% NIFTY 50 + {int((1-eq_weight)*100)}% LIQUID (Since 2020-01-01)"
            print(f" -> Created {s_key} ({int(eq_weight*100)}% Equity / {int((1-eq_weight)*100)}% Debt)")

    print("\n4. STARTING MARKET PEER GROUP ANALYSIS (1s Delay + Dead Letter Queue)")
    dead_letter_queue = []

    for category, funds_to_process in sorted(categorized_funds.items()):
        if category == "Sectoral/Thematic" or len(funds_to_process) < 3:
            continue

        proxy_key = CATEGORY_TO_BENCHMARK.get(category, "NIFTY 500")
        proxy_desc = discovered_proxy_names.get(proxy_key, proxy_key)
        print(f"\n--- PROCESSING CATEGORY: {category} ({len(funds_to_process)} Funds) [Proxy: {proxy_desc}] ---")

        successful_returns = []
        for idx, f in enumerate(funds_to_process, 1):
            print(f"[{idx}/{len(funds_to_process)}] {f['name']}...", end=" ", flush=True)
            df = fetch_nav_robust(f["code"], session)

            if df is not None:
                med_3y = calc_3y_median(df, category=category)
                if med_3y is not None and np.isfinite(med_3y):
                    successful_returns.append({"name": f["name"], "return_3y": med_3y})
                    final_output["fund_medians"][f["code"]] = med_3y
                    print(f"Data OK ({med_3y}%)")
                else:
                    print("Skipped (Insufficient History / Outlier)")
            else:
                print("FAILED -> Added to Dead Letter Queue")
                dead_letter_queue.append((category, f))
            time.sleep(1)

        if successful_returns:
            successful_returns.sort(key=lambda x: x["return_3y"], reverse=True)
            just_returns = [x["return_3y"] for x in successful_returns if np.isfinite(x["return_3y"])]
            if just_returns:
                final_output["peer_groups"][category] = {
                    "q1": round(float(np.percentile(just_returns, 75)), 2),
                    "q2": round(float(np.percentile(just_returns, 50)), 2),
                    "q3": round(float(np.percentile(just_returns, 25)), 2),
                    "top_3": [f"{f['name']} ({f['return_3y']}%)" for f in successful_returns[:3]],
                }

    if dead_letter_queue:
        print(f"\n5. PROCESSING DEAD LETTER QUEUE ({len(dead_letter_queue)} Funds)")
        time.sleep(10)
        for cat, f in dead_letter_queue:
            print(f" -> Retrying [{cat}] {f['name']}...", end=" ", flush=True)
            df = fetch_nav_robust(f["code"], session)
            if df is not None:
                med_3y = calc_3y_median(df, category=cat)
                if med_3y is not None and np.isfinite(med_3y):
                    final_output["fund_medians"][f["code"]] = med_3y
                    print(f"SUCCESS ({med_3y}%)")
                else:
                    print("Skipped (Insufficient History / Outlier)")
            else:
                print("PERMANENT FAILURE")
            time.sleep(2)

    # allow_nan=False guarantees strict RFC-8259 JSON compatibility for browser res.json()
    with open("ranks.json", "w") as f:
        json.dump(final_output, f, indent=4, allow_nan=False)

    print("\n==================================================")
    print("Done! Validated, human-readable ranks.json generated.")


if __name__ == "__main__":
    main()
