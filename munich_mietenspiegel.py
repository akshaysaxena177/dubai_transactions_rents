"""
Munich Mietenspiegel 2023 – Rent Control Maximum Calculator
============================================================

Calculates 'rent_control_psm_max' (maximum permissible rent per sqm/month)
for residential listings based on the Munich Mietenspiegel 2023 methodology.

The Munich Mietenspiegel uses a semiparametric regression model published by
the City of Munich (Landeshauptstadt Muenchen) in cooperation with LMU Munich.
The official average Nettokaltmiete is EUR 14.58/sqm (2023).

METHODOLOGY SUMMARY (6-step official process, simplified to 4 available inputs):
  Step 1: Determine base rent (Grundpreis) from Table 2 using Baujahr x Wohnflaeche
  Step 2: Apply location surcharge/deduction (Wohnlage) from Table 3
  Step 3: The sum = ortsuebliche Vergleichsmiete (local comparative rent)
  Step 4: Apply Mietpreisbremse cap = comparative rent + 10% (§556d BGB)

IMPORTANT NOTES:
  - The official Grundpreistabelle (Table 2) and Zu-/Abschlaege (Table 3) are
    copyrighted by the City of Munich. The values below are APPROXIMATIONS
    derived from publicly available summary statistics, percentage changes
    between Mietspiegel editions, and the known overall average of EUR 14.58/sqm.
  - The full official model uses ~20 input parameters (heating type, bathroom
    quality, kitchen, flooring, building type, etc.). This simplified version
    uses only the 4 available data points. Results will therefore represent
    a structural estimate, not an exact official calculation.
  - For production use, replace the approximate tables with official values
    from the Mietspiegel brochure or integrate with the official online
    calculator at https://2023.mietspiegel-muenchen.de/
  - The Mietspiegel is valid for apartments between 20-160 sqm. Apartments
    outside this range are flagged but still estimated.

Inputs per listing:
  - geocode_latitude   (float)
  - geocode_longitude  (float)
  - building_construction_year (int)
  - unit_area_livable  (float, in sqm)

Output:
  - rent_control_psm_max (float, EUR/sqm/month) - Mietpreisbremse maximum

Sources:
  - https://2023.mietspiegel-muenchen.de/
  - https://stadt.muenchen.de/infos/mietspiegel.html
  - https://www.kantar.com/de/inspiration/society/mietspiegel-muenchen-2023
"""

import math
import random
import csv
import io

# Try pandas/numpy for DataFrame-based usage; fall back to dict-based for demo
try:
    import pandas as pd
    import numpy as np
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False


# =============================================================================
# 1. APPROXIMATE GRUNDPREIS TABLE (Table 2)
# =============================================================================
# Base rent in EUR/sqm by building_year_category x area_category
#
# These are approximations calibrated to:
#   - Overall weighted average of EUR 14.58/sqm
#   - Known pattern: newer buildings > older buildings
#   - Known pattern: smaller units > larger units (per sqm)
#   - 2023->2025 percentage increases by cell (publicly available)

GRUNDPREIS_TABLE = {
    ("bis_1948",   "20-60"):  12.80,
    ("bis_1948",   "61-80"):  11.90,
    ("bis_1948",   "81-160"): 11.20,

    ("1949-1966",  "20-60"):  12.50,
    ("1949-1966",  "61-80"):  11.60,
    ("1949-1966",  "81-160"): 10.80,

    ("1967-1977",  "20-60"):  13.10,
    ("1967-1977",  "61-80"):  12.30,
    ("1967-1977",  "81-160"): 11.50,

    ("1978-1991",  "20-60"):  14.00,
    ("1978-1991",  "61-80"):  13.20,
    ("1978-1991",  "81-160"): 12.50,

    ("1992-1998",  "20-60"):  14.80,
    ("1992-1998",  "61-80"):  14.00,
    ("1992-1998",  "81-160"): 13.30,

    ("1999-2006",  "20-60"):  15.50,
    ("1999-2006",  "61-80"):  14.80,
    ("1999-2006",  "81-160"): 14.10,

    ("2007-2018",  "20-60"):  16.80,
    ("2007-2018",  "61-80"):  15.90,
    ("2007-2018",  "81-160"): 15.20,

    ("2019-2023",  "20-60"):  18.50,
    ("2019-2023",  "61-80"):  17.60,
    ("2019-2023",  "81-160"): 16.80,
}


# =============================================================================
# 2. WOHNLAGE (Residential Location) SURCHARGES / DEDUCTIONS (from Table 3)
# =============================================================================
# The Munich Mietenspiegel classifies locations into categories based on
# land values (Bodenrichtwerte), infrastructure, green spaces, noise, etc.

WOHNLAGE_SURCHARGES = {
    "beste":              +2.50,   # Best locations (Altstadt, Lehel, Bogenhausen prime)
    "gute":               +1.20,   # Good locations (Schwabing, Haidhausen, Sendling)
    "durchschnittliche":   0.00,   # Average (reference category)
    "einfache":           -1.00,   # Simple locations (Hasenbergl, Neuperlach outer)
}

# Munich city center reference point (Marienplatz)
MUNICH_CENTER_LAT = 48.1371
MUNICH_CENTER_LON = 11.5754

# Munich city bounding box (approximate)
MUNICH_BBOX = {
    "lat_min": 48.0616,
    "lat_max": 48.2482,
    "lon_min": 11.3607,
    "lon_max": 11.7230,
}

# Known premium neighborhoods (approximate center coordinates + radius in km)
PREMIUM_ZONES = [
    (48.1371, 11.5754, 1.5, "beste"),       # Altstadt-Lehel
    (48.1551, 11.5857, 1.0, "beste"),       # Maxvorstadt / Uni area
    (48.1622, 11.5862, 1.2, "gute"),        # Schwabing-West
    (48.1500, 11.6050, 1.0, "gute"),        # Haidhausen / Au
    (48.1480, 11.5550, 1.0, "gute"),        # Sendling / Westend
    (48.1700, 11.6050, 1.0, "gute"),        # Bogenhausen
    (48.1230, 11.5600, 1.0, "gute"),        # Solln / Thalkirchen
]

# Known simpler neighborhoods (outer ring)
SIMPLE_ZONES = [
    (48.2100, 11.5600, 1.5, "einfache"),    # Hasenbergl / Feldmoching
    (48.0900, 11.6300, 1.5, "einfache"),    # Neuperlach outer
    (48.1400, 11.7000, 1.5, "einfache"),    # Trudering outer / Riem
]


# =============================================================================
# 3. HELPER FUNCTIONS
# =============================================================================

def _haversine_km(lat1, lon1, lat2, lon2):
    """Calculate distance between two points in km using Haversine formula."""
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2 +
         math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) *
         math.sin(dlon / 2) ** 2)
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def classify_baujahr(year):
    """Map construction year to Mietenspiegel building age category."""
    if year is None:
        return None
    year = int(year)
    if year <= 1948:
        return "bis_1948"
    elif year <= 1966:
        return "1949-1966"
    elif year <= 1977:
        return "1967-1977"
    elif year <= 1991:
        return "1978-1991"
    elif year <= 1998:
        return "1992-1998"
    elif year <= 2006:
        return "1999-2006"
    elif year <= 2018:
        return "2007-2018"
    else:
        return "2019-2023"


def classify_area(sqm):
    """Map living area to Mietenspiegel area category."""
    if sqm is None:
        return None
    sqm = float(sqm)
    if sqm < 20:
        return "20-60"   # Below range, use smallest category
    elif sqm <= 60:
        return "20-60"
    elif sqm <= 80:
        return "61-80"
    else:
        return "81-160"


def classify_wohnlage(lat, lon):
    """
    Approximate the Wohnlage (residential location quality) from coordinates.

    The official Wohnlagenkarte uses a detailed map. This approximation uses:
    1. Check against known premium/simple neighborhood zones
    2. Fall back to distance-from-center heuristic
    """
    if lat is None or lon is None:
        return "durchschnittliche"

    # Check if within Munich city limits (approximate)
    if not (MUNICH_BBOX["lat_min"] <= lat <= MUNICH_BBOX["lat_max"] and
            MUNICH_BBOX["lon_min"] <= lon <= MUNICH_BBOX["lon_max"]):
        return None  # Outside Munich - Mietenspiegel not applicable

    # Check premium zones first
    for zone_lat, zone_lon, radius_km, wohnlage in PREMIUM_ZONES:
        if _haversine_km(lat, lon, zone_lat, zone_lon) <= radius_km:
            return wohnlage

    # Check simple zones
    for zone_lat, zone_lon, radius_km, wohnlage in SIMPLE_ZONES:
        if _haversine_km(lat, lon, zone_lat, zone_lon) <= radius_km:
            return wohnlage

    # Distance-based fallback
    dist_km = _haversine_km(lat, lon, MUNICH_CENTER_LAT, MUNICH_CENTER_LON)
    if dist_km <= 3.0:
        return "gute"
    elif dist_km <= 7.0:
        return "durchschnittliche"
    else:
        return "einfache"


def get_grundpreis(baujahr_cat, area_cat):
    """Look up base rent from the Grundpreis table."""
    if baujahr_cat is None or area_cat is None:
        return None
    return GRUNDPREIS_TABLE.get((baujahr_cat, area_cat))


def compute_rent_control_max(lat, lon, construction_year, area_sqm):
    """
    Compute the Mietpreisbremse maximum rent for a single listing.

    Returns a dict with all intermediate and final values.
    """
    baujahr_cat = classify_baujahr(construction_year)
    area_cat = classify_area(area_sqm)
    wohnlage = classify_wohnlage(lat, lon)

    grundpreis = get_grundpreis(baujahr_cat, area_cat)
    surcharge = WOHNLAGE_SURCHARGES.get(wohnlage) if wohnlage else None

    if grundpreis is not None and surcharge is not None:
        comparative_rent = grundpreis + surcharge
        rent_control_max = round(comparative_rent * 1.10, 2)
    else:
        comparative_rent = None
        rent_control_max = None

    applicable = (
        area_sqm is not None
        and 20 <= float(area_sqm) <= 160
        and wohnlage is not None
        and grundpreis is not None
    )

    return {
        "baujahr_category": baujahr_cat,
        "area_category": area_cat,
        "wohnlage": wohnlage,
        "grundpreis_psm": grundpreis,
        "wohnlage_surcharge": surcharge,
        "comparative_rent_psm": comparative_rent,
        "rent_control_psm_max": rent_control_max,
        "mietspiegel_applicable": applicable,
    }


# =============================================================================
# 4. PANDAS-BASED BATCH FUNCTION (for use with your database)
# =============================================================================

def calculate_mietenspiegel_max(df, gemeinde="munich"):
    """
    Calculate rent_control_psm_max for each listing in a DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain columns:
          - geocode_latitude (float)
          - geocode_longitude (float)
          - building_construction_year (int)
          - unit_area_livable (float, sqm)
    gemeinde : str
        Municipality name. Currently only 'munich' is supported.

    Returns
    -------
    pd.DataFrame
        Original dataframe with added columns:
          - baujahr_category, area_category, wohnlage
          - grundpreis_psm, wohnlage_surcharge
          - comparative_rent_psm, rent_control_psm_max
          - mietspiegel_applicable
    """
    if not HAS_PANDAS:
        raise ImportError("pandas is required for DataFrame-based calculation. "
                          "Use compute_rent_control_max() for single-record calculation.")

    if gemeinde.lower() != "munich":
        raise NotImplementedError(
            f"Gemeinde '{gemeinde}' is not yet supported. "
            "Currently only 'munich' is implemented."
        )

    result = df.copy()

    result["baujahr_category"] = result["building_construction_year"].apply(classify_baujahr)
    result["area_category"] = result["unit_area_livable"].apply(classify_area)
    result["wohnlage"] = result.apply(
        lambda row: classify_wohnlage(row["geocode_latitude"], row["geocode_longitude"]),
        axis=1,
    )
    result["grundpreis_psm"] = result.apply(
        lambda row: get_grundpreis(row["baujahr_category"], row["area_category"]),
        axis=1,
    )
    result["wohnlage_surcharge"] = result["wohnlage"].map(WOHNLAGE_SURCHARGES)
    result["comparative_rent_psm"] = result["grundpreis_psm"] + result["wohnlage_surcharge"]
    result["rent_control_psm_max"] = (result["comparative_rent_psm"] * 1.10).round(2)
    result["mietspiegel_applicable"] = (
        result["unit_area_livable"].between(20, 160)
        & result["wohnlage"].notna()
        & result["grundpreis_psm"].notna()
    )

    return result


# =============================================================================
# 5. DEMO: Run on pseudo data (stdlib only - no pandas needed)
# =============================================================================
if __name__ == "__main__":

    random.seed(42)
    n = 20

    # Generate pseudo listing data across Munich
    construction_years = [1920, 1935, 1955, 1968, 1975, 1985, 1995, 2002, 2010, 2015, 2020, 2022]
    areas = [28.0, 35.0, 45.0, 55.0, 65.0, 72.0, 78.0, 85.0, 95.0, 110.0, 130.0, 150.0]

    listings = []
    for i in range(1, n + 1):
        listings.append({
            "listing_id": i,
            "geocode_latitude": round(random.uniform(48.08, 48.22), 6),
            "geocode_longitude": round(random.uniform(11.40, 11.70), 6),
            "building_construction_year": random.choice(construction_years),
            "unit_area_livable": random.choice(areas),
        })

    # Compute rent control max for each listing
    results = []
    for listing in listings:
        calc = compute_rent_control_max(
            lat=listing["geocode_latitude"],
            lon=listing["geocode_longitude"],
            construction_year=listing["building_construction_year"],
            area_sqm=listing["unit_area_livable"],
        )
        row = {**listing, **calc}
        results.append(row)

    # Print results
    print("=" * 130)
    print("MUNICH MIETENSPIEGEL 2023 - Rent Control Maximum Calculation (Pseudo Data)")
    print("=" * 130)
    print()

    # Header
    header_fmt = (
        "{:>3s}  {:>6s}  {:>7s}  {:>6s}  {:>9s}  {:>14s}  {:>8s}  "
        "{:>20s}  {:>10s}  {:>9s}  {:>15s}  {:>10s}"
    )
    row_fmt = (
        "{:>3d}  {:>6.4f}  {:>7.4f}  {:>6d}  {:>9.1f}  {:>14s}  {:>8s}  "
        "{:>20s}  {:>10s}  {:>9s}  {:>15s}  {:>10s}"
    )

    print(header_fmt.format(
        "ID", "Lat", "Lon", "BauJ", "Area_sqm", "Baujahr_Cat",
        "Area_Cat", "Wohnlage", "Grundpr.", "Surcharge",
        "Comp.Rent", "MAX_PSM"
    ))
    print("-" * 130)

    applicable_results = []
    for r in results:
        gp = f"{r['grundpreis_psm']:.2f}" if r["grundpreis_psm"] else "N/A"
        sc = f"{r['wohnlage_surcharge']:.2f}" if r["wohnlage_surcharge"] is not None else "N/A"
        cr = f"{r['comparative_rent_psm']:.2f}" if r["comparative_rent_psm"] else "N/A"
        mx = f"{r['rent_control_psm_max']:.2f}" if r["rent_control_psm_max"] else "N/A"

        print(row_fmt.format(
            r["listing_id"],
            r["geocode_latitude"],
            r["geocode_longitude"],
            r["building_construction_year"],
            r["unit_area_livable"],
            r["baujahr_category"] or "N/A",
            r["area_category"] or "N/A",
            r["wohnlage"] or "OUTSIDE",
            gp, sc, cr, mx,
        ))

        if r["mietspiegel_applicable"]:
            applicable_results.append(r)

    # Summary statistics
    print()
    print("-" * 130)
    print("SUMMARY STATISTICS")
    print("-" * 130)
    print(f"  Total listings:          {len(results)}")
    print(f"  Mietspiegel applicable:  {len(applicable_results)}")

    if applicable_results:
        max_vals = [r["rent_control_psm_max"] for r in applicable_results]
        comp_vals = [r["comparative_rent_psm"] for r in applicable_results]
        avg_comp = sum(comp_vals) / len(comp_vals)
        avg_max = sum(max_vals) / len(max_vals)
        min_max = min(max_vals)
        max_max = max(max_vals)

        print(f"  Avg comparative rent:    EUR {avg_comp:.2f}/sqm")
        print(f"  Avg rent_control_max:    EUR {avg_max:.2f}/sqm")
        print(f"  Min rent_control_max:    EUR {min_max:.2f}/sqm")
        print(f"  Max rent_control_max:    EUR {max_max:.2f}/sqm")
        print()

        # By Wohnlage
        print("  By Wohnlage:")
        lage_groups = {}
        for r in applicable_results:
            lage = r["wohnlage"]
            lage_groups.setdefault(lage, []).append(r["rent_control_psm_max"])
        for lage in sorted(lage_groups):
            vals = lage_groups[lage]
            print(f"    {lage:25s}  n={len(vals):3d}  "
                  f"avg_max=EUR {sum(vals)/len(vals):.2f}/sqm")

        # By Baujahr
        print()
        print("  By Baujahr:")
        bj_groups = {}
        for r in applicable_results:
            cat = r["baujahr_category"]
            bj_groups.setdefault(cat, []).append(r["rent_control_psm_max"])
        for cat in sorted(bj_groups):
            vals = bj_groups[cat]
            print(f"    {cat:15s}  n={len(vals):3d}  "
                  f"avg_max=EUR {sum(vals)/len(vals):.2f}/sqm")

    # Export to CSV
    output_file = "mietenspiegel_results.csv"
    fieldnames = [
        "listing_id", "geocode_latitude", "geocode_longitude",
        "building_construction_year", "unit_area_livable",
        "baujahr_category", "area_category", "wohnlage",
        "grundpreis_psm", "wohnlage_surcharge",
        "comparative_rent_psm", "rent_control_psm_max",
        "mietspiegel_applicable",
    ]
    with open(output_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    print(f"\n  Results exported to: {output_file}")
