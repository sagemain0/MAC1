"""
Generates Philippine_Housing_Dataset.xlsx  (BSCS-_GROUP12, Machine Learning 1).

!!  THE DATA ARE SYNTHETIC.  !!
No real listing, sale, or appraisal is contained in the workbook. Location names,
regions, and island groups are real Philippine places, but every price is produced by the
transparent pricing rule below, using ILLUSTRATIVE location factors chosen by the authors.
They are NOT measured market statistics. Results therefore describe how well ML models
recover a known, noisy pricing rule - not the real Philippine housing market.

Run:  python generate_synthetic_dataset.py
"""
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

SEED = 12
N_BASE = 2000
rng = np.random.default_rng(SEED)

# Location, Region, Island group, urbanization class, illustrative location factor (author-assumed)
LOCS = [
 ("Makati City","NCR","Luzon","Metro Core",1.60),("Taguig City","NCR","Luzon","Metro Core",1.50),
 ("Quezon City","NCR","Luzon","Metro Core",1.10),("Manila","NCR","Luzon","Metro Core",1.05),
 ("Pasig City","NCR","Luzon","Metro Core",1.20),("Mandaluyong City","NCR","Luzon","Metro Core",1.25),
 ("Paranaque City","NCR","Luzon","Metro Core",1.00),("Las Pinas City","NCR","Luzon","Metro Core",0.85),
 ("Caloocan City","NCR","Luzon","Metro Core",0.75),
 ("Antipolo City","Region IV-A (CALABARZON)","Luzon","Urban",0.70),("Bacoor City","Region IV-A (CALABARZON)","Luzon","Urban",0.65),
 ("Dasmarinas City","Region IV-A (CALABARZON)","Luzon","Urban",0.60),("Imus City","Region IV-A (CALABARZON)","Luzon","Urban",0.62),
 ("Santa Rosa City","Region IV-A (CALABARZON)","Luzon","Urban",0.72),("Calamba City","Region IV-A (CALABARZON)","Luzon","Urban",0.62),
 ("Lipa City","Region IV-A (CALABARZON)","Luzon","Provincial",0.55),("Batangas City","Region IV-A (CALABARZON)","Luzon","Provincial",0.52),
 ("San Fernando City (Pampanga)","Region III (Central Luzon)","Luzon","Provincial",0.58),("Angeles City","Region III (Central Luzon)","Luzon","Urban",0.60),
 ("Tarlac City","Region III (Central Luzon)","Luzon","Provincial",0.42),("Baguio City","CAR","Luzon","Urban",0.68),
 ("Naga City","Region V (Bicol)","Luzon","Provincial",0.45),
 ("Cebu City","Region VII (Central Visayas)","Visayas","Metro Core",0.85),("Mandaue City","Region VII (Central Visayas)","Visayas","Urban",0.72),
 ("Lapu-Lapu City","Region VII (Central Visayas)","Visayas","Urban",0.70),("Iloilo City","Region VI (Western Visayas)","Visayas","Urban",0.62),
 ("Bacolod City","Region VI (Western Visayas)","Visayas","Urban",0.58),("Tacloban City","Region VIII (Eastern Visayas)","Visayas","Provincial",0.40),
 ("Davao City","Region XI (Davao)","Mindanao","Metro Core",0.78),("Cagayan de Oro City","Region X (Northern Mindanao)","Mindanao","Urban",0.58),
 ("General Santos City","Region XII (SOCCSKSARGEN)","Mindanao","Provincial",0.45),("Zamboanga City","Region IX (Zamboanga Peninsula)","Mindanao","Provincial",0.42),
]
ref = pd.DataFrame(LOCS, columns=["Location","Region","Island_Group","Urbanization","Assumed_Location_Factor"])
# sampling weights: bigger / more active markets appear more often
w = ref["Assumed_Location_Factor"].values ** 0.5 * np.where(ref["Urbanization"]=="Metro Core",1.5,1.0)
w = w / w.sum()

TYPES = ["House and Lot","Townhouse","Condominium","Duplex"]
TYPE_P = [0.38,0.20,0.32,0.10]
COND_MULT = {"New":1.10,"Good":1.00,"Average":0.92,"Needs Repair":0.78}
FURN_ADD = {"Unfurnished":0,"Semi-Furnished":0.03,"Fully Furnished":0.07}
FLOOD_MULT = {"Low":1.00,"Moderate":0.95,"High":0.86}

rows = []
for i in range(N_BASE):
    li = rng.choice(len(ref), p=w); L = ref.iloc[li]; f = L.Assumed_Location_Factor
    t = rng.choice(TYPES, p=TYPE_P)
    if t == "Condominium":
        floor = float(np.clip(rng.lognormal(np.log(42), 0.45), 18, 180)); lot = 0.0; floors = 1
    elif t == "Townhouse":
        floor = float(np.clip(rng.lognormal(np.log(95), 0.30), 45, 260)); lot = float(np.clip(floor*rng.uniform(0.6,1.1), 40, 220)); floors = int(rng.choice([2,3],p=[.7,.3]))
    elif t == "Duplex":
        floor = float(np.clip(rng.lognormal(np.log(110), 0.30), 60, 300)); lot = float(np.clip(floor*rng.uniform(0.9,1.6), 80, 350)); floors = int(rng.choice([1,2,3],p=[.2,.65,.15]))
    else:
        floor = float(np.clip(rng.lognormal(np.log(120), 0.40), 50, 550)); lot = float(np.clip(floor*rng.uniform(0.9,2.6), 80, 900)); floors = int(rng.choice([1,2,3],p=[.3,.55,.15]))
    floor, lot = round(floor), round(lot)
    beds = int(np.clip(round(floor/rng.uniform(22,38)), 1 if t=="Condominium" else 2, 7))
    baths = int(np.clip(round(beds*rng.uniform(0.55,1.0)), 1, 7))
    parking = 0 if t=="Condominium" and rng.random()<0.45 else int(rng.choice([0,1,2,3,4],p=[.05,.40,.35,.15,.05]) if t!="Condominium" else rng.choice([1,2],p=[.85,.15]))
    age = int(np.clip(rng.gamma(2.0, 6.0), 0, 45))
    cond = str(rng.choice(list(COND_MULT), p=([.5,.3,.15,.05] if age<5 else [.05,.4,.4,.15] if age<20 else [.0,.2,.5,.3])))
    gated = "Yes" if rng.random() < (0.35 + 0.35*min(f/1.6,1)) else "No"
    furn = str(rng.choice(list(FURN_ADD), p=[.5,.3,.2] if t!="Condominium" else [.3,.35,.35]))
    flood = str(rng.choice(list(FLOOD_MULT), p=[.55,.30,.15]))
    cbd = float(np.clip(rng.gamma(2.2, 3.2 if L.Urbanization!="Provincial" else 2.2), 0.3, 40)); cbd = round(cbd,1)
    transit = float(np.clip(rng.gamma(1.8, 1.6) * (0.6 if t=="Condominium" else 1.0), 0.1, 15)); transit = round(transit,1)
    # ---- pricing rule (synthetic) ----
    if t == "Condominium":
        base = floor * 160000 * f * (1 + 0.012*min(floors,1))
        base *= (1 + 0.04*min(parking,2))
    else:
        build_rate = 32000 * (0.6 + 0.4*f) * (1.0 if t!="Duplex" else 0.95) * (0.92 if t=="Townhouse" else 1.0)
        base = floor * build_rate * (1 + 0.04*(floors-1)) + lot * 35000 * f**1.7 + parking*90000
    base *= max(0.45, 1 - 0.011*age) * COND_MULT[cond] * FLOOD_MULT[flood]
    base *= (1 + FURN_ADD[furn]) * (1.06 if gated=="Yes" else 1.0) * (1 + 0.06*np.exp(-cbd/6)) * (1 + 0.05*np.exp(-transit/1.5))
    price = base * rng.lognormal(0, 0.13)
    rows.append(dict(Location=L.Location, Region=L.Region, Island_Group=L.Island_Group, Property_Type=t,
        Floor_Area_sqm=floor, Lot_Area_sqm=lot, Bedrooms=beds, Bathrooms=baths, Floors=floors, Parking_Slots=parking,
        Age_Years=age, Condition=cond, Gated_Community=gated, Furnishing=furn, Flood_Risk=flood,
        Dist_to_CBD_km=cbd, Dist_to_Transit_km=transit, Price_PHP=int(round(price,-4))))
df = pd.DataFrame(rows)
df.insert(0, "Listing_ID", [f"PH-{i:05d}" for i in range(1, len(df)+1)])
clean_truth = df.copy()

# ---------------- injected data-quality defects (documented, for the cleaning stage) -------------
log = {}
idx = rng.permutation(len(df))
# 1) messy location text
k = 40; sel = idx[:k]
df.loc[sel[:20],"Location"] = df.loc[sel[:20],"Location"].str.upper()
df.loc[sel[20:],"Location"] = " " + df.loc[sel[20:],"Location"].str.lower() + " "
log["Location text inconsistencies (case / stray spaces)"] = k
# 2) missing values
miss_spec = {"Age_Years":0.03,"Parking_Slots":0.025,"Condition":0.03,"Flood_Risk":0.035,"Dist_to_Transit_km":0.03}
for c,p in miss_spec.items():
    m = rng.random(len(df)) < p; df.loc[m,c] = np.nan; log[f"Missing {c}"] = int(m.sum())
# 3) implausible entries (data-entry error): condominium floor area x10
cond_idx = df.index[(df.Property_Type=="Condominium")]
bad = rng.choice(cond_idx, 8, replace=False)
df.loc[bad,"Floor_Area_sqm"] = df.loc[bad,"Floor_Area_sqm"]*10
log["Implausible condominium floor area (x10 entry error)"] = 8
# 4) exact duplicate rows
dups = df.sample(20, random_state=SEED); df = pd.concat([df, dups], ignore_index=True)
log["Exact duplicate rows appended"] = 20
df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
log["Total raw rows"] = len(df)

# ---------------- workbook ----------------
dictionary = pd.DataFrame([
 ("Listing_ID","ID","Synthetic record identifier (not a real listing).","Excluded from modeling"),
 ("Location","Categorical","City of the synthetic property (real city names).","Predictor"),
 ("Region","Categorical","Philippine administrative region of the city.","Predictor (redundant with Location; kept for EDA)"),
 ("Island_Group","Categorical","Luzon / Visayas / Mindanao.","Predictor"),
 ("Property_Type","Categorical","House and Lot, Townhouse, Condominium, Duplex.","Predictor"),
 ("Floor_Area_sqm","Numeric","Built floor area in square meters.","Predictor"),
 ("Lot_Area_sqm","Numeric","Lot area in square meters (0 for condominium units).","Predictor"),
 ("Bedrooms","Numeric","Number of bedrooms.","Predictor"),
 ("Bathrooms","Numeric","Number of bathrooms.","Predictor"),
 ("Floors","Numeric","Number of storeys (1 for condominium units).","Predictor"),
 ("Parking_Slots","Numeric","Number of parking slots.","Predictor"),
 ("Age_Years","Numeric","Age of the structure in years.","Predictor"),
 ("Condition","Categorical","New / Good / Average / Needs Repair.","Predictor"),
 ("Gated_Community","Categorical","Yes / No.","Predictor"),
 ("Furnishing","Categorical","Unfurnished / Semi-Furnished / Fully Furnished.","Predictor"),
 ("Flood_Risk","Categorical","Low / Moderate / High (synthetic label, not an official hazard map).","Predictor"),
 ("Dist_to_CBD_km","Numeric","Distance to the nearest central business district (km).","Predictor"),
 ("Dist_to_Transit_km","Numeric","Distance to the nearest mass-transit / major transport node (km).","Predictor"),
 ("Price_PHP","Numeric","Synthetic asking price in Philippine pesos (PHP).","TARGET"),
], columns=["Column","Type","Description","Role"])
quality = pd.DataFrame(list(log.items()), columns=["Injected defect / statistic","Count"])
notes = pd.DataFrame({"README":[
 "DATASET STATUS: SYNTHETIC (simulated). No real listing, sale, or appraisal is included.",
 "Generated by generate_synthetic_dataset.py (seed=12, base n=2000). Currency: Philippine peso (PHP).",
 "Location names/regions are real places; prices come from an explicit rule: area x rate (type, location) + lot value,",
 "multiplied by age, condition, flood-risk, furnishing, gated, CBD- and transit-proximity factors, and log-normal noise (sigma=0.13).",
 "Location factors (sheet Location_Reference) are ILLUSTRATIVE ASSUMPTIONS by the authors, not measured market statistics.",
 "Defects (messy text, missing values, impossible areas, duplicates) were injected on purpose to exercise cleaning (sheet Data_Quality_Log).",
 "Do NOT use this workbook to value real property or to draw conclusions about actual Philippine prices.",
 "Real-data alternative for future work: BSP Residential Property Price Index reports and licensed listing data (check terms of use).",
]})
out = "Philippine_Housing_Dataset.xlsx"
with pd.ExcelWriter(out, engine="openpyxl") as xw:
    df.to_excel(xw, "Housing_Data", index=False)       # first sheet => Orange reads it by default
    notes.to_excel(xw, "README_SYNTHETIC", index=False)
    dictionary.to_excel(xw, "Data_Dictionary", index=False)
    ref.to_excel(xw, "Location_Reference", index=False)
    quality.to_excel(xw, "Data_Quality_Log", index=False)
wb = load_workbook(out)
for ws in wb.worksheets:
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor="1F3864"); c.alignment = Alignment(wrap_text=True, vertical="center")
    ws.freeze_panes = "A2"
    for j, col in enumerate(ws.columns, 1):
        m = max(len(str(c.value)) if c.value is not None else 0 for c in list(col)[:200])
        ws.column_dimensions[get_column_letter(j)].width = min(max(10, m+2), 110 if ws.title=="README_SYNTHETIC" else 45)
ws = wb["Housing_Data"]
hdr = [c.value for c in ws[1]]; pc = hdr.index("Price_PHP")+1
for r in range(2, ws.max_row+1): ws.cell(r,pc).number_format = '"PHP" #,##0'
wb.save(out)
print(df.shape, log)
