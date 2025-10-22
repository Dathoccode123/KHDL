# =========================
# PHÂN TÍCH ĐỘNG ĐẤT (USGS)
# =========================
import os, re, random, textwrap
from datetime import datetime, timezone
import numpy as np, pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio; pio.renderers.default = "colab"  # hiển thị trực tiếp trong Colab
from IPython.display import display

import requests
import folium

# Thư mục output
OUT = "outputs"
os.makedirs(OUT, exist_ok=True)

USGS_URL = "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/2.5_month.geojson"

def fetch_usgs(url=USGS_URL, timeout=20):
    try:
        r = requests.get(url, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        print("Không thể gọi USGS (có thể offline). Dùng dữ liệu mô phỏng. Lý do:", e)
        return None

def mock_usgs(n=600, seed=42):
    random.seed(seed); np.random.seed(seed)
    features = []
    now_ms = int(datetime.now(tz=timezone.utc).timestamp() * 1000)
    places_pool = [
        "Northern California, CA","Southern California, CA","Alaska","Hawaii","Nevada","Utah","Oklahoma","Montana",
        "Japan","Chile","Turkey","Indonesia","Philippines","Taiwan","Papua New Guinea","Fiji","Greece","Italy","Iceland",
        "Mexico","New Zealand","Vanuatu","Peru","Argentina","Ecuador","Guatemala","Puerto Rico","Dominican Republic",
        "Afghanistan","Pakistan","India","China","Russia","Mongolia","Iran"
    ]
    for _ in range(n):
        dt_ms = now_ms - random.randint(0, 30*24*3600*1000)
        reg = random.choice(["Americas","Europe/Africa","Asia/Oceania"])
        if reg == "Americas":
            lon = np.random.uniform(-120, -60); lat = np.random.uniform(-60, 60)
        elif reg == "Europe/Africa":
            lon = np.random.uniform(-20, 50); lat = np.random.uniform(-35, 65)
        else:
            lon = np.random.uniform(60, 180); lat = np.random.uniform(-50, 65)
        depth = max(0, np.random.exponential(scale=50))
        mag = max(2.5, np.random.normal(4.5, 0.7) + np.random.exponential(0.4) * (random.random()<0.15))
        place = random.choice(places_pool)
        props = {
            "mag": round(float(mag),2), "place": place, "time": dt_ms,
            "rms": float(abs(np.random.normal(1.2, 0.5))),
            "gap": float(abs(np.random.normal(120, 40))),
            "dmin": float(abs(np.random.normal(0.1, 0.05))),
            "nst": int(max(0, np.random.normal(20, 10))),
            "sig": int(abs(np.random.normal(300, 120))),
            "type": "earthquake", "tsunami": int(random.random()<0.03)
        }
        feature = {"type":"Feature","properties":props,
                   "geometry":{"type":"Point","coordinates":[float(lon),float(lat),float(depth)]}}
        features.append(feature)
    return {"type":"FeatureCollection","features":features}

def geojson_to_df(geojson):
    rows=[]
    for f in geojson.get("features", []):
        props=f.get("properties",{}) or {}
        coords=(f.get("geometry",{}).get("coordinates") or [None,None,None])[:3]
        rows.append({
            "mag":props.get("mag"), "place":props.get("place"), "time_ms":props.get("time"),
            "rms":props.get("rms"), "gap":props.get("gap"), "dmin":props.get("dmin"),
            "nst":props.get("nst"), "sig":props.get("sig"), "type":props.get("type"),
            "tsunami":props.get("tsunami"), "lon":coords[0], "lat":coords[1], "depth_km":coords[2]
        })
    return pd.DataFrame(rows)

# 1) DỮ LIỆU
raw = fetch_usgs()
if raw is None:
    raw = mock_usgs()

df = geojson_to_df(raw)

# ép kiểu số
num_cols = ["mag","rms","gap","dmin","nst","sig","lon","lat","depth_km","tsunami"]
for c in num_cols: df[c] = pd.to_numeric(df[c], errors="coerce")

# thời gian (UTC -> Asia/Bangkok)
df["time"] = pd.to_datetime(df["time_ms"], unit="ms", utc=True, errors="coerce")
df["time_local"] = df["time"].dt.tz_convert("Asia/Bangkok")
df["date"] = df["time_local"].dt.date
df["hour"] = df["time_local"].dt.hour
df["weekday"] = df["time_local"].dt.day_name()

# xử lý thiếu
df = df[df["mag"].notna() & (df["mag"]>=0)]
df.loc[df["depth_km"]<0, "depth_km"] = np.nan
df["depth_km"] = df["depth_km"].fillna(df["depth_km"].median())
for c in ["rms","gap","dmin","nst","sig"]:
    if df[c].isna().any(): df[c] = df[c].fillna(df[c].median())

# đặc trưng mới
df["mag_bin"] = pd.cut(df["mag"], bins=[0,3,4,5,6,10],
                       labels=["<3","3-4","4-5","5-6","≥6"], include_lowest=True)
df["is_shallow"] = (df["depth_km"]<70).astype(int)
df["log_energy_J"] = 1.5*df["mag"] + 4.8

def region3(lon):
    if lon is None or pd.isna(lon): return "Unknown"
    lon=float(lon)
    if -170<=lon<-30: return "Americas"
    if -30<=lon<60:   return "Europe/Africa"
    return "Asia/Oceania"
df["region3"] = df["lon"].map(region3)
df["place_clean"] = df["place"].fillna("").str.replace(r"[^A-Za-z\s,]"," ",regex=True).str.replace(r"\s+"," ",regex=True).str.strip()

# Lưu CSV sạch
csv_path = os.path.join(OUT, "earthquakes_clean.csv")
df.to_csv(csv_path, index=False)
print("Saved:", csv_path)

# 2) BIỂU ĐỒ (≥3 tương tác bằng Plotly) — LƯU HTML + show trực tiếp
def save_fig(fig, name):
    path = os.path.join(OUT, f"{name}.html")
    fig.write_html(path, include_plotlyjs="cdn")
    print("Saved:", path)
    return fig

# Histogram
fig_hist = px.histogram(df, x="mag", nbins=30, title="Histogram độ lớn (magnitude)")
save_fig(fig_hist, "fig_histogram_magnitude")
fig_hist.show()

# Boxplot
fig_box = px.box(df, x="region3", y="mag", points="outliers", title="Boxplot độ lớn theo vùng (region3)")
save_fig(fig_box, "fig_box_region_magnitude")
fig_box.show()

# Violin
fig_violin = px.violin(df, x="mag_bin", y="mag", box=True, points="all", title="Violin plot theo nhóm magnitude (mag_bin)")
save_fig(fig_violin, "fig_violin_magbin")
fig_violin.show()

# Area chart theo ngày
ts = df.groupby("date", as_index=False).size().rename(columns={"size":"count"}).sort_values("date")
fig_area = px.area(ts, x="date", y="count", markers=True, title="Số vụ động đất theo ngày (Area chart)")
save_fig(fig_area, "fig_area_timeseries_daily_counts")
fig_area.show()

# Scatter + hồi quy (mag ~ depth_km)
x = df["depth_km"].astype(float).values
y = df["mag"].astype(float).values
m,b = np.polyfit(x,y,1)
fig_scatter = px.scatter(df, x="depth_km", y="mag", hover_data=["place","time_local"],
                         title="Scatter: Magnitude vs. Depth (kèm đường hồi quy)")
x_line = np.linspace(float(np.min(x)), float(np.max(x)), 120)
y_line = m*x_line + b
fig_scatter.add_trace(go.Scatter(x=x_line, y=y_line, mode="lines",
                                 name=f"OLS: mag = {m:.3f}*depth + {b:.3f}"))
save_fig(fig_scatter, "fig_scatter_regression_mag_vs_depth")
fig_scatter.show()

# Heatmap tương quan
corr_cols = ["mag","depth_km","rms","gap","dmin","nst","sig","is_shallow","log_energy_J","hour"]
corr = df[corr_cols].corr().round(2)
fig_heat = px.imshow(corr, text_auto=True, title="Heatmap tương quan (các biến số)")
save_fig(fig_heat, "fig_heatmap_correlation")
fig_heat.show()

# Treemap
df["count"] = 1
fig_tree = px.treemap(df, path=["region3","mag_bin"], values="count",
                      title="Treemap: Phân bổ số vụ theo vùng lớn và nhóm magnitude")
save_fig(fig_tree, "fig_treemap_region_magbin")
fig_tree.show()

# Bản đồ Folium (tương tác) + lưu HTML
if len(df) and df["lat"].notna().any() and df["lon"].notna().any():
    center_lat = float(df["lat"].mean()); center_lon = float(df["lon"].mean())
    m = folium.Map(location=[center_lat, center_lon], zoom_start=2, tiles="OpenStreetMap")
    for _, r in df.sample(min(300, len(df)), random_state=42).iterrows():  # giới hạn 300 điểm để file gọn
        tooltip = f"M{r.mag} • {r.place} • {pd.to_datetime(r.time).strftime('%Y-%m-%d %H:%M UTC')}"
        folium.CircleMarker(
            location=[float(r.lat), float(r.lon)],
            radius=max(2, min(8, (r.mag-2.5)*2.2)),
            popup=tooltip, tooltip=tooltip, fill=True
        ).add_to(m)
    map_path = os.path.join(OUT, "earthquakes_map.html")
    m.save(map_path); print("Saved:", map_path)
    display(m)  # hiển thị trực tiếp trong Colab

# WordCloud dạng bubble (Plotly)
tokens = []
for s in df["place_clean"].dropna().tolist():
    toks=[w for w in s.split() if len(w)>=3]
    tokens.extend(toks)
if not tokens:
    tokens=["earthquake"]*50 + ["california"]*30 + ["alaska"]*25 + ["japan"]*20 + ["indonesia"]*20

freq = pd.Series(tokens).value_counts().head(60).reset_index()
freq.columns=["word","count"]
freq = freq.sort_values("count", ascending=False).reset_index(drop=True)
cols=10
freq["grid_x"]=(freq.index%cols).astype(float)
freq["grid_y"]=(freq.index//cols).astype(float)
size_min,size_max=12,48
cmin,cmax=freq["count"].min(),freq["count"].max()
def scale(c): 
    return (size_min+size_max)/2 if cmax==cmin else size_min+(size_max-size_min)*(c-cmin)/(cmax-cmin)
freq["size"]=freq["count"].apply(scale)

fig_bubble = go.Figure()
fig_bubble.add_trace(go.Scatter(
    x=freq["grid_x"], y=freq["grid_y"],
    mode="text+markers",
    text=freq["word"],
    textfont={"size":freq["size"]},
    marker={"size":freq["size"]*0.8,"opacity":0.15},
    hovertext=freq["count"],
    hovertemplate="<b>%{text}</b><br>count=%{hovertext}<extra></extra>"
))
fig_bubble.update_yaxes(autorange="reversed", showticklabels=False)
fig_bubble.update_xaxes(showticklabels=False)
fig_bubble.update_layout(title="WordCloud (Bubble) từ địa danh 'place'")
save_fig(fig_bubble, "fig_wordcloud_bubble")
fig_bubble.show()

print("""
Checklist:
- [x] requests (API mở USGS) / fallback offline
- [x] Chuẩn hoá dtype, xử lý thiếu
- [x] Đặc trưng mới: mag_bin, is_shallow, log_energy_J, region3, hour, weekday
- [x] Histogram / Boxplot / Violin (Plotly)
- [x] Line/Area theo thời gian (Plotly)
- [x] Scatter + hồi quy (Plotly)
- [x] Heatmap tương quan (Plotly)
- [x] Treemap (Plotly)
- [x] Bản đồ Folium
- [x] WordCloud (Bubble) hoặc Network graph
- [x] ≥3 biểu đồ tương tác (hầu như tất cả)
""")
