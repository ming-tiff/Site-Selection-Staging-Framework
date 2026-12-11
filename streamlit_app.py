"""streamlit_app.py – interactive web map for the Pulau Tioman desalination siting framework (Stage 1, Stage 2, Stage 3).

Run:   streamlit run streamlit_app.py
Bundled data: put the app_data folder (from Tioman_Siting_WebApp.zip) next to this file. Without it, upload your layers in the sidebar.
Workflow in the sidebar:  1 Data  ->  2 Map content  ->  3 Layout  ->  4 Legend  ->  (Export tab in the main page)
"""
import io, json, os, base64, tempfile, zipfile
import numpy as np, pandas as pd, geopandas as gpd
import streamlit as st
import folium
from folium import plugins
from branca.element import MacroElement, Template
from streamlit_folium import st_folium
import plotly.graph_objects as go
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter
from shapely.geometry import box

st.set_page_config(page_title="Tioman desalination siting map", layout="wide")
st.markdown("<style>section[data-testid='stSidebar']{width:380px !important;min-width:380px}"
            ".block-container{padding-top:2.2rem}</style>", unsafe_allow_html=True)
# ================================================================== print map and overview map (matplotlib)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
ISLAND_FILL, ISLAND_EDGE, SEA = "#efe9dc", "#8c8c8c", "#ffffff"
VILLAGE = "#e31a1c"
CORNER = {"topleft": "UL", "topright": "UR", "bottomleft": "LL", "bottomright": "LR"}


# ------------------------------------------------------------------ small helpers
def dms(v, axis):
    d = int(abs(v)); m = (abs(v) - d) * 60
    return f"{d}°{m:04.1f}'{'E' if axis == 'x' else 'N'}"


def nice_step(span):
    for s in [0.001, 0.002, 0.0025, 0.005, 0.01, 0.02, 0.025, 0.05, 0.1, 0.2]:
        if span / s <= 5:
            return s
    return 0.5


def nice_km(width_deg, lat):
    """Largest round length not longer than about a quarter of the map width."""
    km = width_deg * 111.32 * np.cos(np.radians(lat)) / 4
    return max([v for v in [0.05, 0.1, 0.2, 0.25, 0.4, 0.5, 1, 2, 2.5, 4, 5, 10, 20] if v <= km] or [0.05])


def frame(ax, ext, label_size=7, inside=False):
    ax.set_xlim(ext[0], ext[2]); ax.set_ylim(ext[1], ext[3])
    ax.set_aspect(1 / np.cos(np.radians((ext[1] + ext[3]) / 2)))
    sx, sy = nice_step(ext[2] - ext[0]), nice_step(ext[3] - ext[1])
    xs = np.arange(np.ceil(ext[0] / sx) * sx, ext[2], sx); ys = np.arange(np.ceil(ext[1] / sy) * sy, ext[3], sy)
    ax.xaxis.set_major_locator(FixedLocator(xs)); ax.yaxis.set_major_locator(FixedLocator(ys))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: dms(v, "x")))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: dms(v, "y")))
    if inside:
        ax.tick_params(direction="in", length=2, pad=-9, labelsize=label_size, left=False, labelleft=False, right=True, labelright=True)
        for t in ax.get_yticklabels(): t.set_rotation(90); t.set_va("center"); t.set_ha("right")
    else:
        ax.tick_params(direction="out", length=4, top=True, right=True, labeltop=True, labelright=True, labelsize=label_size)
        plt.setp(ax.get_yticklabels(), rotation=90, va="center")
    ax.set_xlabel(""); ax.set_ylabel(""); ax.grid(False)
    for s in ax.spines.values():
        s.set_linewidth(1.2 if not inside else 0.9)


def scale_bar(ax, x, y, km, fs=7, mid=True):
    """Two-part scale bar; (x, y) is the lower-left corner in axes fraction."""
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    deg = km * 1000 / (111320 * np.cos(np.radians((y0 + y1) / 2)))
    X = x0 + (x1 - x0) * x; Y = y0 + (y1 - y0) * y; h = (y1 - y0) * 0.008
    ax.add_patch(Rectangle((X, Y), deg / 2, h, color="black", zorder=30))
    ax.add_patch(Rectangle((X + deg / 2, Y), deg / 2, h, facecolor="white", edgecolor="black", lw=0.6, zorder=30))
    lab = (lambda v: f"{v:g}") if km >= 1 else (lambda v: f"{v * 1000:g}")
    for t, s in [(0, "0")] + ([(deg / 2, lab(km / 2))] if mid else []) + [(deg, f"{km:g} km" if km >= 1 else f"{km * 1000:g} m")]:
        ax.text(X + t, Y + h * 2.2, s, ha="center", fontsize=fs, zorder=30)
    return (deg / (x1 - x0))  # width in axes fraction


def north_arrow(ax, x, y, size=11):
    """North arrow; (x, y) is the arrow tip in axes fraction."""
    ax.annotate("N", xy=(x, y), xytext=(x, y - 0.075), xycoords="axes fraction", ha="center", va="top", fontsize=size,
                weight="bold", arrowprops=dict(arrowstyle="-|>", color="black", lw=1.5), zorder=30)


# ------------------------------------------------------------------ overview map (also used by the web map)
def draw_overview(ax, island, zones, zone_colours, focus=None, villages=None, ext=None, fs=4.6, title="Location · Stage 1 class"):
    """Small location map: island, zones coloured by Stage 1 class, focus zone with a red boundary only,
    villages as small red squares with thin labels, north arrow, 5 km scale bar and coordinates inside the frame."""
    b = island.total_bounds
    ext = ext or (b[0] - 0.095, b[1] - 0.032, b[2] + 0.08, b[3] + 0.055)
    ax.set_facecolor("white")
    island.plot(ax=ax, color=ISLAND_FILL, edgecolor=ISLAND_EDGE, lw=0.3, zorder=1)
    zones.boundary.plot(ax=ax, color=[zone_colours.get(z, "#cccccc") for z in zones.Zone], lw=2.2, zorder=2)
    has_focus = focus is not None and (zones.Zone == focus).any()
    if has_focus:
        zones[zones.Zone == focus].boundary.plot(ax=ax, color="#d00000", lw=1.0, zorder=5)
    cx = (b[0] + b[2]) / 2
    items = []   # (x, y, text, is_focus): villages and the focus zone share the two label columns, so labels never overlap
    if villages is not None and len(villages):
        ax.scatter(villages.geometry.x, villages.geometry.y, s=6, marker="s", c=VILLAGE, edgecolors="white", linewidths=0.3, zorder=6)
        items += [(g.x, g.y, n, False) for g, n in zip(villages.geometry, villages["Name"])]
    if has_focus:
        c = zones[zones.Zone == focus].geometry.iloc[0].representative_point(); items.append((c.x, c.y, focus, True))
    gap = (ext[3] - ext[1]) * 0.045
    for side in (-1, 1):
        col = sorted([t for t in items if (t[0] < cx) == (side < 0)], key=lambda t: t[1])
        ys = [t[1] for t in col]
        for i in range(1, len(ys)):           # push up to keep a minimum gap
            ys[i] = max(ys[i], ys[i - 1] + gap)
        over = ys[-1] - (b[3] + 0.01) if ys else 0
        if over > 0:                           # shift the column down if it ran past the top
            ys = [y - over for y in ys]
            for i in range(len(ys) - 2, -1, -1): ys[i] = min(ys[i], ys[i + 1] - gap)
        tx = b[0] - 0.006 if side < 0 else b[2] + 0.006
        for (x, y, n, isf), ty in zip(col, ys):
            if isf:
                ax.annotate(n, xy=(x, y), xytext=(tx, ty), fontsize=fs + 1.2, weight="bold", color="#b30000", ha="right" if side < 0 else "left",
                            va="center", zorder=9, arrowprops=dict(arrowstyle="-", color="#b30000", lw=0.8),
                            bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="#b30000", lw=0.5))
            else:
                ax.annotate(n, xy=(x, y), xytext=(tx, ty), fontsize=fs, ha="right" if side < 0 else "left", va="center", color="#333333",
                            zorder=7, arrowprops=dict(arrowstyle="-", color="#888888", lw=0.4))
    frame(ax, ext, label_size=fs, inside=True)
    ax.set_xticks([v for v in ax.get_xticks() if ext[0] + 0.03 < v < ext[2] - 0.03])
    ax.set_yticks([v for v in ax.get_yticks() if ext[1] + 0.04 < v < ext[3] - 0.06])
    ax.tick_params(axis="x", direction="in", pad=-9)
    ax.text(0.5, 0.975, title, transform=ax.transAxes, fontsize=fs + 1.6, weight="bold", ha="center", va="top")
    ax.annotate("N", xy=(0.1, 0.92), xytext=(0.1, 0.86), xycoords="axes fraction", ha="center", va="top", fontsize=fs + 0.6,
                weight="bold", arrowprops=dict(arrowstyle="-|>", color="black", lw=0.7))
    scale_bar(ax, 0.07, 0.11, 5, fs=fs, mid=False)


def overview_png(island, zones, zone_colours, focus=None, villages=None, width_px=230, dpi=200):
    """Overview map as a base64 PNG for the web map."""
    fig = plt.figure(figsize=(width_px / 100, width_px / 100 * 0.97), dpi=dpi)
    ax = fig.add_axes([0.01, 0.01, 0.98, 0.98])
    draw_overview(ax, island, zones, zone_colours, focus, villages)
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=dpi, facecolor="white", bbox_inches="tight", pad_inches=0.01); plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


# ------------------------------------------------------------------ main static map
def render(spec):
    """Draw the print map and return (bytes, mime). The Export tab builds the spec."""
    ext = spec["extent"]
    W = spec.get("width_in", 9.0)
    lat = (ext[1] + ext[3]) / 2
    H = W * (ext[3] - ext[1]) / ((ext[2] - ext[0]) * np.cos(np.radians(lat)))
    fig, ax = plt.subplots(figsize=(W, H + (0.5 if spec.get("title") else 0.2)))
    ax.set_facecolor(SEA)
    spec["island"].plot(ax=ax, color=ISLAND_FILL, edgecolor=ISLAND_EDGE, lw=0.5, zorder=1)
    for L in spec.get("polygons", []):
        L["gdf"].plot(ax=ax, color=L["colours"], edgecolor=L.get("edge", "#555555"), lw=L.get("lw", 0.5), alpha=L.get("alpha", 1), zorder=2)
        for ls, sub in L.get("dashed", []):
            sub.boundary.plot(ax=ax, color="#333333", lw=0.9, linestyle=ls, zorder=3)
    for L in spec.get("lines", []):
        if len(L["gdf"]): L["gdf"].plot(ax=ax, color=L["colour"], lw=L.get("lw", 1.4), ls=L.get("ls", "-"), zorder=6)
    for L in spec.get("points", []):
        g = L["gdf"]
        if not len(g): continue
        ax.scatter(g.geometry.x, g.geometry.y, s=L.get("size", 14), c=L["colours"], marker=L.get("marker", "o"),
                   edgecolors=L.get("edge", "none"), linewidths=0.4, zorder=L.get("z", 7))
    if spec.get("labels"):
        for x, y, t in spec["labels"]:
            if ext[0] <= x <= ext[2] and ext[1] <= y <= ext[3]:
                ax.text(x, y, t, ha="center", va="center", fontsize=spec.get("label_size", 7), zorder=8,
                        bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.6))
    if spec.get("focus_geom") is not None:
        x, y = spec["focus_geom"].exterior.xy if spec["focus_geom"].geom_type == "Polygon" else spec["focus_geom"].geoms[0].exterior.xy
        ax.plot(x, y, color="#d00000", lw=2.0, zorder=9)
    v = spec.get("villages")
    if v is not None and len(v):
        v = v.cx[ext[0]:ext[2], ext[1]:ext[3]]
        if len(v):
            ax.scatter(v.geometry.x, v.geometry.y, s=30, marker="s", c=VILLAGE, edgecolors="white", linewidths=0.5, zorder=10)
            for _, r in v.iterrows():
                ax.annotate(r["Name"], (r.geometry.x, r.geometry.y), xytext=(5, 4), textcoords="offset points", fontsize=7.5, color="#7a0000",
                            zorder=11, annotation_clip=True, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    frame(ax, ext)
    if spec.get("title"):
        ax.set_title(spec["title"], fontsize=12, weight="bold", pad=22)

    # ---- corner items, stacked inward from each corner so nothing overlaps
    m = 0.02
    used = {c: 0.0 for c in ["UL", "UR", "LL", "LR"]}  # occupied height (axes fraction) from the corner
    pos = {k: CORNER.get(spec.get("pos", {}).get(k, ""), None) for k in ["overview", "north", "scale", "legend"]}
    if spec.get("pos", {}).get("overview") == "auto":           # corner whose inset box covers the least of the focus zone
        w = spec.get("overview_w", 0.3); fg = spec.get("focus_geom")
        def cover(c):
            if fg is None: return 0
            x0 = ext[0] + (m if c[1] == "L" else 1 - m - w) * (ext[2] - ext[0]); x1 = x0 + w * (ext[2] - ext[0])
            y1 = ext[3] - m * (ext[3] - ext[1]) if c[0] == "U" else ext[1] + (m + w) * (ext[3] - ext[1])
            y0 = y1 - w * (ext[3] - ext[1])
            return fg.intersection(box(x0, y0, x1, y1)).area
        pos["overview"] = min(["UR", "UL", "LR", "LL"], key=lambda c: (round(cover(c), 12), ["UR", "UL", "LR", "LL"].index(c)))

    def slot(corner, h):
        top = corner[0] == "U"
        y = (1 - m - used[corner] - h) if top else (m + used[corner])
        used[corner] += h + 0.015
        return y

    if spec.get("show_overview") and pos["overview"]:
        c = pos["overview"]; w = spec.get("overview_w", 0.3)
        wh = w * (fig.get_size_inches()[0] * ax.get_position().width) / (fig.get_size_inches()[1] * ax.get_position().height) * 0.97
        y = slot(c, wh); x = m if c[1] == "L" else 1 - m - w
        ia = ax.inset_axes([x, y, w, wh]); ia.set_zorder(40)
        draw_overview(ia, spec["island"], spec["ov_zones"], spec["ov_colours"], spec.get("focus"), spec.get("all_villages"))
    if spec.get("show_north") and pos["north"]:
        c = pos["north"]; y = slot(c, 0.11); x = 0.06 if c[1] == "L" else 0.94
        north_arrow(ax, x, y + 0.11)
    if spec.get("show_scale") and pos["scale"]:
        c = pos["scale"]; y = slot(c, 0.05)
        km = nice_km(ext[2] - ext[0], lat)
        wfrac = km * 1000 / (111320 * np.cos(np.radians(lat))) / (ext[2] - ext[0])
        x = 0.04 if c[1] == "L" else 1 - 0.04 - wfrac
        scale_bar(ax, x, y, km)
    if spec.get("show_legend") and pos["legend"] and spec.get("legend"):
        hs = []
        for e in spec["legend"]:
            if e["kind"] == "patch":
                hs.append(Patch(facecolor=e["colour"], edgecolor=e.get("edge", "none"), linestyle=e.get("ls", "-"), label=e["label"]))
            elif e["kind"] == "line":
                hs.append(Line2D([], [], color=e["colour"], lw=2, ls=e.get("ls", "-"), label=e["label"]))
            else:
                hs.append(Line2D([], [], marker=e.get("marker", "o"), ls="", color=e["colour"], markeredgecolor=e.get("edge", e["colour"]),
                                 markersize=6, label=e["label"]))
        c = pos["legend"]; top = c[0] == "U"; right = c[1] == "R"
        y = (1 - m - used[c]) if top else (m + used[c])
        loc = ("upper " if top else "lower ") + ("right" if right else "left")
        ax.legend(handles=hs, title=spec.get("legend_title"), loc=loc, bbox_to_anchor=(1 - m if right else m, y),
                  fontsize=spec.get("legend_fs", 7.5), title_fontsize=spec.get("legend_fs", 7.5) + 0.5, frameon=True, fancybox=False,
                  framealpha=0.95, edgecolor="#333333").set_zorder(45)
    buf = io.BytesIO()
    fmt = spec.get("format", "png")
    fig.savefig(buf, format=fmt, dpi=spec.get("dpi", 300), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue(), {"png": "image/png", "pdf": "application/pdf", "svg": "image/svg+xml"}[fmt]


# ================================================================== web app
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "app_data")

# ------------------------------------------------------------------ fixed styles (same as the thesis maps)
CLASS_COL = {"Highly suitable": "#1a9850", "Suitable": "#91cf60", "Moderately suitable": "#fee08b",
             "Less suitable": "#fc8d59", "Unsuitable": "#d73027"}
SCORE_COL = {5: "#1a9850", 4: "#91cf60", 3: "#fee08b", 2: "#fc8d59", 1: "#d73027"}
NOT_USABLE = "#d9d9d9"
PT_COL = {"Intake": "#1f2a6b", "Outfall": "#00441b", "Landing": "#000000"}
S1_CRIT = [  # score column, label, value column, unit, weight
    ("S_coral", "Coral-free area (Allen Coral Atlas)", "Coral_free_pct_atlas", "%", 0.25),
    ("S_tour", "Tourism pressure (resorts + dive centres)", "Tourism_count", "", 0.15),
    ("S_water", "Water need (FGD)", "Village_served", "", 0.15),
    ("S_land", "Land available behind the zone", "Available_ha", "ha", 0.15),
    ("S_d5m", "Distance to 5 m depth", "Dist_5m_m", "m", 0.10),
    ("S_slope", "Slope behind the zone", "Slope_med_deg", "°", 0.10),
    ("S_road", "Distance to road", "Dist_road_m", "m", 0.10)]
S2_CRIT = [("S_CS", "Current speed", "CS_wm", "m/s"), ("S_Hs", "Significant wave height Hs", "Hs_wm", "m"),
           ("S_Tp", "Peak wave period Tp", "Tp_wm", "s"), ("S_deff", "Effective depth", "deff_wm", "m")]
S3_CRIT = [("S_C1", "C1 Current toward the intake", 0.25), ("S_C2", "C2 Waves toward the intake", 0.15),
           ("S_C3", "C3 Current toward the coast", 0.15), ("S_C4", "C4 Separation from the intake", 0.15),
           ("S_C5", "C5 Depth at the lowest water level", 0.15), ("S_C6", "C6 Current speed for mixing", 0.15)]
THEMES = ["Stage 1 · Suitability index", "Stage 1 · Criterion score", "Stage 2 · Intake suitability",
          "Stage 3 · Intake–outfall pairs", "Custom field"]
BASEMAPS = {
    "Light (CartoDB Positron)": ("https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png", "© OpenStreetMap © CARTO"),
    "Satellite (Esri World Imagery)": ("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", "Tiles © Esri"),
    "Ocean (Esri)": ("https://server.arcgisonline.com/ArcGIS/rest/services/Ocean/World_Ocean_Base/MapServer/tile/{z}/{y}/{x}", "Tiles © Esri"),
    "OpenStreetMap": ("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", "© OpenStreetMap contributors"),
    "None (plain, like the printed maps)": (None, None)}
CORNERS = ["topleft", "topright", "bottomleft", "bottomright"]
CORNER_LABEL = {"topleft": "Upper left", "topright": "Upper right", "bottomleft": "Lower left", "bottomright": "Lower right"}

def class_of(pct):
    if pd.isna(pct): return None
    return "Highly suitable" if pct >= 80 else "Suitable" if pct >= 60 else "Moderately suitable" if pct >= 40 else "Less suitable" if pct >= 20 else "Unsuitable"


# ------------------------------------------------------------------ 1 · data
def empty_layers():
    """Empty layers with the columns the app reads, used when no data is bundled or uploaded yet."""
    pts = lambda cols: gpd.GeoDataFrame({c: pd.Series(dtype="object") for c in cols}, geometry=gpd.GeoSeries([], crs=4326), crs=4326)
    return {"zones": pts(["Zone"]), "island": pts([]), "villages": pts(["Name"]),
            "s3pts": pts(["Code", "Type", "Zone"]), "pipes": pts(["Code", "Type", "Zone"]),
            "s2pts": pts(["Zone", "S2_class", "S2_yr_pct", "depth"]), "intakes": pts(["Code", "Zone", "S2_yr_pct", "depth", "dcoast"]),
            "s2sum": pd.DataFrame(columns=["Zone"]), "s3sum": pd.DataFrame(columns=["Zone"])}


HAS_BUNDLE = os.path.exists(os.path.join(DATA, "zones.geojson"))


@st.cache_data(show_spinner=False)
def load_bundled():
    d = empty_layers()
    if not HAS_BUNDLE:
        return d
    p = lambda f: os.path.join(DATA, f)
    for k, f in [("zones", "zones.geojson"), ("island", "island.geojson"), ("villages", "villages.geojson"),
                 ("s3pts", "stage3_points.geojson"), ("pipes", "stage3_pipes.geojson")]:
        if os.path.exists(p(f)): d[k] = gpd.read_file(p(f))
    for k, f in [("s2sum", "stage2_zone_summary.csv"), ("s3sum", "stage3_zone_summary.csv")]:
        if os.path.exists(p(f)): d[k] = pd.read_csv(p(f))
    for k, f in [("s2pts", "stage2_points.csv"), ("intakes", "stage2_intakes.csv")]:
        if os.path.exists(p(f)):
            t = pd.read_csv(p(f)); d[k] = gpd.GeoDataFrame(t, geometry=gpd.points_from_xy(t.lon, t.lat), crs=4326)
    return d


def read_vector(up, lon=None, lat=None):
    """GeoJSON, GeoPackage, KML, zipped shapefile or CSV (with longitude/latitude columns) -> GeoDataFrame in WGS 84."""
    name = up.name.lower(); raw = up.getvalue()
    if name.endswith(".csv"):
        t = pd.read_csv(io.BytesIO(raw))
        lon = lon or next((c for c in t.columns if c.lower() in ("lon", "longitude", "x", "long")), None)
        lat = lat or next((c for c in t.columns if c.lower() in ("lat", "latitude", "y")), None)
        if lon is None or lat is None:
            raise ValueError("The CSV needs longitude and latitude columns (lon/lat, longitude/latitude or x/y).")
        return gpd.GeoDataFrame(t, geometry=gpd.points_from_xy(t[lon], t[lat]), crs=4326)
    with tempfile.TemporaryDirectory() as td:
        if name.endswith(".zip"):
            zipfile.ZipFile(io.BytesIO(raw)).extractall(td)
            shp = [os.path.join(dp, f) for dp, _, fs in os.walk(td) for f in fs if f.lower().endswith((".shp", ".gpkg", ".geojson"))]
            if not shp: raise ValueError("No .shp, .gpkg or .geojson inside the zip file.")
            g = gpd.read_file(shp[0])
        else:
            fp = os.path.join(td, os.path.basename(name)); open(fp, "wb").write(raw); g = gpd.read_file(fp)
    if g.crs is None: g = g.set_crs(4326)
    return g.to_crs(4326)


def data_section():
    st.sidebar.header("1 · Data")
    if HAS_BUNDLE:
        mode = st.sidebar.radio("Data source", ["Bundled Tioman results (VA1.6)", "Upload my own files"], key="data_mode",
                                help="Uploaded layers replace the bundled layer of the same kind; anything not uploaded keeps the bundled data.")
    else:
        mode = "Upload my own files"
        st.sidebar.info("No bundled data found (app_data folder). Upload at least the zones layer below.")
    d = dict(load_bundled())
    extras = []
    if mode == "Upload my own files":
        with st.sidebar.expander("Upload layers", expanded=True):
            st.caption("Accepted: GeoJSON, GeoPackage, KML, zipped shapefile (.zip), or CSV with lon/lat columns.")
            types = ["geojson", "json", "gpkg", "kml", "zip", "csv"]
            up_z = st.file_uploader("Zones (polygons)", type=types, key="up_zones")
            if up_z is not None:
                try:
                    z = read_vector(up_z)
                    fields = list(z.columns.drop("geometry"))
                    guess = next((i for i, c in enumerate(fields) if c.lower() in ("zone", "zone_name", "name", "id")), 0)
                    name_col = st.selectbox("Zone name field", fields, index=guess, key="zone_name_col")
                    if name_col != "Zone":
                        z = z.drop(columns=[c for c in ["Zone"] if c in z.columns]).rename(columns={name_col: "Zone"})
                    z["Zone"] = z["Zone"].astype(str)
                    d["zones"] = z
                except Exception as e:
                    st.error(f"Zones: {e}")
            up_t = st.file_uploader("Zone attribute table (CSV, joined on the zone name)", type=["csv"], key="up_table")
            if up_t is not None:
                t = pd.read_csv(up_t)
                guess = next((i for i, c in enumerate(t.columns) if c.lower() in ("zone", "zone_name", "name", "id")), 0)
                key = st.selectbox("Zone name column in the table", list(t.columns), index=guess, key="table_key")
                if key != "Zone": t = t.drop(columns=[c for c in ["Zone"] if c in t.columns]).rename(columns={key: "Zone"})
                t["Zone"] = t["Zone"].astype(str)
                d["zones"] = d["zones"][[c for c in d["zones"].columns if c not in t.columns or c == "Zone"]].merge(t, on="Zone", how="left")
            for k, lab in [("island", "Island / land outline"), ("villages", "Villages (points; a 'Name' field is used for labels)"),
                           ("s2pts", "Stage 2 sample points (S2_class, S2_yr_pct)"), ("intakes", "Stage 2 intake points"),
                           ("s3pts", "Stage 3 intake/outfall/landing points (Type field)"), ("pipes", "Stage 3 pipes (lines)")]:
                up = st.file_uploader(lab, type=types, key=f"up_{k}")
                if up is not None:
                    try:
                        g = read_vector(up)
                        if k == "villages" and "Name" not in g.columns:
                            g["Name"] = g[st.selectbox("Village name field", list(g.columns.drop("geometry")), key="vname")].astype(str)
                        d[k] = g
                    except Exception as e:
                        st.error(f"{lab}: {e}")
        with st.sidebar.expander("Extra layers (any vector file)"):
            ups = st.file_uploader("Add layers", type=["geojson", "json", "gpkg", "kml", "zip", "csv"], accept_multiple_files=True, key="up_extra")
            for i, up in enumerate(ups or []):
                try:
                    g = read_vector(up)
                    c = st.color_picker(f"Colour – {up.name}", ["#6a3d9a", "#e7298a", "#1b9e77", "#e6ab02"][i % 4], key=f"xc{i}")
                    extras.append((up.name.rsplit(".", 1)[0], g, c))
                except Exception as e:
                    st.error(f"{up.name}: {e}")
    z = d["zones"]
    if "Zone" not in z.columns:
        st.error("The zones layer needs a zone name field."); st.stop()
    if not len(z):
        st.title("Pulau Tioman · desalination intake and outfall siting")
        st.info("Upload a zones layer in the sidebar (1 · Data) to start. The other layers are optional."); st.stop()
    if not len(d["island"]):   # no land outline: use the outline of the zones
        d["island"] = gpd.GeoDataFrame(geometry=[z.geometry.union_all() if hasattr(z.geometry, "union_all") else z.geometry.unary_union], crs=4326)
    st.sidebar.caption(f"{len(z)} zones · {len(d['villages'])} villages · {len(d['intakes'])} intake points · {int((d['s3pts'].get('Type', pd.Series()) == 'Intake').sum())} pairs")
    return d, extras


# ------------------------------------------------------------------ map controls (HTML boxes at a Leaflet corner)
class Corner(MacroElement):
    """Any HTML box placed as a Leaflet control at one of the four corners; Leaflet stacks controls in a corner, so they never overlap."""
    _template = Template("""
    {% macro script(this, kwargs) %}
    (function(){
      var c = L.control({position: "{{ this.position }}"});
      c.onAdd = function(map){ var d = L.DomUtil.create('div', 'tio-box');
        d.innerHTML = {{ this.html_json }}; L.DomEvent.disableClickPropagation(d); L.DomEvent.disableScrollPropagation(d); return d; };
      c.addTo({{ this._parent.get_name() }});
    })();
    {% endmacro %}""")
    def __init__(self, html, position):
        super().__init__(); self._name = "Corner"; self.position = position; self.html_json = json.dumps(html)


class Scale(MacroElement):
    _template = Template("""
    {% macro script(this, kwargs) %}
    L.control.scale({position: "{{ this.position }}", metric: true, imperial: false, maxWidth: 160}).addTo({{ this._parent.get_name() }});
    {% endmacro %}""")
    def __init__(self, position):
        super().__init__(); self._name = "Scale"; self.position = position


class ZoomPos(MacroElement):
    _template = Template("""
    {% macro script(this, kwargs) %}
    {{ this._parent.get_name() }}.zoomControl.setPosition("{{ this.position }}");
    {% endmacro %}""")
    def __init__(self, position):
        super().__init__(); self._name = "ZoomPos"; self.position = position


BOX_CSS = "background:rgba(255,255,255,0.96);border:1px solid #333;padding:6px 9px;font:12px 'DejaVu Sans',Arial,sans-serif;color:#16202e;"


def legend_html(title, entries, fs):
    rows = []
    for e in entries:
        if e["kind"] == "patch":
            sym = f"<span style='display:inline-block;width:16px;height:11px;background:{e['colour']};border:1px {e.get('css_ls', 'solid')} {e.get('edge', e['colour'])};margin-right:6px;vertical-align:middle'></span>"
        elif e["kind"] == "line":
            sym = f"<span style='display:inline-block;width:18px;height:0;border-top:3px {'dashed' if e.get('ls') == '--' else 'solid'} {e['colour']};margin-right:6px;vertical-align:middle'></span>"
        else:
            r = "0" if e.get("marker") == "s" else "50%"
            sym = f"<span style='display:inline-block;width:9px;height:9px;background:{e['colour']};border:1px solid {e.get('edge', 'white')};border-radius:{r};margin:0 9px 0 3px;vertical-align:middle'></span>"
        rows.append(f"<div style='line-height:18px;white-space:nowrap'>{sym}{e['label']}</div>")
    t = f"<div style='font-weight:bold;margin-bottom:4px'>{title}</div>" if title else ""
    return f"<div style='{BOX_CSS}font-size:{fs}px'>{t}{''.join(rows)}</div>"


NORTH_HTML = ("<div style='background:rgba(255,255,255,0.85);border:1px solid #333;padding:3px 7px;text-align:center'>"
              "<svg width='22' height='34' viewBox='0 0 22 34'><polygon points='11,0 20,22 11,17 2,22' fill='black'/>"
              "<polygon points='11,0 11,17 2,22' fill='white' stroke='black' stroke-width='1'/></svg>"
              "<div style='font:bold 14px Arial;margin-top:-2px'>N</div></div>")


# ------------------------------------------------------------------ app
d, extras = data_section()
Z = d["zones"].copy()
has = lambda c: c in Z.columns
if has("SI_pct"):
    Z = Z.sort_values(["SI_pct", "Zone"], ascending=[False, True]).reset_index(drop=True)

# map clicks and table selections from the previous run become the focus zone (before the selectbox is drawn)
zone_list = Z.Zone.tolist()
if "focus_select" not in st.session_state:
    rec = Z.loc[Z.get("Recommended", pd.Series("", index=Z.index)).astype(str).str.startswith("Recommended"), "Zone"]
    st.session_state.focus_select = rec.iloc[0] if len(rec) else "(whole island)"
mo = st.session_state.get("map")
if isinstance(mo, dict) and mo.get("last_active_drawing"):
    zc = (mo["last_active_drawing"].get("properties") or {}).get("Zone")
    if zc in zone_list and zc != st.session_state.get("_last_click"):
        st.session_state._last_click = zc; st.session_state.focus_select = zc
tsel = st.session_state.get("rank_table")
if tsel is not None and getattr(tsel, "selection", None) and tsel.selection.rows:
    zt = st.session_state.get("_rank_order", zone_list)[tsel.selection.rows[0]]
    if zt != st.session_state.get("_last_row"):
        st.session_state._last_row = zt; st.session_state.focus_select = zt

# ---- 2 · map content
st.sidebar.header("2 · Map content")
theme = st.sidebar.selectbox("Map theme", THEMES, key="theme")
focus = st.sidebar.selectbox("Focus zone (or click a zone on the map)", ["(whole island)"] + zone_list, key="focus_select")
focus = None if focus == "(whole island)" else focus
zoom_focus = st.sidebar.checkbox("Zoom to the focus zone", True, key="zoom_focus")
crit = None
if theme == "Stage 1 · Criterion score":
    opts = [c for c in S1_CRIT if has(c[0])]
    crit = st.sidebar.selectbox("Criterion", opts, format_func=lambda c: f"{c[1]} (w {c[4]:.2f})", key="crit")
custom = None
if theme == "Custom field":
    fields = [c for c in Z.columns if c not in ("geometry",)]
    custom = st.sidebar.selectbox("Field", fields, index=fields.index("SI_pct") if "SI_pct" in fields else 0, key="custom_field")
    if pd.api.types.is_numeric_dtype(Z[custom]):
        ramp = st.sidebar.selectbox("Colour ramp", ["RdYlGn", "YlGnBu", "Viridis", "Blues", "OrRd"], key="ramp")
        ncls = st.sidebar.slider("Number of classes", 3, 7, 5, key="ncls")
with st.sidebar.expander("Filters"):
    only_pass = st.checkbox("Show only zones that pass Stage 1", False, key="only_pass") if has("Pass_S1") else False
    si_rng = st.slider("Stage 1 SI range (%)", 0, 100, (0, 100), key="si_rng") if has("SI_pct") else (0, 100)
    st.caption("Zones outside the filter are drawn faded.")
with st.sidebar.expander("Layers", expanded=False):
    show_lab = st.checkbox("Zone labels", True, key="lab")
    show_vil = st.checkbox("Villages", True, key="vil")
    pts_scope = st.radio("Stage 2 sample points", ["Focus zone only", "All zones"], key="pts_scope", horizontal=True)
    show_int = st.checkbox("Stage 2 intake points (S2 ≥ 80 %)", True, key="int")
    show_s3 = st.checkbox("Stage 3 pairs and pipes (always on in the Stage 3 theme)", False, key="s3") or theme.startswith("Stage 3")
    fill_op = st.slider("Zone fill opacity", 0.0, 1.0, 0.75, 0.05, key="fill_op")

# ---- 3 · layout
st.sidebar.header("3 · Layout")
with st.sidebar.expander("Map elements and their position", expanded=True):
    title = st.text_input("Map title", value="", placeholder="e.g. Stage 1 – zone suitability", key="title")
    base = st.selectbox("Basemap", list(BASEMAPS), key="base")
    def corner(label, default, key, on=True):
        c1, c2 = st.columns([1.1, 1])
        show = c1.checkbox(label, on, key=f"show_{key}")
        p = c2.selectbox(label, CORNERS, index=CORNERS.index(default), format_func=CORNER_LABEL.get, key=f"pos_{key}", label_visibility="collapsed", disabled=not show)
        return show, p
    show_title, pos_title = corner("Title", "topright", "title", bool(title))
    show_leg, pos_leg = corner("Legend", "bottomright", "legend")
    show_na, pos_na = corner("North arrow", "topleft", "north")
    show_sc, pos_sc = corner("Scale bar", "bottomleft", "scale")
    c1, c2 = st.columns([1.1, 1])
    show_ov = c1.checkbox("Overview map", True, key="show_overview")
    pos_ov = c2.selectbox("Overview map", ["auto"] + CORNERS, format_func=lambda c: "Auto (off the zone)" if c == "auto" else CORNER_LABEL[c],
                          key="pos_overview", label_visibility="collapsed", disabled=not show_ov)
    show_xy, pos_xy = corner("Coordinates", "bottomleft", "xy")
    pos_zoom = st.selectbox("Zoom buttons", CORNERS, index=1, format_func=CORNER_LABEL.get, key="pos_zoom")
    ov_style = st.radio("Overview style", ["Stage 1 classes (as in the printed maps)", "Live mini map"], key="ov_style")
    height = st.slider("Map height (px)", 450, 1000, 680, 10, key="height")
    st.caption("Items placed in the same corner are stacked, so they never overlap. The overview map shows only when a focus zone is chosen.")

# ------------------------------------------------------------------ colours and legend entries for the theme
passed = Z.Pass_S1.eq("Yes") if has("Pass_S1") else pd.Series(True, index=Z.index)
in_filter = (~only_pass | passed) & (Z.SI_pct.between(*si_rng) if has("SI_pct") else True)

def zone_keys():
    """Key (legend entry) of every zone for the theme, plus the default colour of each key."""
    if theme == "Stage 1 · Suitability index" and has("Class"):
        return Z.Class.fillna("No data"), {**CLASS_COL, "No data": "#cccccc"}, "Suitability index (SI)"
    if theme == "Stage 1 · Criterion score" and crit:
        k = Z[crit[0]].map(lambda s: f"Score {int(s)}" if pd.notna(s) else "No data")
        return k, {**{f"Score {s}": c for s, c in SCORE_COL.items()}, "No data": "#cccccc"}, crit[1]
    if theme == "Stage 2 · Intake suitability":
        k = Z.Intake_points.map(lambda n: "Zone with intake points" if n > 0 else "No intake point") if has("Intake_points") else pd.Series("Zone", index=Z.index)
        return k, {"Zone with intake points": "#c6dbef", "No intake point": "#f0f0f0", "Zone": "#f0f0f0"}, "Zones"
    if theme == "Stage 3 · Intake–outfall pairs" and has("Pair_pct"):
        k = Z.Pair_pct.map(lambda v: f"Pair score: {class_of(v).lower()}" if pd.notna(v) else "No pair")
        cols = {f"Pair score: {c.lower()}": v for c, v in CLASS_COL.items()}; cols["No pair"] = "#e0e0e0"
        return k, cols, "Best pair score (0.5 S2 + 0.5 S3)"
    if theme == "Custom field" and custom:
        s = Z[custom]
        if pd.api.types.is_numeric_dtype(s) and s.nunique() > 7:
            import branca.colormap as cm
            ramps = {"RdYlGn": cm.linear.RdYlGn_11, "YlGnBu": cm.linear.YlGnBu_09, "Viridis": cm.linear.viridis, "Blues": cm.linear.Blues_09, "OrRd": cm.linear.OrRd_09}
            edges = np.linspace(s.min(), s.max(), ncls + 1)
            labs = [f"{edges[i]:.3g} – {edges[i + 1]:.3g}" for i in range(ncls)]
            k = pd.cut(s, edges, labels=labs, include_lowest=True).astype(str).replace("nan", "No data")
            ramp_cm = ramps[ramp].scale(0, ncls - 1)
            return k, {**{l: ramp_cm(i) for i, l in enumerate(labs)}, "No data": "#cccccc"}, custom
        pal = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02", "#a6761d", "#666666", "#1f78b4", "#b2df8a"]
        vals = sorted(s.dropna().astype(str).unique())
        return s.astype(str).replace("nan", "No data"), {**{v: pal[i % len(pal)] for i, v in enumerate(vals)}, "No data": "#cccccc"}, custom
    return pd.Series("Zone", index=Z.index), {"Zone": "#c6dbef"}, "Zones"

keys, default_cols, default_title = zone_keys()
present = [k for k in default_cols if (keys == k).any()]

# ---- 4 · legend
st.sidebar.header("4 · Legend")
with st.sidebar.expander("Legend text and colours", expanded=False):
    leg_title = st.text_input("Legend title", default_title, key=f"lt_{theme}_{custom}_{crit[0] if crit else ''}")
    leg_fs = st.slider("Legend font size", 9, 16, 11, key="leg_fs")
    st.caption("Change a colour or a label; the map and the export follow.")
    colours, labels = {}, {}
    for k in present:
        c1, c2 = st.columns([1, 3])
        colours[k] = c1.color_picker(k, default_cols[k], key=f"c_{theme}_{k}", label_visibility="collapsed")
        labels[k] = c2.text_input(k, k, key=f"l_{theme}_{k}", label_visibility="collapsed")
    leg_counts = st.checkbox("Show the number of zones in the legend", False, key="leg_counts")
    if theme == "Stage 2 · Intake suitability":
        st.markdown("**Stage 2 point classes**")
        s2c = {}
        for k, v in {**CLASS_COL, "Not usable": NOT_USABLE}.items():
            s2c[k] = st.color_picker(k, v, key=f"s2c_{k}")
    else:
        s2c = {**CLASS_COL, "Not usable": NOT_USABLE}
    pt_cols = {t: st.color_picker(f"{t} point", c, key=f"pc_{t}") for t, c in PT_COL.items()} if show_s3 or theme.startswith("Stage 3") else PT_COL

zcol = keys.map(colours).fillna("#cccccc")
legend_entries = [dict(kind="patch", colour=colours[k], edge="#555555",
                       label=labels[k] + (f" ({int((keys == k).sum())})" if leg_counts else "")) for k in present]
if theme == "Stage 1 · Suitability index" and has("Pass_S1") and (~passed).any():
    legend_entries.append(dict(kind="patch", colour="white", edge="#333333", css_ls="dashed", ls="--", label="Not passed (dashed outline)"))

# ------------------------------------------------------------------ build the folium map
def bounds_of(g, pad=0.15):
    b = g.total_bounds; dx, dy = (b[2] - b[0]) * pad + 0.002, (b[3] - b[1]) * pad + 0.002
    return [b[0] - dx, b[1] - dy, b[2] + dx, b[3] + dy]

FZ = Z[Z.Zone == focus] if focus else Z.iloc[0:0]
view = bounds_of(FZ, 0.35) if (focus and zoom_focus) else bounds_of(d["island"], 0.04)
tiles, attr = BASEMAPS[base]
m = folium.Map(tiles=None, control_scale=False, zoom_control=True, prefer_canvas=True)
if tiles:
    folium.TileLayer(tiles, attr=attr, name=base, max_zoom=19).add_to(m)
else:
    m.get_root().header.add_child(folium.Element("<style>.leaflet-container{background:#ffffff}</style>"))
m.fit_bounds([[view[1], view[0]], [view[3], view[2]]])
ZoomPos(pos_zoom).add_to(m)

folium.GeoJson(d["island"].__geo_interface__, name="Island", style_function=lambda f: {"fillColor": ISLAND_FILL, "color": ISLAND_EDGE,
               "weight": 1, "fillOpacity": 0.0 if tiles and "Satellite" in base else 0.9}, interactive=False).add_to(m)

tip_fields = [c for c in ["Zone", "No", "Class", "SI_pct", "Pass_S1", "Village_served", "Intake_points", "Pair", "Pair_pct", "Recommended"] if has(c)]
tip_alias = {"Zone": "Zone", "No": "No", "Class": "Stage 1 class", "SI_pct": "SI (%)", "Pass_S1": "Passes Stage 1", "Village_served": "Village served",
             "Intake_points": "Intake points", "Pair": "Best pair", "Pair_pct": "Pair score (%)", "Recommended": "Recommended"}
Zj = Z[tip_fields + ["geometry"]].copy()
Zj["_col"] = zcol.values; Zj["_in"] = in_filter.values; Zj["_pass"] = passed.values
for c in Zj.columns:
    if c != "geometry" and Zj[c].dtype == object: Zj[c] = Zj[c].fillna("")
def zstyle(f):
    p = f["properties"]
    dash = None if (p["_pass"] or theme != "Stage 1 · Suitability index") else "5,4"
    return {"fillColor": p["_col"], "color": "#444444", "weight": 1.0, "dashArray": dash,
            "fillOpacity": fill_op if p["_in"] else fill_op * 0.2, "opacity": 1 if p["_in"] else 0.3}
folium.GeoJson(Zj.__geo_interface__, name="Zones", style_function=zstyle,
               highlight_function=lambda f: {"weight": 3, "color": "#000000"},
               tooltip=folium.GeoJsonTooltip(fields=tip_fields, aliases=[tip_alias[c] for c in tip_fields], sticky=True)).add_to(m)

# Stage 2 sample points and intake points
if theme == "Stage 2 · Intake suitability" or (pts_scope == "All zones" and theme.startswith("Stage 2")):
    P = d["s2pts"] if pts_scope == "All zones" or not focus else d["s2pts"][d["s2pts"].Zone == focus]
    if len(P):
        Pj = P[["Zone", "S2_class", "S2_yr_pct", "depth", "geometry"]].copy(); Pj["_c"] = Pj.S2_class.map(s2c).fillna("#cccccc")
        folium.GeoJson(Pj.__geo_interface__, name="Stage 2 sample points",
                       marker=folium.CircleMarker(radius=3.2, weight=0, fill=True, fill_opacity=0.9),
                       style_function=lambda f: {"fillColor": f["properties"]["_c"]},
                       tooltip=folium.GeoJsonTooltip(["Zone", "S2_class", "S2_yr_pct", "depth"], aliases=["Zone", "S2 class", "S2 (%)", "Depth (m)"])).add_to(m)
        for k in [k for k in s2c if (P.S2_class == k).any()]:
            legend_entries.append(dict(kind="marker", colour=s2c[k], label=f"S2: {k}"))
if show_int and (theme.startswith("Stage 2") or focus):
    I = d["intakes"] if (theme.startswith("Stage 2") and pts_scope == "All zones") or not focus else d["intakes"][d["intakes"].Zone == focus]
    if len(I) and (theme.startswith("Stage 2") or focus):
        Ij = I[[c for c in ["Code", "Zone", "S2_yr_pct", "depth", "dcoast", "geometry"] if c in I.columns]].copy()
        folium.GeoJson(Ij.__geo_interface__, name="Intake points (S2 ≥ 80 %)",
                       marker=folium.CircleMarker(radius=3.6, color="white", weight=0.8, fill=True, fill_color=pt_cols["Intake"], fill_opacity=1),
                       tooltip=folium.GeoJsonTooltip([c for c in ["Code", "S2_yr_pct", "depth", "dcoast"] if c in Ij.columns],
                                                     aliases=["Intake", "S2 (%)", "Depth (m)", "Distance to shore (m)"][:len([c for c in ["Code", "S2_yr_pct", "depth", "dcoast"] if c in Ij.columns])])).add_to(m)
        legend_entries.append(dict(kind="marker", colour=pt_cols["Intake"], edge="white", label=f"Intake point, S2 ≥ 80 % ({len(I)})"))

# Stage 3 pairs and pipes
if show_s3 and len(d["s3pts"]):
    S3p = d["s3pts"] if not focus or theme.startswith("Stage 3") else d["s3pts"][d["s3pts"].Zone == focus]
    S3l = d["pipes"][d["pipes"].Zone.isin(S3p.Zone)] if "Zone" in d["pipes"].columns else d["pipes"]
    if len(S3l):
        folium.GeoJson(S3l.__geo_interface__, name="Pipes", style_function=lambda f: {"color": "#1f2a6b" if "Intake" in f["properties"].get("Type", "") else "#00441b",
                       "weight": 2.2, "dashArray": None if "Intake" in f["properties"].get("Type", "") else "6,4"},
                       tooltip=folium.GeoJsonTooltip([c for c in ["Code", "Type", "Length_m"] if c in S3l.columns])).add_to(m)
        legend_entries += [dict(kind="line", colour="#1f2a6b", label="Intake pipe"), dict(kind="line", colour="#00441b", ls="--", label="Outfall pipe")]
    if len(S3p):
        for t in ["Intake", "Outfall", "Landing"]:
            sub = S3p[S3p.Type == t] if "Type" in S3p.columns else S3p
            if not len(sub): continue
            folium.GeoJson(sub[[c for c in ["Code", "Type", "Zone", "geometry"] if c in sub.columns]].__geo_interface__, name=f"Selected {t.lower()}",
                           marker=folium.CircleMarker(radius=5.5 if t != "Landing" else 3.5, color="white", weight=1.2, fill=True, fill_color=pt_cols[t], fill_opacity=1),
                           tooltip=folium.GeoJsonTooltip([c for c in ["Code", "Type", "Zone"] if c in sub.columns])).add_to(m)
            legend_entries.append(dict(kind="marker", colour=pt_cols[t], edge="white", label=f"Selected {t.lower()}" if t != "Landing" else "Landing point"))

# extra uploaded layers
for nm, g, c in extras:
    gj = g.copy()
    for col in gj.columns:
        if col != "geometry": gj[col] = gj[col].astype(str)
    gt = g.geom_type.iloc[0] if len(g) else "Point"
    kw = dict(marker=folium.CircleMarker(radius=4, color="white", weight=0.8, fill=True, fill_color=c, fill_opacity=1)) if "Point" in gt else {}
    folium.GeoJson(gj.__geo_interface__, name=nm, style_function=lambda f, c=c: {"color": c, "fillColor": c, "weight": 2, "fillOpacity": 0.3}, **kw,
                   tooltip=folium.GeoJsonTooltip([x for x in gj.columns if x != "geometry"][:6]) if len(gj.columns) > 1 else None).add_to(m)
    legend_entries.append(dict(kind="marker" if "Point" in gt else "line" if "Line" in gt else "patch", colour=c, label=nm))

# focus zone: red boundary only
if focus:
    folium.GeoJson(FZ[["Zone", "geometry"]].__geo_interface__, name="Focus zone", interactive=False,
                   style_function=lambda f: {"fill": False, "color": "#d00000", "weight": 3.2}).add_to(m)

# zone labels
if show_lab:
    for _, r in Z.iterrows():
        pnt = r.geometry.representative_point()
        bold = "font-weight:bold;color:#b30000;" if r.Zone == focus else "color:#222;"
        folium.Marker([pnt.y, pnt.x], icon=folium.DivIcon(icon_size=(0, 0), html=f"<div style='transform:translate(-50%,-50%);font:11px Arial;{bold}"
                      f"text-shadow:0 0 3px #fff,0 0 3px #fff;white-space:nowrap;pointer-events:none'>{r.Zone}</div>"), interactive=False).add_to(m)

# villages: small red squares with thin labels
V = d["villages"]
if show_vil and len(V):
    for _, r in V.iterrows():
        folium.Marker([r.geometry.y, r.geometry.x], tooltip=r.get("Village", r["Name"]),
                      icon=folium.DivIcon(icon_size=(0, 0), html="<div style='position:relative'><div style='position:absolute;left:-4px;top:-4px;width:8px;height:8px;"
                      f"background:#e31a1c;border:1px solid white'></div><div style='position:absolute;left:7px;top:-14px;font:300 11px Arial;color:#7a0000;"
                      f"white-space:nowrap;text-shadow:0 0 3px #fff,0 0 3px #fff'>{r['Name']}</div></div>")).add_to(m)
    legend_entries.append(dict(kind="marker", marker="s", colour="#e31a1c", edge="white", label="Village"))

# corner elements
ov_cols = Z.Class.map(CLASS_COL).fillna("#cccccc") if has("Class") else zcol
if show_title and title:
    Corner(f"<div style='{BOX_CSS}font-size:15px;font-weight:bold'>{title}</div>", pos_title).add_to(m)
if show_ov and not focus:
    pass  # whole-island view: the overview would only repeat the main map
elif show_ov:
    web_ov = pos_ov
    if web_ov == "auto":
        busy = [p for p, on in [(pos_leg, show_leg), (pos_na, show_na), (pos_sc, show_sc), (pos_xy, show_xy), (pos_title, show_title and bool(title))] if on]
        web_ov = min(["topright", "topleft", "bottomright", "bottomleft"], key=lambda c: busy.count(c))   # a free corner, top right first
    if ov_style.startswith("Stage 1"):
        @st.cache_data(show_spinner=False)
        def _ov(focus, cols_json, n):
            return overview_png(d["island"], Z[["Zone", "geometry"]], json.loads(cols_json), focus, V if len(V) else None)
        png = _ov(focus, json.dumps(dict(zip(Z.Zone, ov_cols))), len(Z))
        Corner(f"<div style='background:white;border:1px solid #333;padding:0;line-height:0'><img src='data:image/png;base64,{png}' style='width:210px'></div>", web_ov).add_to(m)
    else:
        plugins.MiniMap(position=web_ov, toggle_display=True, zoom_level_offset=-4, width=170, height=190).add_to(m)
if show_na: Corner(NORTH_HTML, pos_na).add_to(m)
if show_sc: Scale(pos_sc).add_to(m)
if show_xy: plugins.MousePosition(position=pos_xy, separator=" · ", num_digits=5, prefix="Lon, Lat:", lat_first=False).add_to(m)
if show_leg: Corner(legend_html(leg_title, legend_entries, leg_fs), pos_leg).add_to(m)
plugins.Fullscreen(position=pos_zoom).add_to(m)
plugins.MeasureControl(position=pos_zoom, primary_length_unit="meters", primary_area_unit="hectares").add_to(m)

# ------------------------------------------------------------------ page
st.title("Pulau Tioman · desalination intake and outfall siting")
st.caption("Stage 1 GIS zoning → Stage 2 intake suitability → Stage 3 outfall placement. Click a zone on the map, or a row in the table, to focus it.")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Zones", len(Z))
if has("Pass_S1"): k2.metric("Pass Stage 1", int(passed.sum()))
if has("Intake_points"): k3.metric("Zones with intake points", int((Z.Intake_points > 0).sum()))
if has("Recommended"):
    rz = Z[Z.Recommended.astype(str).str.startswith("Recommended")]
    if len(rz): k4.metric("Recommended zone", rz.Zone.iloc[0], rz.Pair.iloc[0].replace(rz.Zone.iloc[0] + "_", "").replace(" / ", "/") + f" · {rz.Pair_pct.iloc[0]:.1f} %", delta_color="off")

cmap, cinfo = st.columns([1.6, 1.1])
with cmap:
    st_folium(m, height=height, use_container_width=True, key="map", returned_objects=["last_active_drawing"])

def html_table(t, score_col=None, total=None, fmt=None):
    """Neat table as in the printed maps: dark header, zebra rows, score cells in the class colour, optional total row."""
    fmt = fmt or {}
    th = "".join(f"<th style='background:#1f3a5f;color:#fff;padding:6px 8px;text-align:{'left' if i == 0 else 'center'};font-weight:600'>{c}</th>" for i, c in enumerate(t.columns))
    rows = []
    for k, (_, r) in enumerate(t.iterrows()):
        tds = []
        for i, c in enumerate(t.columns):
            v = r[c]; txt = fmt[c].format(v) if c in fmt and pd.notna(v) and not isinstance(v, str) else ("" if pd.isna(v) else str(v))
            st_ = f"padding:5px 8px;border-bottom:1px solid #d3dae4;text-align:{'left' if i == 0 else 'center'};"
            if c == score_col:
                try: st_ += f"background:{SCORE_COL[int(round(float(v)))]};font-weight:bold;"
                except (ValueError, KeyError, TypeError): pass
            tds.append(f"<td style='{st_}'>{txt}</td>")
        rows.append(f"<tr style='background:{'#f5f7fa' if k % 2 else '#ffffff'}'>{''.join(tds)}</tr>")
    if total:
        rows.append("<tr style='background:#e3e9f1;font-weight:bold'>" + "".join(f"<td style='padding:6px 8px;text-align:{'left' if i == 0 else 'center'}'>{v}</td>" for i, v in enumerate(total)) + "</tr>")
    st.markdown(f"<table style='width:100%;border-collapse:collapse;font-size:13px;border:1px solid #d3dae4'><thead><tr>{th}</tr></thead><tbody>{''.join(rows)}</tbody></table>",
                unsafe_allow_html=True)

with cinfo:
    if not focus:
        st.info("Choose a focus zone in the sidebar or click a zone on the map to see its card, scores and charts.")
    else:
        r = Z[Z.Zone == focus].iloc[0]
        cc = CLASS_COL.get(r.get("Class"), "#cccccc")
        items = [("Stage 1 class", f"{r.get('Class', '–')} (SI {r.get('SI_pct', float('nan')):.0f} %)" if has("SI_pct") else r.get("Class", "–")),
                 ("Stage 1 result", "PASS" if r.get("Pass_S1") == "Yes" else "Not passed"),
                 ("Village served", str(r.get("Village_served", "–")).replace("Kampung", "Kg.")),
                 ("Intake points (S2 ≥ 80 %)", f"{int(r.get('Intake_points', 0))}" if has("Intake_points") else "–")]
        if has("Pair") and pd.notna(r.get("Pair")) and r.get("Pair"):
            items += [("Best pair", r.Pair), ("Pair score", f"{r.Pair_pct:.1f} %" + (" · recommended" if str(r.get("Recommended", "")).startswith("Recommended") else ""))]
        cells = "".join(f"<div style='width:50%;padding:4px 0'><div style='color:#5b6675;font-size:12px'>{k}</div><div style='font-weight:bold;font-size:14px'>{v}</div></div>" for k, v in items)
        st.markdown(f"<div style='border:1px solid #c9d3df;border-left:8px solid {cc};border-radius:8px;background:#f5f7fa;padding:10px 14px'>"
                    f"<div style='font-size:20px;font-weight:bold'>Zone {focus} · No {r.get('No', '')}</div><div style='display:flex;flex-wrap:wrap'>{cells}</div></div>",
                    unsafe_allow_html=True)
        stage_tab = st.radio("Scores", ["Stage 1", "Stage 2", "Stage 3"], horizontal=True, key=f"score_tab_{theme}",
                             index=1 if theme.startswith("Stage 2") else 2 if theme.startswith("Stage 3") else 0)
        if stage_tab == "Stage 1" and has("S_coral"):
            fmt = lambda v, u: (f"{v:.0f}{(' ' + u) if u and u != '%' else u}" if isinstance(v, (int, float, np.floating)) and pd.notna(v) else str(v).replace("Kampung", "Kg."))
            t = pd.DataFrame([[c[1], fmt(r.get(c[2]), c[3]), r.get(c[0]), c[4], r.get(c[0]) * c[4]] for c in S1_CRIT if has(c[0])],
                             columns=["Criterion", "Value", "Score", "Weight", "Weighted"])
            html_table(t, "Score", total=["SI = Σ weight × score", f"{r.get('SI_pct', 0):.0f} %", "", f"{t.Weight.sum():.2f}", f"{t.Weighted.sum():.2f}"],
                       fmt={"Score": "{:.0f}", "Weight": "{:.2f}", "Weighted": "{:.2f}"})
            names, sc = t.Criterion.str.split(" \\(").str[0], t.Score
        elif stage_tab == "Stage 2":
            P = d["s2pts"][d["s2pts"].Zone == focus]; I = d["intakes"][d["intakes"].Zone == focus]
            if not len(I):
                st.warning("No intake point (S2 ≥ 80 %) in this zone."); names, sc = [], []
            else:
                t = pd.DataFrame([[c[1], f"{I[c[2]].min():.2f} – {I[c[2]].max():.2f} {c[3]}", I[c[2]].mean(), I[c[0]].mean(), (I[c[0]] == 5).mean() * 100] for c in S2_CRIT],
                                 columns=["Criterion at the intake points", "Range", "Mean", "Mean score", "Score 5 (%)"])
                html_table(t, "Mean score", fmt={"Mean": "{:.2f}", "Mean score": "{:.1f}", "Score 5 (%)": "{:.0f}"})
                cls = P.S2_class.value_counts()
                fig = go.Figure(go.Bar(x=cls.index, y=cls.values, marker_color=[s2c.get(k, "#ccc") for k in cls.index]))
                fig.update_layout(height=220, margin=dict(l=10, r=10, t=30, b=10), title="Sample points by S2 class", yaxis_title="Points")
                st.plotly_chart(fig, use_container_width=True)
                names, sc = t["Criterion at the intake points"], t["Mean score"]
        else:
            s3 = d["s3sum"][d["s3sum"].Zone == focus]
            if not len(s3):
                st.warning("No intake–outfall pair in this zone."); names, sc = [], []
            else:
                s3 = s3.iloc[0]
                t = pd.DataFrame([[c[1], s3[c[0]], c[2], s3[c[0]] * c[2]] for c in S3_CRIT], columns=["Criterion", "Score", "Weight", "Weighted"])
                html_table(t, "Score", total=["S3 = Σ weight × score", "", f"{t.Weight.sum():.2f}", f"{s3.S3_pct:.0f} %"], fmt={"Score": "{:.0f}", "Weight": "{:.2f}", "Weighted": "{:.2f}"})
                st.caption(f"Pair {s3.Pair}: S2 {s3.Intake_S2_pct:.0f} %, S3 {s3.S3_pct:.0f} %, pair score {s3.Pair_pct:.1f} % · separation {s3.Separation_m:.0f} m · "
                           f"outfall depth at lowest water {s3.Outfall_depth_LW_m:.1f} m · rank {int(s3.Rank)} of {len(d['s3sum'])}")
                names, sc = t.Criterion, t.Score
        if len(sc):
            fig = go.Figure(go.Bar(y=list(names)[::-1], x=list(sc)[::-1], orientation="h",
                                   marker_color=[SCORE_COL.get(int(round(v)), "#ccc") if pd.notna(v) else "#ccc" for v in list(sc)[::-1]]))
            fig.update_layout(height=40 + 30 * len(sc), margin=dict(l=10, r=10, t=10, b=10), xaxis=dict(range=[0, 5.2], title="Score (1–5)"))
            st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------------ tables and export
tab_rank, tab_exp, tab_help = st.tabs(["Ranking table", "Export", "How to use"])
with tab_rank:
    cols = [c for c in ["No", "Zone", "Class", "SI_pct", "Pass_S1", "Village_served", "Intake_points", "Mean_S2_yr_pct", "Pair", "Intake_S2_pct", "S3_pct", "Pair_pct", "Recommended"] if has(c)]
    sort_by = st.selectbox("Sort by", ["Stage 1 rank (SI)", "Pair score (Stage 3)", "Intake points"], key="sort_by") if has("Pair_pct") else "Stage 1 rank (SI)"
    T = Z[in_filter][cols].copy()
    if sort_by == "Pair score (Stage 3)": T = T.sort_values("Pair_pct", ascending=False, na_position="last")
    elif sort_by == "Intake points": T = T.sort_values("Intake_points", ascending=False)
    st.session_state._rank_order = T.Zone.tolist()
    cfg = {"SI_pct": st.column_config.ProgressColumn("SI (%)", min_value=0, max_value=100, format="%.0f"),
           "Pair_pct": st.column_config.ProgressColumn("Pair score (%)", min_value=0, max_value=100, format="%.1f"),
           "Mean_S2_yr_pct": st.column_config.NumberColumn("Mean S2 (%)", format="%.0f"),
           "Intake_S2_pct": st.column_config.NumberColumn("S2 (%)", format="%.0f"), "S3_pct": st.column_config.NumberColumn("S3 (%)", format="%.0f")}
    st.dataframe(T, hide_index=True, use_container_width=True, column_config=cfg, on_select="rerun", selection_mode="single-row", key="rank_table", height=420)

with tab_exp:
    e1, e2, e3 = st.columns(3)
    with e1:
        st.subheader("Interactive map")
        st.caption("A single HTML file with every layer, tooltip and control; it opens in any browser, offline except for the basemap tiles.")
        st.download_button("Download the interactive map (.html)", m.get_root().render().encode("utf-8"),
                           file_name=f"Tioman_map_{(focus or 'island')}.html", mime="text/html", use_container_width=True)
    with e2:
        st.subheader("Print map")
        fmt = st.selectbox("Format", ["png", "pdf", "svg"], key="ex_fmt")
        dpi = st.select_slider("Resolution (dpi)", [150, 200, 300, 600], 300, key="ex_dpi")
        w_in = st.slider("Map width (inches)", 5.0, 12.0, 8.0, 0.5, key="ex_w")
        ext_mode = st.radio("Extent", ["Focus zone", "Whole island"] if focus else ["Whole island"], horizontal=True, key="ex_ext")
        pad = st.slider("Margin around the focus zone", 0.1, 1.5, 0.45, 0.05, key="ex_pad") if ext_mode == "Focus zone" else 0
        if st.button("Build the print map", type="primary", use_container_width=True):
            ext = tuple(bounds_of(FZ, pad)) if ext_mode == "Focus zone" else tuple(bounds_of(d["island"], 0.04))
            polys = [dict(gdf=Z, colours=list(zcol), edge="#555555", lw=0.6, alpha=max(fill_op, 0.15),
                          dashed=[("--", Z[~passed])] if theme == "Stage 1 · Suitability index" and (~passed).any() else [])]
            pts, lines = [], []
            if theme == "Stage 2 · Intake suitability":
                P = d["s2pts"] if pts_scope == "All zones" or not focus else d["s2pts"][d["s2pts"].Zone == focus]
                pts.append(dict(gdf=P, colours=list(P.S2_class.map(s2c).fillna("#cccccc")), size=8 if ext_mode == "Focus zone" else 2))
            if show_int and (theme.startswith("Stage 2") or focus):
                I = d["intakes"] if (theme.startswith("Stage 2") and pts_scope == "All zones") or not focus else d["intakes"][d["intakes"].Zone == focus]
                pts.append(dict(gdf=I, colours=pt_cols["Intake"], size=14 if ext_mode == "Focus zone" else 3, edge="white", z=8))
            if show_s3:
                S3p = d["s3pts"] if not focus or theme.startswith("Stage 3") else d["s3pts"][d["s3pts"].Zone == focus]
                S3l = d["pipes"][d["pipes"].Zone.isin(S3p.Zone)]
                lines += [dict(gdf=S3l[S3l.Type.str.contains("Intake")], colour="#1f2a6b"), dict(gdf=S3l[~S3l.Type.str.contains("Intake")], colour="#00441b", ls="--")]
                for t_ in ["Intake", "Outfall", "Landing"]:
                    pts.append(dict(gdf=S3p[S3p.Type == t_], colours=pt_cols[t_], size=40 if t_ != "Landing" else 16, edge="white", z=9))
            for nm, g, c in extras:
                (pts if "Point" in g.geom_type.iloc[0] else lines).append(dict(gdf=g, colours=c, colour=c, size=14))
            leg = [dict(e, ls=e.get("ls", "-")) for e in legend_entries]
            spec = dict(extent=ext, width_in=w_in, title=title if show_title else "", island=d["island"], polygons=polys, lines=lines, points=pts,
                        labels=[(r.geometry.representative_point().x, r.geometry.representative_point().y, r.Zone) for _, r in Z.iterrows()] if show_lab else None,
                        focus=focus, focus_geom=FZ.geometry.iloc[0] if focus else None, villages=V if show_vil else None, all_villages=V,
                        ov_zones=Z[["Zone", "geometry"]], ov_colours=dict(zip(Z.Zone, ov_cols)),
                        show_overview=show_ov and ext_mode == "Focus zone", show_north=show_na, show_scale=show_sc, show_legend=show_leg,
                        pos=dict(overview=pos_ov, north=pos_na, scale=pos_sc, legend=pos_leg),
                        legend=leg, legend_title=leg_title, legend_fs=leg_fs * 0.62, dpi=dpi, format=fmt)
            with st.spinner("Drawing…"):
                st.session_state.print_map = render(spec) + (fmt, focus or "island")
        if "print_map" in st.session_state:
            b, mime, f_, z_ = st.session_state.print_map
            st.download_button(f"Download the print map (.{f_})", b, file_name=f"Tioman_map_{z_}.{f_}", mime=mime, use_container_width=True)
            if f_ == "png": st.image(b, use_container_width=True)
    with e3:
        st.subheader("Data")
        st.download_button("Zones with all results (.geojson)", Z.to_json(), file_name="Tioman_zones_results.geojson", mime="application/geo+json", use_container_width=True)
        st.download_button("Ranking table (.csv)", Z.drop(columns="geometry").to_csv(index=False), file_name="Tioman_zone_table.csv", mime="text/csv", use_container_width=True)
        if focus:
            fp = d["s2pts"][d["s2pts"].Zone == focus].drop(columns="geometry")
            st.download_button(f"Stage 2 points of {focus} (.csv)", fp.to_csv(index=False), file_name=f"Stage2_points_{focus}.csv", mime="text/csv", use_container_width=True)
        st.subheader("Map settings")
        keep = [k for k in st.session_state.keys() if isinstance(k, str) and not k.startswith(("_", "up_", "map", "rank_table", "print_map", "FormSubmitter"))]
        cfgj = json.dumps({k: st.session_state[k] for k in keep if isinstance(st.session_state[k], (str, int, float, bool, list, tuple))}, indent=1, default=list)
        st.download_button("Save these settings (.json)", cfgj, file_name="Tioman_map_settings.json", mime="application/json", use_container_width=True)
        up = st.file_uploader("Load saved settings", type=["json"], key="up_settings")
        if up is not None and st.button("Apply settings", use_container_width=True):
            for k, v in json.load(up).items():
                try: st.session_state[k] = tuple(v) if isinstance(v, list) else v
                except Exception: pass
            st.rerun()

with tab_help:
    st.markdown("""
**1 · Data** – keep the bundled Tioman results (VA1.6) or upload your own layers. Zones can be GeoJSON, GeoPackage, KML, a zipped shapefile, or a CSV
with lon/lat; a zone table in CSV is joined on the zone name. Extra layers of any kind can be added on top, each with its own colour.

**2 · Map content** – choose the theme (Stage 1 SI, one Stage 1 criterion, Stage 2 intake suitability, Stage 3 pairs, or any field), the focus zone,
filters, and which layers to show. Click a zone on the map or a row in the ranking table to focus it; its boundary turns red and the card,
scores and charts on the right follow.

**3 · Layout** – place the title, legend, north arrow, scale bar, overview map and cursor coordinates at any corner. Items in the same corner
are stacked, so nothing overlaps.

**4 · Legend** – rename the legend, change any class colour or label, and add zone counts. The map and the exports use the same colours.

**Export** – the interactive map as one HTML file, a print map (PNG, PDF or SVG, up to 600 dpi) with the same layout, the data, and the map
settings (to reload later).
""")
