"""
app_sanos.py — Análisis de Jugadores Sanos
==========================================
Streamlit app para identificar y comparar jugadores considerados
«sanos» en función de su historial de lesiones y su rendimiento
físico normalizado a 90 minutos.

Temporadas excluidas: 2010/11 y 2011/12 (datos incompletos).
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from io import BytesIO

# ══════════════════════════════════════════════════════════════════════════════
# Configuración de página
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Análisis longevidad",
    page_icon="🩹",
    layout="wide",
    initial_sidebar_state="expanded",
)

# CSS personalizado
st.markdown(
    """
    <style>
    .sano-badge   { background:#d4edda; color:#155724; border-radius:6px;
                    padding:2px 8px; font-size:.85em; font-weight:600; }
    .nosano-badge { background:#f8d7da; color:#721c24; border-radius:6px;
                    padding:2px 8px; font-size:.85em; font-weight:600; }
    [data-testid="metric-container"] { border:1px solid #e0e0e0;
                    border-radius:10px; padding:10px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ══════════════════════════════════════════════════════════════════════════════
# Constantes
# ══════════════════════════════════════════════════════════════════════════════
EXCLUDED_SEASONS = {"Season 2010/2011", "Season 2011/2012"}

STRUCTURAL_KEYWORDS = [
    "cruciate ligament", "anterior cruciate", "posterior cruciate",
    "acl", "lcr", "ligamento cruzado",
    "meniscus", "meniscal", "menisco",
    "fracture", "fractura", "broken",
    "ligament rupture", "torn ligament", "ligament tear",
    "rotura de ligamento", "rotura ligamento",
    "lateral ligament", "medial ligament", "collateral ligament", "ankle ligament",
    "cartilage", "cartílago",
    "achilles", "aquiles", "patellar tendon", "tendón rotuliano",
    "tendon rupture", "rotura de tendón",
    "dislocation", "luxación", "labrum",
]

STRUCT_LABELS = {
    "has_structural": "Lesiones Estructurales (por keywords)",
}

DATA_DIR = Path(__file__).parent / "data"

# ══════════════════════════════════════════════════════════════════════════════
# Exportación a Excel
# ══════════════════════════════════════════════════════════════════════════════
def export_sanos_to_excel(agg_df):
    with BytesIO() as buffer:
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            for sheet, col, col_label in [
                ("Vel_Máxima",    "Vel_Max",       "Vel_Máxima (km/h)"),
                ("Dist_Total_90", "Dist_Total_90", "Dist_Total /90 (m)"),
                ("Dist_Sprint_90","Dist_Sprint_90","Dist_Sprint /90 (m)"),
            ]:
                out = agg_df[["Id_Jugador","Jugador","Edad","Perfil_Fisico",
                               "Temporada_Short","Posicion","Equipo","N_Partidos", col]].copy()
                out.columns = ["ID","Jugador","Edad","Perfil","Temporada",
                                "Posición","Equipo","Partidos", col_label]
                out.to_excel(writer, sheet_name=sheet, index=False)
        buffer.seek(0)
        return buffer.getvalue()


def export_prepost_to_excel(prepost_df):
    with BytesIO() as buffer:
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            for sheet, pre, post, delta, unit in [
                ("PrePost_Vel",    "Vel_pre",   "Vel_post",   "Δ_Vel",   "km/h"),
                ("PrePost_Dist",   "Dist_pre",  "Dist_post",  "Δ_Dist",  "m"),
                ("PrePost_Sprint", "Sprint_pre","Sprint_post","Δ_Sprint", "m"),
            ]:
                base_cols = ["Id_Jugador","Jugador","Edad","Posicion","Lesión",
                             "Fecha lesión","Fecha vuelta","Días baja","N pre","N post"]
                out = prepost_df[base_cols + [pre, post, delta]].copy()
                out.columns = ["ID","Jugador","Edad","Posición","Lesión",
                                "Fecha lesión","Fecha vuelta","Días baja","N pre","N post",
                                f"Pre ({unit})", f"Post ({unit})", f"Δ ({unit})"]
                out.to_excel(writer, sheet_name=sheet, index=False)
        buffer.seek(0)
        return buffer.getvalue()


# ══════════════════════════════════════════════════════════════════════════════
# Carga y preprocesamiento (con caché)
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_data(show_spinner="📂  Cargando datos…")
def load_data():
    mc      = pd.read_excel(DATA_DIR / "MC_historico.xlsx")
    les_raw = pd.read_csv(DATA_DIR / "tm_lesiones_raw.csv")
    les_sum = pd.read_csv(DATA_DIR / "tm_lesiones_summary.csv")
    return mc, les_raw, les_sum


@st.cache_data(show_spinner="⚙️  Preprocesando…")
def preprocess(mc_df, les_raw_df, les_summary_df):
    # ── Excluir temporadas y registros sin minutos ───────────────────────────
    df = mc_df[~mc_df["Temporada"].isin(EXCLUDED_SEASONS)].copy()
    df = df[df["Minutos_Jugados"] > 0].copy()
    df = df[df["Id_Jugador"].notna() & (df["Id_Jugador"] != 0)].copy()

    # ── Nombre unificado por Id_Jugador ──────────────────────────────────────
    nombre_completo = (
        df["Jugador_Nombre"].fillna("").str.strip() + " " +
        df["Jugador_Apellido"].fillna("").str.strip()
    ).str.strip()
    nombre_por_id = {
        iid: nombre_completo[df["Id_Jugador"] == iid].value_counts().index[0]
        for iid in df["Id_Jugador"].unique()
    }
    df["Nombre_Display"] = df["Id_Jugador"].map(nombre_por_id)

    # ── Posición: correcciones manuales + normalización ──────────────────────
    _POS_MANUAL = {
        10854: "Defensa", 88776: "Delantero", 109530: "Defensa",
        169140: "Defensa", 508482: "Delantero", 531943: "Centrocampista",
        564511: "Centrocampista", 597696: "Delantero",
    }
    df["Posicion"] = df.apply(
        lambda r: _POS_MANUAL.get(int(r["Id_Jugador"]), r["Posicion"]), axis=1
    )
    df["Posicion"] = df["Posicion"].replace(0, np.nan).replace("0", np.nan)
    df["Posicion"] = df["Posicion"].map(
        lambda x: {"Medio Centro": "Centrocampista",
                   "Centrocampista de ataque": "Centrocampista"}.get(x, x)
        if pd.notna(x) else np.nan
    )

    # ── Métricas físicas ─────────────────────────────────────────────────────
    df["Vel_Max"]        = df[["Velocidad_Máxima_1P","Velocidad_Máxima_2P"]].max(axis=1).replace(0.0, np.nan)
    df["Dist_Total"]     = df["Distancia_Total_1P"] + df["Distancia_Total_2P"]
    df["Dist_Sprint"]    = df["Distancia_Sprint_>21km/h_1P"] + df["Distancia_Sprint_>21km/h_2P"]
    df["Dist_Total_90"]  = df["Dist_Total"]  / df["Minutos_Jugados"] * 90
    df["Dist_Sprint_90"] = df["Dist_Sprint"] / df["Minutos_Jugados"] * 90

    # ── Temporada y edad ─────────────────────────────────────────────────────
    df["Temporada_Short"] = df["Temporada"].str.replace("Season ", "", regex=False)
    df["Season_Year"]     = df["Temporada_Short"].str[:4].astype(int)
    df["Birth_Year"]      = pd.to_datetime(df["Fecha_Nacimiento_Jugador"], errors="coerce").dt.year
    df["Edad"]            = df["Season_Year"] - df["Birth_Year"]

    # ── Lesiones: keyword-based structural flag ───────────────────────────────
    def is_structural(inj):
        if pd.isna(inj):
            return False
        inj_low = str(inj).lower()
        return any(kw.lower() in inj_low for kw in STRUCTURAL_KEYWORDS)

    pid2id = les_summary_df.set_index("player_id")["Id_Jugador"].to_dict()
    les_ext = les_raw_df.copy()
    les_ext["Id_Jugador"] = les_ext["player_id"].map(pid2id)
    les_valid = (
        les_ext.dropna(subset=["Id_Jugador"])
        .assign(Id_Jugador=lambda x: x["Id_Jugador"].astype(int))
        .query("Id_Jugador != 0")
    )

    injury_by_player = les_valid.groupby("Id_Jugador")["injury"].apply(set).to_dict()

    struct_flags = {
        int(pid): {"has_structural": any(is_structural(inj) for inj in injuries)}
        for pid, injuries in injury_by_player.items()
    }

    injury_history = (
        les_valid[["Id_Jugador","season","injury","from_date","until_date","days_missed"]]
        .assign(Estructural=lambda x: x["injury"].apply(is_structural))
        .rename(columns={
            "season": "Temporada", "injury": "Lesión",
            "from_date": "Desde", "until_date": "Hasta", "days_missed": "Días baja",
        })
    )

    all_injuries = sorted(les_raw_df["injury"].dropna().unique())
    return df, injury_by_player, struct_flags, injury_history, all_injuries


mc, les_raw, les_summary = load_data()
df, injury_by_player, struct_flags, injury_history, all_injuries = preprocess(
    mc, les_raw, les_summary
)


# ══════════════════════════════════════════════════════════════════════════════
# Clasificación de salud
# ══════════════════════════════════════════════════════════════════════════════
def classify_sano(jugador_id, active_struct, extra_set):
    flags = struct_flags.get(int(jugador_id), {})
    if "has_structural" in active_struct and flags.get("has_structural", False):
        return False
    if extra_set:
        if injury_by_player.get(int(jugador_id), set()) & extra_set:
            return False
    return True


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.image(
        "https://upload.wikimedia.org/wikipedia/commons/thumb/1/13/"
        "Football_in_Bloomington%2C_Indiana%2C_2022.jpg/"
        "320px-Football_in_Bloomington%2C_Indiana%2C_2022.jpg",
        use_container_width=True,
    )
    st.title("🔧 Filtros")

    # ── Inclusión de partidos ────────────────────────────────────────────────
    st.subheader("📋 Inclusión de partidos")
    min_min = st.slider("Minutos mínimos por partido", 40, 60, 45, step=1,
        help="Solo partidos en los que el jugador disputó al menos estos minutos.")
    min_matches = st.slider("Partidos mínimos por temporada", 5, 10, 8, step=1,
        help="El jugador debe superar este número de partidos válidos en la temporada.")
    _max_seasons = len(sorted(df["Temporada_Short"].unique()))
    min_seasons = st.slider("Temporadas mínimas por jugador", 1, _max_seasons, 3, step=1,
        help="Solo jugadores con al menos X temporadas dentro de los filtros activos.")

    # ── Rango de edad ────────────────────────────────────────────────────────
    _age_min = int(df["Edad"].dropna().min())
    _age_max = int(df["Edad"].dropna().max())
    age_range = st.slider("Rango de edad", _age_min, _age_max, (_age_min, _age_max), step=1,
        help="Solo se incluyen partidos donde el jugador tenía entre estas edades.")

    st.divider()

    # ── Lesiones a excluir ───────────────────────────────────────────────────
    st.subheader("🚫 Lesiones a excluir")
    st.caption("Jugadores con estas lesiones → NO SANOS.")
    st.markdown("**Categorías estructurales**")
    active_struct = []
    for i, (key, label) in enumerate(STRUCT_LABELS.items()):
        if st.checkbox(label, value=True, key=f"chk_{key}"):
            active_struct.append(key)

    with st.expander("🔬 Keywords de clasificación estructural"):
        st.markdown("\n".join(f"- `{kw}`" for kw in STRUCTURAL_KEYWORDS))

    st.markdown("**Lesiones individuales adicionales**")
    extra_injuries = st.multiselect("Añadir / quitar lesiones", options=all_injuries,
        default=[], placeholder="Buscar y seleccionar…")
    extra_set = set(extra_injuries)

    st.divider()

    # ── Estadístico ──────────────────────────────────────────────────────────
    st.subheader("📐 Estadístico por temporada")
    stat_option = st.radio("Agregación de métricas físicas",
        ["P90","P95","Media","Mediana"], index=0, horizontal=True)

    st.divider()

    # ── Vista y filtros adicionales ──────────────────────────────────────────
    st.subheader("👁️ Vista")
    only_sanos = st.toggle("Mostrar solo jugadores SANOS", value=True)

    st.divider()
    st.subheader("🏟️ Filtros adicionales")
    all_seasons   = sorted(df["Temporada_Short"].unique())
    default_seasons = [s for s in all_seasons if s != "2009/2010"]
    sel_seasons   = st.multiselect("Temporadas", all_seasons, default=default_seasons)
    all_positions = [p for p in sorted(df["Posicion"].dropna().unique())
                     if p and str(p).strip() not in ("", "0")]
    sel_positions = st.multiselect("Posiciones", all_positions,
        default=[p for p in all_positions if p != "Portero"])
    sel_teams     = st.multiselect("Equipos", sorted(df["Equipo"].dropna().unique()), default=[])


# ══════════════════════════════════════════════════════════════════════════════
# PIPELINE
# ══════════════════════════════════════════════════════════════════════════════
_STAT_FUNC = {
    "P90": lambda x: x.quantile(0.90), "P95": lambda x: x.quantile(0.95),
    "Media": "mean", "Mediana": "median",
}
stat_func   = _STAT_FUNC[stat_option]
stat_suffix = stat_option

# 1. Filtros de contexto
season_mask   = df["Temporada_Short"].isin(sel_seasons) if sel_seasons else True
position_mask = df["Posicion"].isin(sel_positions)      if sel_positions else True
team_mask     = df["Equipo"].isin(sel_teams)             if sel_teams else True
minutes_mask  = df["Minutos_Jugados"] >= min_min
age_mask      = df["Edad"].between(age_range[0], age_range[1])

df_work = df[minutes_mask & season_mask & position_mask & team_mask & age_mask].copy()

# 2. Agregar por jugador-temporada
grp = df_work.groupby(["Id_Jugador","Temporada_Short"], as_index=False)

agg_base = grp.agg(
    Jugador    =("Nombre_Display","first"),
    Posicion   =("Posicion","first"),
    Equipo     =("Equipo","first"),
    N_Partidos =("Minutos_Jugados","count"),
    Min_Totales=("Minutos_Jugados","sum"),
    Edad       =("Edad","median"),
)
agg_metrics = grp[["Id_Jugador","Temporada_Short","Vel_Max","Dist_Total_90","Dist_Sprint_90"]].agg(
    {"Vel_Max": stat_func, "Dist_Total_90": stat_func, "Dist_Sprint_90": stat_func}
).reset_index()
agg = agg_base.merge(agg_metrics, on=["Id_Jugador","Temporada_Short"])

# 3. Filtros de mínimos
agg = agg[agg["N_Partidos"] >= min_matches].copy()
player_n_temps     = agg.groupby("Id_Jugador")["Temporada_Short"].nunique()
agg["N_Temporadas"] = agg["Id_Jugador"].map(player_n_temps)
agg = agg[agg["N_Temporadas"] >= min_seasons].copy()

# 4. Clasificación salud y perfil físico
agg["Sano"]   = agg["Id_Jugador"].apply(lambda x: classify_sano(x, active_struct, extra_set))
agg["Estado"] = agg["Sano"].map({True: "✅ Sano", False: "❌ No Sano"})

vel_thr    = agg["Vel_Max"].quantile(0.75)
dist_thr   = agg["Dist_Total_90"].quantile(0.75)
sprint_thr = agg["Dist_Sprint_90"].quantile(0.75)

def physical_profile(row):
    v, d, s = row["Vel_Max"], row["Dist_Total_90"], row["Dist_Sprint_90"]
    if pd.isna(v) or pd.isna(d) or pd.isna(s):
        return "Indefinido"
    if (v >= vel_thr or s >= sprint_thr) and d >= dist_thr:
        return "Híbrido"
    if v >= vel_thr or s >= sprint_thr:
        return "Velocista"
    if d >= dist_thr:
        return "Resistente"
    return "Intermedio"

agg["Perfil_Fisico"] = agg.apply(physical_profile, axis=1)

# 5. Display subset
display_df = agg[agg["Sano"]].copy() if only_sanos else agg.copy()

# KPIs
total_jug   = agg["Id_Jugador"].nunique() if not agg.empty else 0
n_sanos     = agg[agg["Sano"]]["Id_Jugador"].nunique() if not agg.empty and agg["Sano"].any() else 0
pct_sanos   = n_sanos / total_jug * 100 if total_jug > 0 else 0


# ══════════════════════════════════════════════════════════════════════════════
# CABECERA
# ══════════════════════════════════════════════════════════════════════════════
st.title("⚽ Análisis longevidad")
st.markdown(
    f"Rendimiento físico normalizado a **90 min** · estadístico: **{stat_option}**. "
    "Temporadas **2010/11** y **2011/12** excluidas. "
    "Jugadores sin historial de lesiones → **sanos por defecto**."
)

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total jugadores", total_jug)
k2.metric("Jugadores SANOS", n_sanos, f"{pct_sanos:.1f} %")
k3.metric("Registros visibles", len(display_df))
k4.metric("Temporadas activas", len(sel_seasons) if sel_seasons else len(all_seasons))
k5.metric(f"Vel. Máx. {stat_option} (sanos)",
    f"{agg.loc[agg['Sano'],'Vel_Max'].mean():.1f} km/h"
    if not agg.empty and agg["Sano"].any() else "—")

st.divider()

# ══════════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════════
tab_tabla, tab_dist, tab_evol, tab_jugador, tab_prepost = st.tabs([
    "📋 Tabla de jugadores", "📊 Distribuciones", "📈 Evolución temporal",
    "🔍 Jugador individual", "🏥 Pre/Post Lesión",
])


# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 — TABLA
# ─────────────────────────────────────────────────────────────────────────────
with tab_tabla:
    if display_df.empty:
        st.warning("⚠️ No hay datos con los filtros actuales.")
    else:
        col_vel    = f"Vel. Máx. [{stat_suffix}] (km/h)"
        col_dist   = f"Dist. Total [{stat_suffix}] /90 (m)"
        col_sprint = f"Dist. >21 km/h [{stat_suffix}] /90 (m)"

        sort_options = {
            col_dist: "Dist_Total_90", col_sprint: "Dist_Sprint_90",
            col_vel: "Vel_Max", "Nº Partidos": "N_Partidos",
            "Jugador": "Jugador", "Temporada": "Temporada_Short",
        }

        c_sort, c_asc, c_dl = st.columns([2, 1, 1])
        sort_label = c_sort.selectbox("Ordenar por", list(sort_options.keys()))
        ascending  = c_asc.selectbox("Orden", ["Descendente","Ascendente"]) == "Ascendente"

        sort_col = (sort_label if sort_label in ["Jugador","Temporada_Short"]
                    else list(sort_options.values())[list(sort_options.keys()).index(sort_label)])

        table_df = (
            display_df[["Id_Jugador","Jugador","Edad","Perfil_Fisico","Temporada_Short",
                         "Posicion","Equipo","N_Partidos","Min_Totales",
                         "Vel_Max","Dist_Total_90","Dist_Sprint_90","Estado"]]
            .sort_values(sort_col, ascending=ascending)
            .rename(columns={
                "Id_Jugador":"ID", "Temporada_Short":"Temporada",
                "N_Partidos":"Partidos", "Min_Totales":"Min Totales",
                "Perfil_Fisico":"Perfil",
                "Vel_Max": col_vel, "Dist_Total_90": col_dist, "Dist_Sprint_90": col_sprint,
            })
            .round({col_vel:1, col_dist:0, col_sprint:0})
        )
        table_df["Min Totales"] = table_df["Min Totales"].round(0).astype(int, errors="ignore")

        st.dataframe(table_df, use_container_width=True, hide_index=True, height=520,
            column_config={
                "ID":       st.column_config.NumberColumn(format="%d", width="small"),
                col_vel:    st.column_config.NumberColumn(format="%.1f km/h"),
                col_dist:   st.column_config.NumberColumn(format="%.0f m"),
                col_sprint: st.column_config.NumberColumn(format="%.0f m"),
            })

        csv = table_df.to_csv(index=False).encode("utf-8")
        c_dl.download_button("⬇️ Descargar CSV", csv, "jugadores_sanos.csv", "text/csv",
            use_container_width=True)
        c_dl.download_button("📊 Descargar Excel", export_sanos_to_excel(display_df),
            "jugadores_sanos.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — DISTRIBUCIONES
# ─────────────────────────────────────────────────────────────────────────────
with tab_dist:
    if agg.empty:
        st.warning("No hay datos suficientes.")
    else:
        METRIC_META = {
            "Dist_Total_90":  ("Distancia Total / 90 min",    "m"),
            "Dist_Sprint_90": ("Distancia >21 km/h / 90 min", "m"),
            "Vel_Max":        ("Velocidad Máxima",             "km/h"),
        }
        col_metric = st.radio("Variable física", list(METRIC_META.keys()),
            format_func=lambda x: f"{METRIC_META[x][0]} ({METRIC_META[x][1]})", horizontal=True)
        metric_label, metric_unit = METRIC_META[col_metric]
        plot_df = agg.dropna(subset=[col_metric]).copy()

        ch1, ch2 = st.columns(2)
        # Histograma sanos vs no sanos
        fig_hist = px.histogram(plot_df, x=col_metric, color="Estado",
            barmode="overlay", opacity=0.72, nbins=45,
            color_discrete_map={"✅ Sano":"#2ecc71","❌ No Sano":"#e74c3c"},
            labels={col_metric: f"{metric_label} ({metric_unit})"},
            title=f"Distribución: {metric_label}", template="plotly_white")
        fig_hist.update_layout(legend_title_text="Estado")
        ch1.plotly_chart(fig_hist, use_container_width=True)

        # Violin por posición (sanos)
        fig_violin = px.violin(plot_df[plot_df["Sano"]].dropna(subset=[col_metric]),
            x="Posicion", y=col_metric, box=True, color="Posicion",
            labels={col_metric: f"{metric_label} ({metric_unit})", "Posicion":"Posición"},
            title=f"{metric_label} por Posición (sanos)", template="plotly_white")
        fig_violin.update_layout(showlegend=False)
        ch2.plotly_chart(fig_violin, use_container_width=True)

        # Box por grupos de edad
        age_df = plot_df[plot_df["Sano"] & plot_df["Edad"].notna()].copy()
        if not age_df.empty:
            age_bins   = [18, 22, 25, 28, 31, 36]
            age_labels = ["18-21","22-24","25-27","28-30","31-35"]
            age_df["Grupo edad"] = pd.cut(age_df["Edad"], bins=age_bins,
                labels=age_labels, right=False, include_lowest=True)
            fig_ag = px.box(age_df.dropna(subset=["Grupo edad"]),
                x="Grupo edad", y=col_metric, color="Grupo edad", points="outliers",
                category_orders={"Grupo edad": age_labels},
                labels={"Grupo edad":"Grupo de edad", col_metric:f"{metric_label} ({metric_unit})"},
                title=f"{metric_label} por grupos de edad (sanos)", template="plotly_white")
            fig_ag.update_layout(showlegend=False)
            st.plotly_chart(fig_ag, use_container_width=True)

        # Estadísticos descriptivos
        st.subheader("Estadísticos descriptivos")
        desc_labels = {"Vel_Max":"Vel. Máx. (km/h)","Dist_Total_90":"Dist. Total /90 (m)",
                       "Dist_Sprint_90":"Dist. >21 km/h /90 (m)"}
        for estado, grp_e in agg.groupby("Estado"):
            with st.expander(f"{estado}  ({len(grp_e)} registros)", expanded=True):
                desc = (grp_e[["Vel_Max","Dist_Total_90","Dist_Sprint_90"]]
                    .rename(columns=desc_labels).describe()
                    .loc[["count","mean","std","min","25%","50%","75%","max"]].round(1))
                st.dataframe(desc, use_container_width=True)

        # Scatter Dist Total vs Sprint
        st.subheader("Relación Dist. Total vs Dist. Sprint (>21 km/h)")
        sc_df = agg.dropna(subset=["Dist_Total_90","Dist_Sprint_90"]).copy()
        fig_sc = px.scatter(sc_df, x="Dist_Total_90", y="Dist_Sprint_90", color="Estado",
            color_discrete_map={"✅ Sano":"#2ecc71","❌ No Sano":"#e74c3c"},
            opacity=0.6, hover_data=["Jugador","Temporada_Short","Posicion"],
            labels={"Dist_Total_90":"Dist. Total /90 (m)","Dist_Sprint_90":"Dist. >21 km/h /90 (m)"},
            template="plotly_white", title="Distancia Total vs Distancia Sprint")
        st.plotly_chart(fig_sc, use_container_width=True)

        # ── Variables físicas por edad ─────────────────────────────────────
        st.divider()
        st.subheader(f"📅 Variables físicas por edad — jugadores SANOS ({stat_option})")
        age_data = agg[agg["Sano"]].dropna(subset=["Edad"]).copy()
        age_data["Edad"] = age_data["Edad"].astype(int)

        if not age_data.empty:
            ap_col, as_col = st.columns(2)
            age_pos_filter = ap_col.multiselect("Filtrar posición",
                sorted(age_data["Posicion"].dropna().unique()),
                default=sorted(age_data["Posicion"].dropna().unique()), key="age_pos")
            split_by_pos = as_col.toggle("Separar por posición", value=False, key="age_split")

            if age_pos_filter:
                age_data = age_data[age_data["Posicion"].isin(age_pos_filter)]

            grp_age_cols = ["Edad","Posicion"] if split_by_pos else ["Edad"]
            age_agg = (age_data.dropna(subset=["Dist_Total_90","Dist_Sprint_90"])
                .groupby(grp_age_cols)[["Vel_Max","Dist_Total_90","Dist_Sprint_90"]]
                .agg(stat_func).reset_index().sort_values("Edad"))
            valid_ages = age_data.groupby("Edad").size().pipe(lambda s: s[s >= 3]).index
            age_agg = age_agg[age_agg["Edad"].isin(valid_ages)]

            METRICS_AGE = {
                "Dist_Total_90":  ("Dist. Total /90 (m)",     "#2ecc71"),
                "Dist_Sprint_90": ("Dist. >21 km/h /90 (m)", "#e67e22"),
                "Vel_Max":        ("Vel. Máxima (km/h)",      "#3498db"),
            }
            for metric, (label, color) in METRICS_AGE.items():
                sub = age_agg.dropna(subset=[metric])
                if sub.empty:
                    continue
                if split_by_pos:
                    fig_age = px.line(sub, x="Edad", y=metric, color="Posicion", markers=True,
                        labels={"Edad":"Edad (años)", metric:f"{label} [{stat_option}]"},
                        title=f"{label} por edad [{stat_option}]", template="plotly_white")
                else:
                    age_clean = age_data.dropna(subset=[metric])
                    fig_age = px.box(age_clean, x="Edad", y=metric, points="outliers",
                        color_discrete_sequence=[color],
                        labels={"Edad":"Edad (años)", metric: label},
                        title=f"{label} por edad — jugadores sanos", template="plotly_white",
                        category_orders={"Edad": sorted(age_clean["Edad"].unique())})
                    n_per_age = age_clean.groupby("Edad").size()
                    fig_age.add_trace(go.Bar(x=n_per_age.index, y=n_per_age.values,
                        name="N jugadores", yaxis="y2",
                        marker_color="rgba(150,150,150,0.3)"))
                    fig_age.update_layout(
                        yaxis2=dict(overlaying="y", side="right", showgrid=False,
                                    title="N jugadores", tickfont=dict(color="gray")),
                        hovermode="x unified")
                st.plotly_chart(fig_age, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 — EVOLUCIÓN TEMPORAL
# ─────────────────────────────────────────────────────────────────────────────
with tab_evol:
    if agg.empty:
        st.warning("No hay datos suficientes.")
    else:
        METRIC_META2 = {
            "Dist_Total_90":  "Dist. Total /90 (m)",
            "Dist_Sprint_90": "Dist. >21 km/h /90 (m)",
            "Vel_Max":        "Vel. Máxima (km/h)",
        }
        em1, em2 = st.columns(2)
        sel_metric_ev    = em1.selectbox("Métrica", list(METRIC_META2.keys()),
            format_func=lambda x: METRIC_META2[x], key="ev_metric")
        group_by_estado  = em2.toggle("Separar sanos / no sanos", value=True)

        grp_cols = ["Temporada_Short","Estado"] if group_by_estado else ["Temporada_Short"]
        temp_df  = (agg.dropna(subset=[sel_metric_ev])
            .groupby(grp_cols)[sel_metric_ev].agg(["mean","std","count"]).reset_index())

        cmap = {"✅ Sano":"#2ecc71","❌ No Sano":"#e74c3c"}
        fig_line = (px.line(temp_df, x="Temporada_Short", y="mean",
                color="Estado" if group_by_estado else None, markers=True,
                color_discrete_map=cmap if group_by_estado else None,
                error_y="std",
                labels={"mean": METRIC_META2[sel_metric_ev], "Temporada_Short":"Temporada"},
                title=f"Evolución temporal — {METRIC_META2[sel_metric_ev]}",
                template="plotly_white"))
        fig_line.update_layout(xaxis_tickangle=-45, legend_title_text="Estado")
        st.plotly_chart(fig_line, use_container_width=True)

        st.subheader(f"Mapa de calor por posición (sanos) — {METRIC_META2[sel_metric_ev]}")
        heat_df = (agg[agg["Sano"]].dropna(subset=[sel_metric_ev,"Posicion"])
            .groupby(["Temporada_Short","Posicion"])[sel_metric_ev].mean().reset_index()
            .pivot(index="Posicion", columns="Temporada_Short", values=sel_metric_ev))
        if not heat_df.empty:
            fig_heat = px.imshow(heat_df.round(0), color_continuous_scale="YlGn",
                text_auto=True, aspect="auto",
                labels={"color": METRIC_META2[sel_metric_ev]}, template="plotly_white")
            fig_heat.update_layout(xaxis_title="Temporada", yaxis_title="Posición")
            st.plotly_chart(fig_heat, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# TAB 4 — JUGADOR INDIVIDUAL
# ─────────────────────────────────────────────────────────────────────────────
with tab_jugador:
    player_names = sorted(display_df["Jugador"].dropna().unique())
    if not player_names:
        st.info("No hay jugadores con los filtros actuales.")
    else:
        search_col, _ = st.columns([2, 3])
        sel_player   = search_col.selectbox("Seleccionar jugador", player_names)
        player_data  = display_df[display_df["Jugador"] == sel_player].sort_values("Temporada_Short")
        first        = player_data.iloc[0]
        player_id    = int(first["Id_Jugador"])

        badge = ('<span class="sano-badge">✅ SANO</span>' if first["Sano"]
                 else '<span class="nosano-badge">❌ NO SANO</span>')
        st.markdown(f"## {sel_player} &nbsp; {badge}", unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        c1.metric("Posición", first["Posicion"])
        c2.metric("Último equipo", first["Equipo"])
        c3.metric("Temporadas en el análisis", len(player_data))

        st.markdown(f"**Promedios históricos (partidos ≥ {min_min} min)**")
        m1, m2, m3 = st.columns(3)
        m1.metric("Vel. Máxima media",
            f"{player_data['Vel_Max'].mean():.1f} km/h" if player_data["Vel_Max"].notna().any() else "Sin dato")
        m2.metric("Dist. Total /90",   f"{player_data['Dist_Total_90'].mean():.0f} m")
        m3.metric("Dist. Sprint /90",  f"{player_data['Dist_Sprint_90'].mean():.0f} m")

        fig_ind = go.Figure()
        for metric, color, label in [
            ("Vel_Max","#3498db","Vel. Máx. (km/h)"),
            ("Dist_Total_90","#2ecc71","Dist. Total /90 (m)"),
            ("Dist_Sprint_90","#e67e22","Dist. >21 km/h /90 (m)"),
        ]:
            sub = player_data[["Temporada_Short",metric]].dropna()
            if not sub.empty:
                fig_ind.add_trace(go.Scatter(x=sub["Temporada_Short"], y=sub[metric],
                    name=label, mode="lines+markers",
                    line=dict(color=color, width=2), marker=dict(size=7)))
        fig_ind.update_layout(title=f"Evolución temporal — {sel_player}",
            template="plotly_white", xaxis_title="Temporada", yaxis_title="Valor",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
        st.plotly_chart(fig_ind, use_container_width=True)

        st.subheader("Detalle por temporada")
        st.dataframe(
            player_data[["Edad","Temporada_Short","Equipo","N_Partidos","Min_Totales",
                          "Vel_Max","Dist_Total_90","Dist_Sprint_90"]]
            .rename(columns={"Temporada_Short":"Temporada","N_Partidos":"Partidos",
                              "Min_Totales":"Min Totales","Vel_Max":"Vel. Máx. (km/h)",
                              "Dist_Total_90":"Dist. Total /90 (m)","Dist_Sprint_90":"Dist. >21 km/h /90 (m)"})
            .round({"Vel. Máx. (km/h)":1,"Dist. Total /90 (m)":0,"Dist. >21 km/h /90 (m)":0}),
            use_container_width=True, hide_index=True)

        st.subheader("Historial de lesiones")
        player_inj = injury_history[injury_history["Id_Jugador"] == player_id].drop(columns="Id_Jugador")
        if player_inj.empty:
            st.success("✅ No se han encontrado lesiones registradas.")
        else:
            st.dataframe(player_inj.sort_values("Desde", ascending=False),
                use_container_width=True, hide_index=True,
                column_config={
                    "Estructural": st.column_config.CheckboxColumn(disabled=True),
                    "Días baja":   st.column_config.NumberColumn(format="%d días"),
                })


# ─────────────────────────────────────────────────────────────────────────────
# TAB 5 — PRE / POST LESIÓN
# ─────────────────────────────────────────────────────────────────────────────
with tab_prepost:
    st.markdown(
        "Compara el rendimiento de jugadores **NO SANOS** antes y después de su lesión. "
        f"Estadístico activo: **{stat_option}**."
    )
    no_sano_ids = agg.loc[~agg["Sano"], "Id_Jugador"].unique()

    if len(no_sano_ids) == 0:
        st.info("No hay jugadores NO SANOS con los filtros actuales.")
    else:
        pp1, pp2 = st.columns(2)
        n_pre  = pp1.slider("Últimos N partidos ANTES de la lesión",  5, 40, 15, key="n_pre")
        n_post = pp2.slider("Primeros N partidos DESPUÉS de la vuelta", 5, 40, 15, key="n_post")

        inj_hist = injury_history.copy()
        inj_hist["Desde_dt"] = pd.to_datetime(inj_hist["Desde"], errors="coerce")
        inj_hist["Hasta_dt"] = pd.to_datetime(inj_hist["Hasta"],  errors="coerce")

        df_all = df[df["Minutos_Jugados"] >= min_min].copy()
        df_all["Fecha_Partido"] = pd.to_datetime(df_all["Fecha_Partido"], errors="coerce")

        def get_injury_split(pid):
            sub = inj_hist[inj_hist["Id_Jugador"] == pid].dropna(subset=["Desde_dt"])
            if sub.empty:
                return None, None, "—"
            cands = pd.DataFrame()
            if active_struct:
                cands = pd.concat([cands, sub[sub["Estructural"]]])
            if extra_set:
                cands = pd.concat([cands, sub[sub["Lesión"].isin(extra_set)]])
            cands = cands.drop_duplicates()
            if cands.empty:
                cands = sub
            row = cands.loc[cands["Desde_dt"].idxmin()]
            return row["Desde_dt"], row["Hasta_dt"], row["Lesión"]

        def apply_stat_s(s):
            s = s.dropna()
            if s.empty:
                return np.nan
            return {"P90": float(s.quantile(0.90)), "P95": float(s.quantile(0.95)),
                    "Media": float(s.mean()), "Mediana": float(s.median())}[stat_option]

        records = []
        for pid in no_sano_ids:
            inj_date, ret_date, inj_name = get_injury_split(int(pid))
            if inj_date is None:
                continue
            dias_baja = (ret_date - inj_date).days if pd.notna(ret_date) else None
            pm  = df_all[df_all["Id_Jugador"] == pid].sort_values("Fecha_Partido")
            pre = pm[pm["Fecha_Partido"] < inj_date].tail(n_pre)
            post_start = ret_date if pd.notna(ret_date) else inj_date
            post = pm[pm["Fecha_Partido"] > post_start].head(n_post)
            jname = agg.loc[agg["Id_Jugador"]==pid,"Jugador"].iloc[0] if (agg["Id_Jugador"]==pid).any() else str(pid)
            rec = {
                "Id_Jugador": pid,
                "Jugador":    jname,
                "Edad":   agg.loc[agg["Id_Jugador"]==pid,"Edad"].iloc[0] if (agg["Id_Jugador"]==pid).any() else None,
                "Posicion":   agg.loc[agg["Id_Jugador"]==pid,"Posicion"].iloc[0] if (agg["Id_Jugador"]==pid).any() else "—",
                "Lesión":     inj_name,
                "Fecha lesión": inj_date.date(),
                "Fecha vuelta": ret_date.date() if pd.notna(ret_date) else None,
                "Días baja":  int(dias_baja) if dias_baja is not None else None,
                "N pre": len(pre), "N post": len(post),
                "Vel_pre":    apply_stat_s(pre["Vel_Max"]),
                "Dist_pre":   apply_stat_s(pre["Dist_Total_90"]),
                "Sprint_pre": apply_stat_s(pre["Dist_Sprint_90"]),
                "Vel_post":    apply_stat_s(post["Vel_Max"]),
                "Dist_post":   apply_stat_s(post["Dist_Total_90"]),
                "Sprint_post": apply_stat_s(post["Dist_Sprint_90"]),
            }
            for base in ["Vel","Dist","Sprint"]:
                pv, pov = rec[f"{base}_pre"], rec[f"{base}_post"]
                rec[f"Δ_{base}"] = (pov - pv) if (pd.notna(pv) and pd.notna(pov)) else np.nan
            records.append(rec)

        if not records:
            st.warning("No se encontraron fechas de lesión para los jugadores NO SANOS.")
        else:
            prepost_df = pd.DataFrame(records)
            METRIC_PP  = {
                "Dist_Total /90":   ("Dist_pre",   "Dist_post",   "Δ_Dist",   "m"),
                "Dist >21km/h /90": ("Sprint_pre", "Sprint_post", "Δ_Sprint", "m"),
                "Vel. Máxima":      ("Vel_pre",    "Vel_post",    "Δ_Vel",    "km/h"),
            }
            sel_pp = st.radio("Métrica", list(METRIC_PP.keys()), horizontal=True, key="pp_metric")
            col_pre, col_post, col_delta, unit = METRIC_PP[sel_pp]

            valid = prepost_df.dropna(subset=[col_pre, col_post])
            kp1, kp2, kp3, kp4 = st.columns(4)
            kp1.metric("Jugadores analizados", len(prepost_df))
            kp2.metric(f"PRE [{stat_option}]",  f"{valid[col_pre].mean():.1f} {unit}"  if not valid.empty else "—")
            kp3.metric(f"POST [{stat_option}]", f"{valid[col_post].mean():.1f} {unit}" if not valid.empty else "—")
            dm = valid[col_delta].mean()
            kp4.metric("Δ medio", f"{dm:+.1f} {unit}" if pd.notna(dm) else "—",
                delta=f"{dm:+.1f}" if pd.notna(dm) else None)

            st.divider()
            sc_col, bar_col = st.columns(2)
            with sc_col:
                if not valid.empty:
                    ax_min = valid[[col_pre,col_post]].min().min() * 0.95
                    ax_max = valid[[col_pre,col_post]].max().max() * 1.05
                    fig_sc = px.scatter(valid, x=col_pre, y=col_post, color="Posicion",
                        hover_data=["Jugador","Lesión","Fecha lesión"],
                        labels={col_pre: f"PRE [{stat_option}] ({unit})",
                                col_post: f"POST [{stat_option}] ({unit})"},
                        title=f"Pre vs Post — {sel_pp} ({stat_option})", template="plotly_white")
                    fig_sc.add_shape(type="line", x0=ax_min, y0=ax_min, x1=ax_max, y1=ax_max,
                        line=dict(color="gray", dash="dash", width=1))
                    fig_sc.add_annotation(x=ax_max, y=ax_max, text="sin cambio",
                        showarrow=False, font=dict(color="gray", size=10), xshift=-30)
                    st.plotly_chart(fig_sc, use_container_width=True)

            with bar_col:
                bar_data = valid.dropna(subset=[col_delta]).sort_values(col_delta)
                if not bar_data.empty:
                    fig_bar = px.bar(bar_data, x=col_delta, y="Jugador", orientation="h",
                        color=col_delta,
                        color_continuous_scale=["#e74c3c","#f39c12","#2ecc71"],
                        labels={col_delta: f"Δ {unit}", "Jugador":""},
                        title=f"Cambio post − pre ({sel_pp})", template="plotly_white",
                        height=max(300, len(bar_data)*22))
                    fig_bar.update_layout(coloraxis_showscale=False,
                        yaxis=dict(tickfont=dict(size=10)))
                    st.plotly_chart(fig_bar, use_container_width=True)

            st.subheader("Tabla completa")
            show_cols = {
                "Id_Jugador":"ID","Jugador":"Jugador","Edad":"Edad","Posicion":"Posición",
                "Lesión":"Lesión","Fecha lesión":"Fecha lesión","Fecha vuelta":"Vuelta",
                "Días baja":"Días baja","N pre":"N pre","N post":"N post",
                col_pre: f"PRE [{stat_option}] ({unit})",
                col_post: f"POST [{stat_option}] ({unit})",
                col_delta: f"Δ ({unit})",
            }
            tbl = (prepost_df[list(show_cols.keys())].rename(columns=show_cols)
                .sort_values(f"Δ ({unit})")
                .round({f"PRE [{stat_option}] ({unit})":1,
                        f"POST [{stat_option}] ({unit})":1, f"Δ ({unit})":1}))
            st.dataframe(tbl, use_container_width=True, hide_index=True,
                column_config={f"Δ ({unit})": st.column_config.NumberColumn(format="%.1f",
                    help="Positivo = mejora; negativo = descenso.")})

            dl1, dl2 = st.columns(2)
            dl1.download_button("⬇️ Descargar CSV", tbl.to_csv(index=False).encode("utf-8"),
                "pre_post_lesion.csv", "text/csv")
            dl2.download_button("📊 Descargar Excel", export_prepost_to_excel(prepost_df),
                "pre_post_lesion.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


# ══════════════════════════════════════════════════════════════════════════════
# PIE DE PÁGINA
# ══════════════════════════════════════════════════════════════════════════════
st.divider()
st.caption(
    "📌 **Notas metodológicas:** Temporadas 2010/11 y 2011/12 excluidas. "
    "Velocidad máxima: mayor valor de 1P y 2P; 0 → dato ausente. "
    "Distancias normalizadas: valor_partido / minutos × 90. "
    "Lesiones estructurales detectadas por keywords. "
    "Jugadores sin lesiones registradas → sanos por defecto. "
    "Fuente: MC Histórico + Transfermarkt."
)