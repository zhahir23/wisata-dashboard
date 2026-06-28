# -*- coding: utf-8 -*-
"""Streamlit dashboard for wisata review analysis."""

import io
import os
import re
from collections import Counter
from datetime import datetime

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score)
from sklearn.metrics.pairwise import cosine_similarity
from wordcloud import WordCloud

try:
    from streamlit_option_menu import option_menu
except ImportError:
    option_menu = None


def load_data():
    print("=" * 50)
    from pathlib import Path
    import os

    print("Current Working Directory :", os.getcwd())
    print("Script Directory          :", Path(__file__).resolve().parent)
    print(
        "hasil_akhir_wisata.csv    :",
        (Path(__file__).resolve().parent / "hasil_akhir_wisata.csv").exists(),
    )
    print(
        "wisata_dataset.csv        :",
        (Path(__file__).resolve().parent / "wisata_dataset.csv").exists(),
    )
    print("=" * 50)

    base_dir = Path(__file__).resolve().parent

    candidates = [
        base_dir / "hasil_akhir_wisata.csv",
        base_dir / "wisata_dataset.csv",
    ]

    for file_path in candidates:
        if file_path.exists():
            return pd.read_csv(file_path)

    raise FileNotFoundError(
        "Tidak ada dataset yang ditemukan.\n"
        + "\n".join(str(p) for p in candidates)
    )



def clean_text(text: str) -> str:
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def build_similarity_graph(df: pd.DataFrame, threshold: float = 0.2) -> nx.Graph:
    place_text = df.groupby("place")["clean_comment"].apply(
        lambda x: " ".join(x.dropna().astype(str))
    )
    if place_text.empty:
        return nx.Graph()

    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(place_text)
    sim = cosine_similarity(X)
    places = place_text.index.tolist()

    G = nx.Graph()
    for place in places:
        G.add_node(place)

    for i in range(len(places)):
        for j in range(i + 1, len(places)):
            if sim[i, j] > threshold:
                G.add_edge(places[i], places[j], weight=float(sim[i, j]))

    return G


def build_network_plotly(G: nx.Graph, cluster_map=None):
    fig = go.Figure()
    if len(G) == 0:
        fig.add_annotation(
            text="Tidak ada graph untuk ditampilkan.",
            xref="paper",
            yref="paper",
            showarrow=False,
            font=dict(size=18, color="white"),
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0B1120",
            plot_bgcolor="#0B1120",
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
        )
        return fig

    pos = nx.spring_layout(G, seed=42, k=0.8)
    edge_x, edge_y = [], []
    for u, v in G.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        mode="lines",
        line=dict(width=1, color="rgba(255,255,255,0.18)"),
        hoverinfo="none",
    )

    degree = nx.degree_centrality(G)
    betweenness = nx.betweenness_centrality(G, normalized=True)
    closeness = nx.closeness_centrality(G)
    try:
        eigenvector = nx.eigenvector_centrality_numpy(G)
    except Exception:
        eigenvector = {node: 0.0 for node in G.nodes()}

    cluster_values = sorted({cluster_map.get(node, "0") for node in G.nodes()}) if cluster_map else ["0"]
    palette = px.colors.qualitative.T10
    color_map = {cluster: palette[i % len(palette)] for i, cluster in enumerate(cluster_values)}

    node_x, node_y, node_text, node_color, node_size = [], [], [], [], []
    for node in G.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
        cluster_label = cluster_map.get(node, "0") if cluster_map else "0"
        node_color.append(color_map.get(cluster_label, palette[0]))
        node_size.append(25 + degree[node] * 120)
        node_text.append(
            f"<b>{node}</b><br>Degree: {degree[node]:.3f}<br>Betweenness: {betweenness[node]:.3f}<br>Closeness: {closeness[node]:.3f}<br>Eigenvector: {eigenvector[node]:.3f}"
        )

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        text=[node for node in G.nodes()],
        textposition="top center",
        hoverinfo="text",
        hovertext=node_text,
        marker=dict(
            size=node_size,
            color=node_color,
            line=dict(width=1, color="#0B1120"),
        ),
    )

    fig.add_trace(edge_trace)
    fig.add_trace(node_trace)
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0B1120",
        plot_bgcolor="#0B1120",
        margin=dict(l=20, r=20, t=20, b=20),
        hovermode="closest",
    )
    fig.update_xaxes(showgrid=False, zeroline=False, visible=False)
    fig.update_yaxes(showgrid=False, zeroline=False, visible=False)
    return fig


def get_top_words(filtered: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    text = " ".join(filtered["clean_comment"].astype(str).tolist())
    counts = Counter(text.split())
    top = counts.most_common(n)
    return pd.DataFrame(top, columns=["Kata", "Frekuensi"])


def build_sparkline(filtered: pd.DataFrame):
    counts = filtered["rating"].astype(float).value_counts().sort_index()
    counts = counts.reindex([1, 2, 3, 4, 5], fill_value=0)
    fig = px.area(
        x=counts.index,
        y=counts.values,
        markers=True,
        line_shape="spline",
    )
    fig.update_traces(fill="tozeroy", line_color="#8b5cf6", marker=dict(size=5, color="#a78bfa"))
    fig.update_layout(
        margin=dict(l=0, r=0, t=0, b=0),
        height=120,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=False, zeroline=False, visible=False),
        yaxis=dict(showgrid=False, zeroline=False, visible=False),
    )
    return fig


def render_sidebar(df: pd.DataFrame, page_options, default_page: str):
    import streamlit_antd_components as sac

    st.sidebar.markdown("<div class='sidebar-title'>FILTER DATA</div>", unsafe_allow_html=True)

    places = sorted(df["place"].dropna().unique())

    # Tempat Wisata: searchable selectbox (anti multiselect berantakan)
    st.sidebar.markdown("<div class='filter-label'>Tempat Wisata</div>", unsafe_allow_html=True)
    selected_place = sac.transfer(
        items=places,
        search=True,
        pagination=False,
        return_index=True,
        use_container_width=False,
        height=120,
        width=None,
        label="Pilih tempat...",
    )
    # transfer return indices; convert to list of actual places
    selected_places = [places[i] for i in selected_place] if selected_place else []

    # Rating: checkbox horizontal ☑ 5..1
    st.sidebar.markdown("<div class='filter-label' style='margin-top:10px;'>Rating</div>", unsafe_allow_html=True)

    # default: semua (sesuai perilaku filter yang mudah dipahami user awam)
    rating_items = [
        sac.CheckboxItem(label="5"),
        sac.CheckboxItem(label="4"),
        sac.CheckboxItem(label="3"),
        sac.CheckboxItem(label="2"),
        sac.CheckboxItem(label="1"),
    ]
    chosen_ratings = sac.checkbox(
        rating_items,
        align="center",
        color="blue",
        size="sm",
        check_all=False,
        return_index=False,
        label="",
    )

    # sac.checkbox(return_index=False) mengembalikan label (str)
    selected_ratings = [int(x) for x in chosen_ratings] if chosen_ratings else [5, 4, 3, 2, 1]


    # Sentimen: segmented button
    st.sidebar.markdown("<div class='filter-label' style='margin-top:10px;'>Sentimen</div>", unsafe_allow_html=True)
    sentiment_items = [
        sac.SegmentedItem("Semua"),
        sac.SegmentedItem("Positif"),
        sac.SegmentedItem("Negatif"),
    ]
    selected_sentiment = sac.segmented(
        items=sentiment_items,
        index=0,
        size="md",
        radius="md",
        divider=True,
        use_container_width=True,
    )


    # Search komentar (icon search pakai CSS background)
    st.sidebar.markdown("<div class='filter-label' style='margin-top:10px;'>Search</div>", unsafe_allow_html=True)
    search_text = st.sidebar.text_input(
        label=" ",
        label_visibility="collapsed",
        placeholder="Cari kata di komentar...",
    )
    
    st.sidebar.markdown("<hr style='border-color: rgba(255,255,255,0.12); margin: 16px 0;'>", unsafe_allow_html=True)

    
    # Menu: streamlit-option-menu (lebih modern) + style premium
    if option_menu:
        selected_page = option_menu(
            None,
            page_options,
            icons=["house", "bar-chart-line", "cloud", "emoji-smile", "diagram-3", "table", "info-circle"],
            default_index=page_options.index(default_page),
            orientation="vertical",
            styles={
                "container": {"padding": "0!important", "background-color": "#0F172A"},
                "icon": {"color": "#94A3B8", "font-size": "18px"},
                "nav-link": {
                    "font-size": "14px",
                    "text-align": "left",
                    "margin": "0px 0px 8px 0px",
                    "border-radius": "14px",
                    "color": "#cbd5e1",
                    "transition": "all 0.25s ease",
                },
                "nav-link-selected": {
                    "background-color": "#2563EB",
                    "color": "white",
                },
                "nav-link-hover": {
                    "background-color": "rgba(37,99,235,0.15)",
                },
            },
        )
    else:
        selected_page = st.sidebar.radio(
            "Menu",
            page_options,
            index=page_options.index(default_page),
            label_visibility="collapsed",
        )

    return selected_places, selected_ratings, selected_sentiment, search_text, selected_page



def render_header():
    today = datetime.now().strftime("%d %B %Y")
    st.markdown(
        f"""
        <div class='header-row'>
            <div class='header-left'>
                <div class='app-badge'>🌄</div>
                <div>
                    <div class='header-title'>Dashboard Analisis Tempat Wisata</div>
                    <div class='header-subtitle'>Analisis Rating, Sentimen, WordCloud, Social Network Analysis, Google Maps Review</div>
                </div>
            </div>
            <div class='header-right'>
                <div class='header-date'>{today}</div>
                <div class='status-chip'>🟢 Online</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer():
    st.markdown(
        """
        <div class='footer-card'>
            Sumber Data: Google Maps Review API · Dibuat menggunakan Python · Streamlit · Plotly · NetworkX · Scikit-Learn
        </div>
        """,
        unsafe_allow_html=True,
    )


def main():
    st.set_page_config(
        page_title="Dashboard Analisis Tempat Wisata",
        layout="wide",
        page_icon="🌄",
    )
    st.markdown(
        """
        <style>
        :root { color-scheme: dark; }
        .stApp, .main, .block-container { background-color: #0B1120; color: #F9FAFB; }
        .stSidebar { background-color: #101827; }
        .sidebar-title { font-size: 12px; font-weight: 700; letter-spacing: 1.2px; color: #94A3B8; padding-bottom: 10px; }
        .metric-card, .content-card, .footer-card { background: rgba(17, 24, 39, 0.92); border: 1px solid rgba(255,255,255,0.08); border-radius: 18px; box-shadow: 0px 8px 30px rgba(0,0,0,0.35); padding: 24px; transition: transform 0.25s ease, box-shadow 0.25s ease; }
        .metric-card:hover, .content-card:hover { transform: translateY(-3px); box-shadow: 0px 14px 40px rgba(0,0,0,0.42); }
        .header-row { display: flex; justify-content: space-between; align-items: center; gap: 16px; margin-bottom: 24px; padding: 20px 24px; background: rgba(17, 24, 39, 0.96); border: 1px solid rgba(255,255,255,0.08); border-radius: 20px; }
        .header-left { display: flex; align-items: center; gap: 16px; }
        .app-badge { width: 46px; height: 46px; border-radius: 16px; display: grid; place-items: center; font-size: 1.3rem; background: linear-gradient(135deg, rgba(106,17,203,0.9), rgba(37,99,235,0.9)); }
        .header-title { font-size: 2.1rem; font-weight: 700; margin-bottom: 4px; color: #F9FAFB; }
        .header-subtitle { font-size: 0.98rem; color: #94A3B8; margin: 0; }
        .header-right { display: flex; align-items: center; gap: 12px; }
        .header-date { color: #cbd5e1; font-size: 0.92rem; }
        .status-chip { padding: 10px 16px; border-radius: 999px; background: rgba(34,197,94,0.12); color: #d1fae5; font-size: 0.9rem; }
        .section-title { font-size: 1.35rem; font-weight: 700; margin-bottom: 16px; color: #F9FAFB; }
        .card-title { font-size: 1rem; font-weight: 700; color: #F9FAFB; margin-bottom: 10px; }
        .metric-icon { width: 42px; height: 42px; border-radius: 14px; display: grid; place-items: center; margin-bottom: 18px; font-size: 1.2rem; }
        .metric-title { color: #94A3B8; font-size: 0.92rem; margin-bottom: 6px; }
        .metric-value { color: #F9FAFB; font-size: 2rem; font-weight: 700; margin: 0; }
        .metric-detail { color: #94A3B8; font-size: 0.9rem; margin-top: 6px; }
        .footer-card { padding: 18px 24px; text-align: center; color: #94A3B8; font-size: 0.9rem; margin-top: 36px; }
        .css-1d391kg { background-color: #0B1120; }
        .css-1pahdxg-control { background-color: #111827; color: #F9FAFB; }
        .css-1u6ob6r { background-color: #111827; }
        .css-1kyxreq { background-color: #111827; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    page_options = ["Ringkasan", "Rating", "WordCloud", "Sentimen", "SNA", "Dataset", "Tentang"]
    df = load_data()
    df["comment"] = df["comment"].fillna("").astype(str)
    if "clean_comment" in df.columns:
        df["clean_comment"] = df["clean_comment"].fillna("").astype(str)
    else:
        df["clean_comment"] = df["comment"].apply(clean_text)

    def label_rating(r):
        try:
            value = float(r)
        except Exception:
            return "Netral"
        if value == 5.0:
            return "Positif"
        if value <= 2.0:
            return "Negatif"
        return "Netral"

    df["sentiment"] = df["rating"].apply(label_rating)
    if "cluster" in df.columns:
        cluster_map = df.groupby("place")["cluster"].first().astype(str).to_dict()
    else:
        cluster_map = {place: "0" for place in df["place"].dropna().unique()}

    selected_places, selected_ratings, selected_sentiment, search_text, selected_page = render_sidebar(df, page_options, "Ringkasan")

    filtered = df.copy()
    if selected_places:
        filtered = filtered[filtered["place"].isin(selected_places)]
    if selected_ratings:
        filtered = filtered[filtered["rating"].astype(float).isin(selected_ratings)]
    if selected_sentiment != "Semua":
        filtered = filtered[filtered["sentiment"] == selected_sentiment]
    if search_text:
        filtered = filtered[filtered["comment"].str.contains(search_text, case=False, na=False)]

    total_reviews = len(filtered)
    unique_places = filtered["place"].nunique()
    avg_rating = filtered["rating"].astype(float).mean() if total_reviews else 0.0
    positive_count = int(filtered[filtered["sentiment"] == "Positif"].shape[0])
    negative_count = int(filtered[filtered["sentiment"] == "Negatif"].shape[0])
    positive_pct = positive_count * 100 / total_reviews if total_reviews else 0
    negative_pct = negative_count * 100 / total_reviews if total_reviews else 0

    render_header()

    with st.container():
        cols = st.columns(5, gap="large")
        cards = [
            ("💬", "Total Review", f"{total_reviews:,}", "Jumlah ulasan yang dianalisis", "#8b5cf6"),
            ("🏛", "Jumlah Tempat", f"{unique_places}", "Destinasi wisata unik", "#2563eb"),
            ("⭐", "Rating Rata-rata", f"{avg_rating:.2f}", "Skala 1-5", "#22c55e"),
            ("😊", "Review Positif", f"{positive_count}", f"{positive_pct:.1f}% Positif", "#f97316"),
            ("☹", "Review Negatif", f"{negative_count}", f"{negative_pct:.1f}% Negatif", "#ef4444"),
        ]
        for col, (icon, title, value, detail, accent) in zip(cols, cards):
            with col:
                st.markdown(
                    f"""
                    <div class='metric-card'>
                        <div class='metric-icon' style='background: {accent}; opacity: 0.18; color: white;'>{icon}</div>
                        <div class='metric-title'>{title}</div>
                        <div class='metric-value'>{value}</div>
                        <div class='metric-detail'>{detail}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if title == "Total Review":
                    st.plotly_chart(build_sparkline(filtered), use_container_width=True, config={"displayModeBar": False})

    if selected_page == "Ringkasan":
        st.markdown("<div class='section-title'>Ringkasan Dashboard</div>", unsafe_allow_html=True)
        row1, row2 = st.columns([2, 1], gap="large")
        with row1:
            st.markdown('<div class="content-card"><div class="card-title">Rating Rata-rata per Tempat</div></div>', unsafe_allow_html=True)
            avg_ratings = filtered.groupby("place")["rating"].mean().sort_values(ascending=False)
            fig_rating = px.bar(
                x=avg_ratings.index,
                y=avg_ratings.values,
                labels={"x": "Tempat Wisata", "y": "Rating Rata-rata"},
                color=avg_ratings.values,
                color_continuous_scale=["#4f46e5", "#22c55e", "#f59e0b", "#ef4444"],
            )
            fig_rating.update_layout(template="plotly_dark", plot_bgcolor="#0B1120", paper_bgcolor="#0B1120", margin=dict(t=40, l=0, r=0, b=0), xaxis_tickangle=-45)
            fig_rating.update_traces(hovertemplate="%{x}<br>Rating: %{y:.2f}")
            st.plotly_chart(fig_rating, use_container_width=True)

        with row2:
            st.markdown('<div class="content-card"><div class="card-title">Distribusi Rating</div></div>', unsafe_allow_html=True)
            rating_counts = filtered["rating"].astype(int).value_counts().sort_index()
            fig_donut = px.pie(
                names=rating_counts.index.astype(str),
                values=rating_counts.values,
                hole=0.5,
                color_discrete_sequence=["#2dd4bf", "#60a5fa", "#818cf8", "#f59e0b", "#ef4444"],
            )
            fig_donut.update_layout(template="plotly_dark", margin=dict(t=20, l=0, r=0, b=0), annotations=[dict(text=f"{total_reviews} Review", x=0.5, y=0.5, font_size=16, showarrow=False)])
            st.plotly_chart(fig_donut, use_container_width=True)

        st.markdown("<div class='section-title'>Ringkasan Konten</div>", unsafe_allow_html=True)
        wc_col, sent_col, top_col = st.columns(3, gap="large")
        with wc_col:
            st.markdown('<div class="content-card"><div class="card-title">WordCloud Komentar</div></div>', unsafe_allow_html=True)
            wordcloud_text = " ".join(filtered["clean_comment"].astype(str).tolist())
            fig_wc = plt.figure(figsize=(5, 3), facecolor="#0B1120")
            wc = WordCloud(width=800, height=300, background_color="#0B1120", colormap="inferno").generate(wordcloud_text)
            plt.imshow(wc, interpolation="bilinear")
            plt.axis("off")
            st.pyplot(fig_wc)
            plt.close(fig_wc)

        with sent_col:
            st.markdown('<div class="content-card"><div class="card-title">Sentimen Komentar</div></div>', unsafe_allow_html=True)
            sentiment_counts = filtered["sentiment"].value_counts()
            fig_sent = px.pie(
                names=sentiment_counts.index,
                values=sentiment_counts.values,
                hole=0.45,
                color_discrete_map={"Positif": "#22c55e", "Netral": "#60a5fa", "Negatif": "#ef4444"},
            )
            fig_sent.update_layout(template="plotly_dark", margin=dict(t=20, l=0, r=0, b=0))
            st.plotly_chart(fig_sent, use_container_width=True)

        with top_col:
            st.markdown('<div class="content-card"><div class="card-title">Top Tempat Berdasarkan Review</div></div>', unsafe_allow_html=True)
            top_places = filtered["place"].value_counts().head(10)
            fig_top = px.bar(
                x=top_places.values,
                y=top_places.index,
                orientation="h",
                labels={"x": "Jumlah Review", "y": "Tempat Wisata"},
                color=top_places.values,
                color_continuous_scale="purples",
            )
            fig_top.update_layout(template="plotly_dark", plot_bgcolor="#0B1120", paper_bgcolor="#0B1120", margin=dict(t=20, l=0, r=0, b=0), yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig_top, use_container_width=True)

    elif selected_page == "Rating":
        st.markdown("<div class='section-title'>Analisis Rating Interaktif</div>", unsafe_allow_html=True)
        fig_rating = px.bar(
            filtered.groupby("place")["rating"].mean().sort_values(ascending=False).reset_index(),
            x="place",
            y="rating",
            labels={"place": "Tempat Wisata", "rating": "Rating Rata-rata"},
            color="rating",
            color_continuous_scale=["#3b82f6", "#22c55e", "#f59e0b"],
        )
        fig_rating.update_layout(template="plotly_dark", plot_bgcolor="#0B1120", paper_bgcolor="#0B1120", xaxis_tickangle=-45)
        st.plotly_chart(fig_rating, use_container_width=True)
        st.markdown("Gunakan kontrol Plotly untuk zoom, hover, dan download PNG.")

    elif selected_page == "WordCloud":
        st.markdown("<div class='section-title'>WordCloud & Kata Paling Umum</div>", unsafe_allow_html=True)
        wordcloud_text = " ".join(filtered["clean_comment"].astype(str).tolist())
        fig_wc = plt.figure(figsize=(12, 5), facecolor="#0B1120")
        wc = WordCloud(width=1000, height=400, background_color="#0B1120", colormap="inferno").generate(wordcloud_text)
        plt.imshow(wc, interpolation="bilinear")
        plt.axis("off")
        st.pyplot(fig_wc)
        plt.close(fig_wc)
        st.markdown('<div class="content-card"><div class="card-title">10 Kata Paling Sering Muncul</div></div>', unsafe_allow_html=True)
        st.dataframe(get_top_words(filtered, 10))

    elif selected_page == "Sentimen":
        st.markdown("<div class='section-title'>Analisis Sentimen</div>", unsafe_allow_html=True)
        left, right = st.columns(2, gap="large")
        with left:
            sentiment_counts = filtered["sentiment"].value_counts()
            fig_sent = px.pie(
                names=sentiment_counts.index,
                values=sentiment_counts.values,
                hole=0.52,
                color_discrete_map={"Positif": "#22c55e", "Netral": "#60a5fa", "Negatif": "#ef4444"},
            )
            fig_sent.update_layout(template="plotly_dark", margin=dict(t=20, l=0, r=0, b=0))
            st.plotly_chart(fig_sent, use_container_width=True)
        with right:
            sentiment_bar = filtered["sentiment"].value_counts().reindex(["Positif", "Netral", "Negatif"], fill_value=0)
            fig_bar = px.bar(
                x=sentiment_bar.index,
                y=sentiment_bar.values,
                labels={"x": "Sentimen", "y": "Jumlah"},
                color=sentiment_bar.index,
                color_discrete_map={"Positif": "#22c55e", "Netral": "#60a5fa", "Negatif": "#ef4444"},
            )
            fig_bar.update_layout(template="plotly_dark", plot_bgcolor="#0B1120", paper_bgcolor="#0B1120")
            st.plotly_chart(fig_bar, use_container_width=True)
        st.markdown('<div class="content-card"><div class="card-title">Metric Evaluasi</div></div>', unsafe_allow_html=True)
        if "y_true" in filtered.columns and "y_pred" in filtered.columns:
            y_true = filtered["y_true"]
            y_pred = filtered["y_pred"]
            metrics = {
                "Accuracy": accuracy_score(y_true, y_pred),
                "Precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
                "Recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
                "F1 Score": f1_score(y_true, y_pred, average="weighted", zero_division=0),
            }
        else:
            metrics = {
                "Accuracy": "N/A",
                "Precision": "N/A",
                "Recall": "N/A",
                "F1 Score": "N/A",
            }
        metric_cols = st.columns(4)
        for col, (name, value) in zip(metric_cols, metrics.items()):
            with col:
                st.metric(name, f"{value:.2f}" if isinstance(value, float) else value)

    elif selected_page == "SNA":
        st.markdown("<div class='section-title'>Social Network Analysis</div>", unsafe_allow_html=True)
        graph = build_similarity_graph(filtered, threshold=0.2)
        sna_col, table_col = st.columns([2, 1], gap="large")
        with sna_col:
            st.plotly_chart(build_network_plotly(graph, cluster_map), use_container_width=True)
        with table_col:
            st.markdown('<div class="content-card"><div class="card-title">Top 10 Centrality</div></div>', unsafe_allow_html=True)
            if len(graph) == 0:
                st.write("Tidak ada graph yang dapat dianalisis.")
            else:
                degree = nx.degree_centrality(graph)
                betweenness = nx.betweenness_centrality(graph, normalized=True)
                closeness = nx.closeness_centrality(graph)
                try:
                    eigenvector = nx.eigenvector_centrality_numpy(graph)
                except Exception:
                    eigenvector = {n: 0.0 for n in graph.nodes()}
                centrality_df = pd.DataFrame(
                    [
                        {
                            "Tempat": node,
                            "Degree": degree[node],
                            "Betweenness": betweenness[node],
                            "Closeness": closeness[node],
                            "Eigenvector": eigenvector[node],
                        }
                        for node in graph.nodes()
                    ]
                ).sort_values(by="Degree", ascending=False).head(10)
                st.dataframe(centrality_df.style.format({"Degree": "{:.3f}", "Betweenness": "{:.3f}", "Closeness": "{:.3f}", "Eigenvector": "{:.3f}"}))

    elif selected_page == "Dataset":
        st.markdown("<div class='section-title'>Dataset Review Wisata</div>", unsafe_allow_html=True)
        st.dataframe(filtered.reset_index(drop=True))
        csv = filtered.to_csv(index=False).encode("utf-8")
        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine="xlsxwriter") as writer:
            filtered.to_excel(writer, index=False, sheet_name="Dataset")
        buffer.seek(0)
        st.download_button("Download CSV", data=csv, file_name="data_wisata.csv", mime="text/csv")
        st.download_button("Download Excel", data=buffer, file_name="data_wisata.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    else:
        st.markdown("<div class='section-title'>Tentang</div>", unsafe_allow_html=True)
        st.markdown(
            """
            <div class='content-card'>
                <p>Dashboard ini dibuat untuk analisis review tempat wisata menggunakan Google Maps Review API, sentimen, WordCloud, dan Social Network Analysis.</p>
                <ul>
                  <li>Library: Streamlit, Plotly, NetworkX, Scikit-Learn, WordCloud.</li>
                  <li>Data: review wisata Indonesia.</li>
                  <li>Desain: Dark modern glassmorphism.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_footer()


if __name__ == "__main__":
    main()