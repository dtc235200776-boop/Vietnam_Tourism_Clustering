import os
import re
import joblib
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity
from underthesea import word_tokenize

st.set_page_config(
    page_title="Phân cụm Điểm Du lịch Việt Nam",
    page_icon="🗺️",
    layout="wide",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")

PRESET_EXAMPLES = {
    "🏖️ Bãi biển nghỉ dưỡng": {
        "name": "Bãi biển Kỳ Co",
        "description": "Bãi biển hoang sơ với làn nước trong xanh, bãi cát trắng mịn, thích hợp tắm biển, lặn ngắm san hô và nghỉ dưỡng cuối tuần.",
        "keywords": "biển, cát trắng, vui chơi, nghỉ dưỡng, chụp ảnh",
        "rating": 4.7,
    },
    "🛕 Chùa cổ & Tâm linh": {
        "name": "Chùa Bái Đính",
        "description": "Ngôi chùa nổi tiếng mang kiến trúc Phật giáo cổ kính, không gian thanh tịnh giữa núi non, thu hút du khách hành hương và chiêm bái.",
        "keywords": "chùa, phật giáo, tâm linh, tham quan, văn hóa",
        "rating": 4.6,
    },
    "🏛️ Di tích & Chợ văn hóa": {
        "name": "Chợ nổi Cái Răng & Di tích địa phương",
        "description": "Khu vực giao thương nhộn nhịp trên sông với nhiều món ăn đặc sản địa phương, gắn liền đời sống văn hóa và lịch sử vùng miền.",
        "keywords": "chợ, ăn uống, văn hóa, lịch sử, tham quan",
        "rating": 4.3,
    },
    "🏞️ Thiên nhiên & Khám phá": {
        "name": "Đèo Hải Vân & Rừng núi",
        "description": "Cung đường đèo quanh co giữa núi rừng hùng vĩ, khung cảnh thiên nhiên hoang sơ yên bình, phù hợp trekking và khám phá.",
        "keywords": "núi, đèo, thiên nhiên, khám phá, hoang sơ",
        "rating": 3.9,
    },
}


@st.cache_data
def load_dataset():
    df = pd.read_csv(os.path.join(DATA_DIR, "places_clustered.csv"))
    X_raw = np.load(os.path.join(DATA_DIR, "X_features.npy"))
    X_l2 = normalize(X_raw, norm="l2")
    return df, X_l2


@st.cache_resource
def load_artifacts():
    return {
        "tfidf": joblib.load(os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl")),
        "svd": joblib.load(os.path.join(MODELS_DIR, "svd_model.pkl")),
        "scaler": joblib.load(os.path.join(MODELS_DIR, "rating_scaler.pkl")),
        "prep_cfg": joblib.load(os.path.join(MODELS_DIR, "preprocessing_config.pkl")),
        "kmeans": joblib.load(os.path.join(MODELS_DIR, "kmeans_best_model.pkl")),
        "pca_2d": joblib.load(os.path.join(MODELS_DIR, "pca_2d.pkl")),
        "meta": joblib.load(os.path.join(MODELS_DIR, "clustering_metadata.pkl")),
        "cluster_labels": joblib.load(os.path.join(MODELS_DIR, "cluster_labels.pkl")),
    }


def preprocess_vi_text(text: str, stopwords: set[str]) -> str:
    if not isinstance(text, str) or not text.strip():
        return ""
    cleaned = text.lower()
    cleaned = re.sub(r"[^\w\s]", " ", cleaned)
    cleaned = re.sub(r"\d+", "", cleaned)
    tokens = word_tokenize(cleaned, format="text").split()
    tokens = [w for w in tokens if w not in stopwords and len(w) > 1]
    return " ".join(tokens)


def transform_new_place(description: str, keywords: str, rating: float, artifacts: dict) -> tuple[np.ndarray, str]:
    stopwords = set(artifacts["prep_cfg"]["stopwords"])
    rating_weight = float(artifacts["prep_cfg"]["rating_weight"])

    text_combined = f"{description.strip()} {keywords.strip()}".strip()
    tokens = preprocess_vi_text(text_combined, stopwords)

    X_tfidf = artifacts["tfidf"].transform([tokens])
    X_svd = artifacts["svd"].transform(X_tfidf)
    rating_df = pd.DataFrame([[rating]], columns=["rating_filled"])
    X_rating = artifacts["scaler"].transform(rating_df)

    X_raw = np.hstack([X_svd, X_rating * rating_weight])
    X_l2 = normalize(X_raw, norm="l2")
    return X_l2, tokens


def render_pca_chart(df: pd.DataFrame, new_point: dict | None = None):
    plot_df = df[["name", "province", "region", "rating_filled", "cluster_short", "pca_x", "pca_y"]].copy()
    base = (
        alt.Chart(plot_df)
        .mark_circle(size=75, opacity=0.82)
        .encode(
            x=alt.X("pca_x:Q", title="Thành phần chính 1 (PCA 1)"),
            y=alt.Y("pca_y:Q", title="Thành phần chính 2 (PCA 2)"),
            color=alt.Color("cluster_short:N", title="Cụm du lịch"),
            tooltip=[
                alt.Tooltip("name:N", title="Địa điểm"),
                alt.Tooltip("province:N", title="Tỉnh/Thành"),
                alt.Tooltip("region:N", title="Vùng"),
                alt.Tooltip("rating_filled:Q", title="Rating", format=".1f"),
                alt.Tooltip("cluster_short:N", title="Cụm"),
            ],
        )
    )
    if new_point is not None:
        new_df = pd.DataFrame([new_point])
        star = (
            alt.Chart(new_df)
            .mark_point(shape="cross", size=350, filled=True, color="red", strokeWidth=3)
            .encode(
                x="pca_x:Q",
                y="pca_y:Q",
                tooltip=[
                    alt.Tooltip("name:N", title="Điểm mới"),
                    alt.Tooltip("cluster_short:N", title="Cụm dự đoán"),
                ],
            )
        )
        chart = (base + star).properties(height=450).interactive()
    else:
        chart = base.properties(height=450).interactive()
    st.altair_chart(chart, width="stretch")


df, X_l2_all = load_dataset()
artifacts = load_artifacts()
cluster_labels = artifacts["cluster_labels"]
meta = artifacts["meta"]
kmeans_model = artifacts["kmeans"]

# Sidebar
with st.sidebar:
    st.title("🗺️ Phân cụm Du lịch VN")
    st.caption("Học máy không giám sát (Unsupervised Learning)")
    st.markdown(
        "**Đề tài:** Ứng dụng các thuật toán học máy không giám sát trong phân cụm điểm du lịch tại Việt Nam\n\n"
        "- **Sinh viên:** Trần Mạnh Trung\n"
        "- **MSSV:** DTC235200776\n"
        "- **GVHD:** TS. Trần Quang Quý"
    )
    st.divider()
    st.subheader("Thông số mô hình chính")
    st.write(f"- **Thuật toán:** {meta['best_model_name']}")
    st.write(f"- **Số cụm (k):** {meta['optimal_k']}")
    st.write(f"- **Chuẩn hóa:** {meta['feature_normalization'].upper()} (Cosine-ready)")
    st.write(f"- **Tổng dữ liệu:** {len(df)} điểm / {df['province'].nunique()} tỉnh")

st.title("Phân cụm Điểm Du lịch Việt Nam bằng Học máy Không giám sát")
st.write("Hệ thống trực quan hóa kết quả phân cụm trên 315 địa điểm du lịch tiêu biểu và hỗ trợ phân nhóm cho địa điểm mới.")

tab_overview, tab_explore, tab_predict = st.tabs([
    "📊 Tổng quan & So sánh mô hình",
    "🔍 Tra cứu & Khám phá cụm",
    "🧭 Dự đoán cụm điểm mới",
])

# TAB 1: OVERVIEW
with tab_overview:
    metrics_df = pd.DataFrame(meta["metrics_comparison"])
    km_row = metrics_df[metrics_df["Thuật toán"].str.contains("K-Means")].iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tổng số điểm du lịch", f"{len(df)}")
    c2.metric("Số cụm tối ưu (k)", f"{meta['optimal_k']}")
    c3.metric("Silhouette (K-Means)", f"{km_row['Silhouette (↑)']:.4f}")
    c4.metric("Calinski-Harabasz", f"{km_row['Calinski-Harabasz (↑)']:.2f}")

    st.subheader("1. Bản đồ phân bố 6 cụm trên không gian PCA 2D")
    st.caption("Di chuột vào từng điểm để xem tên địa điểm, tỉnh/thành, rating và nhóm cụm.")
    render_pca_chart(df)

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("2. So sánh hiệu năng 4 thuật toán")
        display_metrics = metrics_df.copy()
        for col in ["Silhouette (↑)", "Davies-Bouldin (↓)", "Calinski-Harabasz (↑)"]:
            display_metrics[col] = display_metrics[col].round(4)
        st.dataframe(display_metrics, hide_index=True, width="stretch")

    with col_right:
        st.subheader("3. Phân bố số lượng & Rating theo cụm")
        profile_rows = [
            {
                "Cụm": info["id"],
                "Tên nhóm": info["short_name"],
                "Số điểm": info["count"],
                "Tỷ lệ (%)": info["ratio"],
                "Rating TB": info["rating_mean"],
            }
            for info in cluster_labels.values()
        ]
        st.dataframe(pd.DataFrame(profile_rows), hide_index=True, width="stretch")

    st.subheader("4. Hồ sơ ngữ nghĩa chi tiết 6 cụm")
    full_profiles = [
        {
            "Cụm": info["id"],
            "Tên cụm": info["name"],
            "Số điểm": info["count"],
            "Rating TB": info["rating_mean"],
            "Vùng chủ đạo": info["top_region"],
            "Từ khóa TF-IDF nổi bật": ", ".join(info["top_tfidf"][:6]),
            "Mô tả đặc trưng": info["description"],
        }
        for info in cluster_labels.values()
    ]
    st.dataframe(pd.DataFrame(full_profiles), hide_index=True, width="stretch")

# TAB 2: EXPLORE CLUSTERS
with tab_explore:
    st.subheader("Tra cứu các địa điểm theo cụm & khu vực địa lý")

    f1, f2, f3, f4 = st.columns([1.4, 1.1, 1.1, 1.0])
    cluster_options = ["Tất cả các cụm"] + [
        f"Cụm {c}: {cluster_labels[c]['short_name']}" for c in sorted(cluster_labels.keys())
    ]
    selected_cluster_opt = f1.selectbox("Chọn cụm", cluster_options)
    selected_region = f2.selectbox("Vùng địa lý", ["Tất cả"] + sorted(df["region"].unique().tolist()))

    provinces_pool = (
        df[df["region"] == selected_region]["province"].unique().tolist()
        if selected_region != "Tất cả"
        else df["province"].unique().tolist()
    )
    selected_province = f3.selectbox("Tỉnh / Thành phố", ["Tất cả"] + sorted(provinces_pool))
    min_rating = f4.slider("Rating tối thiểu", 3.0, 5.0, 3.0, 0.1)

    search_kw = st.text_input("Tìm kiếm theo tên địa điểm, mô tả hoặc từ khóa", placeholder="Ví dụ: biển, chùa, thác, Hội An...")

    filtered = df[df["rating_filled"] >= min_rating].copy()
    if selected_cluster_opt != "Tất cả các cụm":
        cid = int(selected_cluster_opt.split(":")[0].replace("Cụm", "").strip())
        filtered = filtered[filtered["cluster_kmeans"] == cid]
        info = cluster_labels[cid]
        st.info(
            f"**{info['name']}** — {info['description']}\n\n"
            f"- **Quy mô:** {info['count']} điểm ({info['ratio']}%) | **Rating TB:** {info['rating_mean']} | "
            f"**Từ khóa tiêu biểu:** {', '.join(info['top_tfidf'][:6])}"
        )

    if selected_region != "Tất cả":
        filtered = filtered[filtered["region"] == selected_region]
    if selected_province != "Tất cả":
        filtered = filtered[filtered["province"] == selected_province]
    if search_kw.strip():
        q = search_kw.strip().lower()
        mask_q = (
            filtered["name"].fillna("").str.lower().str.contains(q)
            | filtered["description"].fillna("").str.lower().str.contains(q)
            | filtered["keywords"].fillna("").str.lower().str.contains(q)
        )
        filtered = filtered[mask_q]

    st.write(f"Tìm thấy **{len(filtered)}** địa điểm phù hợp.")

    view_cols = ["id", "name", "province", "region", "rating_filled", "cluster_short", "keywords", "description"]
    st.dataframe(
        filtered[view_cols].rename(columns={
            "name": "Địa điểm",
            "province": "Tỉnh/Thành",
            "region": "Vùng",
            "rating_filled": "Rating",
            "cluster_short": "Nhóm cụm",
            "keywords": "Từ khóa",
            "description": "Mô tả",
        }),
        hide_index=True,
        width="stretch",
    )

    if len(filtered) > 0:
        st.markdown("#### Thẻ chi tiết (tối đa 12 địa điểm đầu)")
        cards_df = filtered.head(12).reset_index(drop=True)
        for i in range(0, len(cards_df), 3):
            cols = st.columns(3)
            for j, col in enumerate(cols):
                if i + j >= len(cards_df):
                    break
                row = cards_df.iloc[i + j]
                with col:
                    with st.container(border=True):
                        st.markdown(f"**{row['name']}**")
                        st.caption(f"📍 {row['province']} • ⭐ {row['rating_filled']:.1f} • 🏷️ {row['cluster_short']}")
                        st.write(row["description"])
                        if pd.notna(row["keywords"]) and str(row["keywords"]).strip():
                            st.caption(f"Từ khóa: `{row['keywords']}`")

# TAB 3: PREDICT NEW PLACE
with tab_predict:
    st.subheader("Dự đoán cụm cho một điểm du lịch mới")
    st.write("Chọn một ví dụ mẫu bên dưới hoặc tự nhập thông tin địa điểm để mô hình K-Means phân cụm và gợi ý điểm tương đồng.")

    if "preset_name" not in st.session_state:
        first_preset = list(PRESET_EXAMPLES.values())[0]
        st.session_state["preset_name"] = first_preset["name"]
        st.session_state["preset_desc"] = first_preset["description"]
        st.session_state["preset_kw"] = first_preset["keywords"]
        st.session_state["preset_rating"] = first_preset["rating"]

    p_cols = st.columns(len(PRESET_EXAMPLES))
    for col, (label, data) in zip(p_cols, PRESET_EXAMPLES.items()):
        if col.button(label, width="stretch"):
            st.session_state["preset_name"] = data["name"]
            st.session_state["preset_desc"] = data["description"]
            st.session_state["preset_kw"] = data["keywords"]
            st.session_state["preset_rating"] = data["rating"]

    with st.form("predict_form"):
        in_col1, in_col2 = st.columns([2, 1])
        place_name = in_col1.text_input("Tên điểm du lịch", value=st.session_state["preset_name"])
        place_rating = in_col2.slider("Điểm đánh giá dự kiến", 1.0, 5.0, float(st.session_state["preset_rating"]), 0.1)
        place_desc = st.text_area("Mô tả điểm đến (tiếng Việt)", value=st.session_state["preset_desc"], height=100)
        place_kw = st.text_input("Từ khóa loại hình (tùy chọn, cách nhau bằng dấu phẩy)", value=st.session_state["preset_kw"])
        submitted = st.form_submit_button("🔎 Phân tích & Dự đoán cụm", type="primary")

    if submitted:
        if not place_desc.strip() and not place_kw.strip():
            st.warning("Vui lòng nhập ít nhất mô tả hoặc từ khóa cho địa điểm.")
        else:
            x_new_l2, tokens = transform_new_place(place_desc, place_kw, place_rating, artifacts)
            pred_cid = int(kmeans_model.predict(x_new_l2)[0])
            pred_info = cluster_labels[pred_cid]

            distances = np.linalg.norm(kmeans_model.cluster_centers_ - x_new_l2[0], axis=1)
            new_pca = artifacts["pca_2d"].transform(x_new_l2)[0]

            st.success(f"**Kết quả phân cụm:** `{place_name or 'Điểm mới'}` thuộc **Cụm {pred_cid}: {pred_info['name']}**")
            st.write(f"- **Đặc trưng cụm:** {pred_info['description']}")
            st.caption(f"Token sau tách từ tiếng Việt: `{tokens if tokens else '(không khớp từ điển TF-IDF)'}`")

            res_col1, res_col2 = st.columns([1.1, 1.3])
            with res_col1:
                dist_df = pd.DataFrame([
                    {
                        "Cụm": f"Cụm {c}: {cluster_labels[c]['short_name']}",
                        "Khoảng cách tới tâm": round(float(distances[c]), 4),
                        "Điểm phù hợp": round(float(1.0 / (1.0 + distances[c])), 4),
                    }
                    for c in range(len(distances))
                ]).sort_values("Khoảng cách tới tâm")
                st.markdown("**Độ gần với tâm 6 cụm (khoảng cách nhỏ nhất = phù hợp nhất):**")
                st.dataframe(dist_df, hide_index=True, width="stretch")

            with res_col2:
                st.markdown("**Vị trí điểm mới (dấu `+` đỏ) trên bản đồ PCA 2D:**")
                render_pca_chart(
                    df,
                    new_point={
                        "name": place_name or "Điểm mới",
                        "cluster_short": pred_info["short_name"],
                        "pca_x": float(new_pca[0]),
                        "pca_y": float(new_pca[1]),
                    },
                )

            sims = cosine_similarity(x_new_l2, X_l2_all)[0]
            top5_idx = sims.argsort()[::-1][:5]
            top5_df = df.iloc[top5_idx][["name", "province", "region", "rating_filled", "cluster_short", "description"]].copy()
            top5_df.insert(0, "Độ tương đồng", np.round(sims[top5_idx], 4))
            st.markdown("**Top 5 điểm du lịch tương đồng nhất trong dữ liệu:**")
            st.dataframe(
                top5_df.rename(columns={
                    "name": "Địa điểm",
                    "province": "Tỉnh/Thành",
                    "region": "Vùng",
                    "rating_filled": "Rating",
                    "cluster_short": "Cụm",
                    "description": "Mô tả",
                }),
                hide_index=True,
                width="stretch",
            )
