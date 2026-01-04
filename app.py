import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# =====================================================
# App Configuration
# =====================================================
st.set_page_config(
    page_title="Netflix Data App",
    page_icon="📺",
    layout="wide"
)

# =====================================================
# Data Loading & Cleaning
# =====================================================
@st.cache_data
def load_data():
    df = pd.read_csv("netflix_data.csv")

    # Remove duplicates
    df.drop_duplicates(inplace=True)

    # Handle missing values
    df["Director"] = df["Director"].fillna("Unknown")
    df["Cast"] = df["Cast"].fillna("Unknown")
    df["Description"] = df["Description"].fillna("")
    df["Type"] = df["Type"].fillna("")

    # Drop rows with critical missing values
    df.dropna(subset=["Country", "Release_Date"], inplace=True)

    # Date processing
    df["Release_Date"] = pd.to_datetime(df["Release_Date"].str.strip(), errors="coerce")
    df["Release_Year"] = df["Release_Date"].dt.year
    df["Release_Month"] = df["Release_Date"].dt.month

    return df


data = load_data()

# =====================================================
# Recommendation System Logic
# =====================================================
@st.cache_resource
def build_recommender(df):
    df["content_info"] = (
        df["Description"] + " " +
        df["Director"] + " " +
        df["Cast"] + " " +
        df["Type"]
    )

    tfidf = TfidfVectorizer(stop_words="english")
    tfidf_matrix = tfidf.fit_transform(df["content_info"])

    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    indices = pd.Series(df.index, index=df["Title"]).drop_duplicates()

    return cosine_sim, indices


cosine_sim, indices = build_recommender(data)


def recommend_titles(title, n=5):
    idx = indices.get(title)

    if idx is None:
        return pd.DataFrame()

    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    top_matches = sim_scores[1:n + 1]
    title_indices = [i[0] for i in top_matches]

    return data.iloc[title_indices]


# =====================================================
# Sidebar Navigation
# =====================================================
st.sidebar.title(" Netflix Data App")
page = st.sidebar.radio("Navigate", ["Visualizations", "Recommendation System"])

# =====================================================
# Page 1: Visualizations
# =====================================================
if page == "Visualizations":
    st.title(" Netflix Content Visualizations")

    # Filters
    st.sidebar.subheader("🔎 Filters")
    year_filter = st.sidebar.selectbox(
        "Release Year",
        ["All"] + sorted(data["Release_Year"].dropna().unique().tolist())
    )

    country_filter = st.sidebar.selectbox(
        "Country",
        ["All"] + sorted(data["Country"].dropna().unique().tolist())
    )

    category_filter = st.sidebar.selectbox(
        "Category",
        ["All"] + data["Category"].dropna().unique().tolist()
    )

    filtered_data = indicate = data.copy()

    if year_filter != "All":
        filtered_data = filtered_data[filtered_data["Release_Year"] == year_filter]

    if country_filter != "All":
        filtered_data = filtered_data[
            filtered_data["Country"].str.contains(country_filter, na=False)
        ]

    if category_filter != "All":
        filtered_data = filtered_data[filtered_data["Category"] == category_filter]

    st.write(f"### Showing {filtered_data.shape[0]} titles")

    # Movies vs TV Shows
    st.subheader("Movies vs TV Shows")
    fig, ax = plt.subplots()
    sns.countplot(data=filtered_data, x="Category", ax=ax)
    st.pyplot(fig)

    # Top Countries
    st.subheader("Top 10 Countries by Content")
    if not filtered_data.empty:
        top_countries = (
            filtered_data["Country"]
            .str.split(", ", expand=True)
            .stack()
            .value_counts()
            .head(10)
        )

        fig, ax = plt.subplots()
        sns.barplot(x=top_countries.values, y=top_countries.index, ax=ax)
        st.pyplot(fig)
    else:
        st.warning("No data available for selected filters.")

    # Content by Year
    st.subheader("Content Released Over Time")
    if not filtered_data.empty:
        content_by_year = filtered_data["Release_Year"].value_counts().sort_index()
        fig, ax = plt.subplots()
        content_by_year.plot(kind="line", marker="o", ax=ax)
        st.pyplot(fig)
    else:
        st.warning("No data available for selected filters.")

# =====================================================
# Page 2: Recommendation System
# =====================================================
elif page == "Recommendation System":
    st.title(" Netflix Recommendation System")
    st.write(
        "Get content recommendations based on similarity of description, cast, "
        "director, and content type."
    )

    selected_title = st.selectbox(
        "Select a movie or TV show:",
        sorted(data["Title"].unique())
    )

    num_recs = st.slider("Number of recommendations", 3, 15, 5)

    if st.button("Get Recommendations"):
        recommendations = recommend_titles(selected_title, num_recs)

        if recommendations.empty:
            st.error("No recommendations found.")
        else:
            st.subheader(f"Titles similar to **{selected_title}**")

            for i in range(0, recommendations.shape[0], 3):
                cols = st.columns(3)
                for j, col in enumerate(cols):
                    if i + j < recommendations.shape[0]:
                        row = recommendations.iloc[i + j]
                        with col:
                            st.markdown(
                                f"""
                                <div style="padding:12px; border-radius:10px;
                                            background:#f8f8f8; text-align:center;
                                            box-shadow:0 2px 4px rgba(0,0,0,0.1);">
                                    <h4 style="color:#e50914;">{row['Title']}</h4>
                                    <p><b>Category:</b> {row['Category']}</p>
                                    <p><b>Year:</b> {row['Release_Year']}</p>
                                    <p style="font-size:12px; color:#555;">
                                        {row['Description'][:120]}...
                                    </p>
                                </div>
                                """,
                                unsafe_allow_html=True
                            )


