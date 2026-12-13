
import streamlit as st
import pandas as pd
from scipy.sparse import load_npz

# --------------------------------
# 1. Page Configuration
# --------------------------------

st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="centered"
)

# --------------------------------
# 2. Load Dataset
# --------------------------------

@st.cache_data
def load_data():
    return pd.read_csv("movies_preprocessed.csv")


# --------------------------------
# 3. Load Similarity Matrix
# --------------------------------

@st.cache_resource
def load_similarity():
    return load_npz("cosine_similarity.npz")


df = load_data()
cosine_sim = load_similarity()


# --------------------------------
# 4. Recommendation Function
# --------------------------------

def recommend(item_name, top_n=5):

    # Find movie index
    movie_indices = df.index[
        df["title"].str.strip().str.lower()
        == item_name.strip().lower()
    ].tolist()

    if not movie_indices:
        return []

    movie_index = movie_indices[0]

    # Calculate similarity scores
    similarity_scores = list(
        enumerate(
            cosine_sim[movie_index].toarray().ravel()
        )
    )

    # Sort by similarity score
    similarity_scores = sorted(
        similarity_scores,
        key=lambda x: x[1],
        reverse=True
    )

    # Remove selected movie
    similarity_scores = similarity_scores[1:top_n + 1]

    # Get recommended movie details
    recommendations = []

    for index, score in similarity_scores:
        recommendations.append({
            "title": df.iloc[index]["title"],
            "similarity_score": round(float(score), 4)
        })

    return recommendations


# --------------------------------
# 5. Streamlit User Interface
# --------------------------------

st.title("🎬 Movie Recommendation System")

st.write(
    "Discover movies similar to your favourite movie "
    "using Content-Based Filtering."
)

st.divider()

# Movie dropdown
movie_list = sorted(
    df["title"].dropna().unique().tolist()
)

selected_movie = st.selectbox(
    "🎥 Select Your Favourite Movie",
    movie_list
)

# Recommendation count
top_n = st.slider(
    "Number of Recommendations",
    min_value=1,
    max_value=10,
    value=5
)

# Recommendation button
if st.button("Get Recommendations", type="primary"):

    recommendations = recommend(selected_movie, top_n)

    if recommendations:

        st.subheader("⭐ Recommended Movies")

        for i, movie in enumerate(recommendations, start=1):

            st.success(
                f"{i}. {movie['title']} "
                f"(Similarity: {movie['similarity_score']})"
            )

    else:
        st.warning("No recommendations found.")

st.divider()

st.caption(
    "Built with Python | Pandas | Scikit-learn | Streamlit"
)
