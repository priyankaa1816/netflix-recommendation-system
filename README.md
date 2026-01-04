# Netflix Recommendation System (Streamlit App)

This project is an **interactive Netflix data analysis and recommendation system** built using **Streamlit** and **machine learning**.  
It allows users to explore Netflix content visually and get **content-based recommendations** based on similarity between titles.

---

## Features

- Interactive visualizations of Netflix movies and TV shows  
- Filters by release year, country, and category  
- Content-based recommendation system  
- Recommendations generated using **TF-IDF vectorization** and **cosine similarity**  
- User-friendly web interface built with **Streamlit**

---

## Recommendation Approach

The recommendation system is **content-based**, meaning it suggests titles similar to a selected movie or TV show based on textual information.

**Steps:**
1. Combine description, director, cast, and type into a single text feature  
2. Convert text into numerical vectors using **TF-IDF**  
3. Compute similarity between titles using **cosine similarity**  
4. Recommend the most similar titles  

This approach is simple, explainable, and effective for recommendation tasks.

---

## Tech Stack

- Python  
- Streamlit  
- Pandas, NumPy  
- Scikit-learn (TF-IDF, Cosine Similarity)  
- Matplotlib, Seaborn  

---

##  How to Run the App Locally

```bash
pip install -r requirements.txt
streamlit run app.py
