
import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="AI Job Recommendation System",
    page_icon="💼",
    layout="wide"
)

st.title("💼 AI Job Recommendation System")
st.write(
    "Find suitable job opportunities using "
    "Artificial Intelligence and Machine Learning."
)

st.divider()

# Load recommendation function
try:
    from src.predict_job import recommend_jobs
    model_loaded = True
except Exception as e:
    model_loaded = False
    st.error("Unable to load the recommendation model.")
    st.code(str(e))

# Search interface
st.subheader("🔍 Search for Jobs")

query = st.text_input(
    "Enter your skills or desired job role",
    placeholder="Example: Python SQL Data Analyst Machine Learning"
)

top_k = st.slider(
    "Number of job recommendations",
    min_value=1,
    max_value=20,
    value=5
)

if st.button("Find Recommended Jobs", type="primary"):
    if not query.strip():
        st.warning("Please enter your skills or job role.")
    elif model_loaded:
        try:
            with st.spinner("Finding suitable jobs..."):
                results = recommend_jobs(query, top_k=top_k)

            if results.empty:
                st.warning(
                    "No matching jobs found. Try different skills or keywords."
                )
            else:
                st.success(f"Found {len(results)} job recommendations!")

                st.subheader("🎯 Recommended Jobs")

                st.dataframe(
                    results,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "job_title": "Job Title",
                        "company": "Company",
                        "job_location": "Location",
                        "job_level": "Job Level",
                        "job_type": "Job Type",
                        "job_link": st.column_config.LinkColumn(
                            "Apply for Job",
                            display_text="Open Job"
                        ),
                        "similarity_score": st.column_config.NumberColumn(
                            "Similarity Score",
                            format="%.2f"
                        )
                    }
                )

                st.caption(
                    "Similarity scores indicate text similarity, "
                    "not the probability of getting hired."
                )

        except Exception as e:
            st.error("An error occurred while recommending jobs.")
            st.exception(e)

st.divider()

st.subheader("ℹ️ About This Project")
st.write("""
This application uses:

- TF-IDF Vectorization
- Cosine Similarity
- Content-Based Job Recommendation
- Python and Pandas
- Streamlit

The system recommends jobs based on similarities between
your search query and available job descriptions.
""")

st.caption("AI Job Recommendation and Prediction System")

