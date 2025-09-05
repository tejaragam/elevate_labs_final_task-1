Fake News Detector - README
■ Project Overview
The Fake News Detector is a machine learning-based web application designed to classify news
articles or headlines as either Real or Fake. It leverages Natural Language Processing (NLP) and
Logistic Regression for classification. The app provides both single prediction and batch prediction
functionalities using an interactive Streamlit interface.
■ Features
• Single prediction of news authenticity (real/fake) by entering a headline or article text.
• Batch prediction by uploading a CSV file containing multiple news articles.
• Interactive accuracy visualization using Plotly charts.
• Responsive web UI built with Streamlit.
• Confidence scores for predictions.
• Lightweight and easy to deploy.
■ Model Description
The model is built using Logistic Regression and trained on a dataset of labeled news articles.
TF-IDF vectorization is applied to convert text into numerical features for the model. This
combination ensures a balance of accuracy and computational efficiency, making it suitable for
real-time classification in web applications.
■ Social Impact
Fake news has a significant negative impact on society, spreading misinformation and causing
panic. This project contributes towards tackling misinformation by providing a tool for users to verify
the authenticity of news quickly. While not a complete solution, it is a step toward improving digital
literacy and reducing the spread of harmful fake content.
■ Advantages
• Fast and lightweight – predictions in real-time.
• User-friendly interface for both individuals and organizations.
• Batch processing allows large datasets to be verified.
• Improves awareness of misinformation.
• Open-source and extendable for more advanced NLP models.
■ File Structure
The project contains the following key files: - `train.py`: Script to train the fake news detection
model. - `model.pkl`: Saved trained model. - `vectorizer.pkl`: Saved TF-IDF vectorizer. - `app.py`:
Streamlit web application for predictions. - `dataset.csv`: Training dataset with labeled news
articles. - `README.pdf`: Documentation of the project.
■ Commands to Run
• 1. Clone the repository or download project files.
• 2. Create a virtual environment: `python -m venv .venv`
• 3. Activate the environment: - Windows: `.venv\Scripts\activate` - Mac/Linux: `source
.venv/bin/activate`
• 4. Install dependencies: `pip install -r requirements.txt`
• 5. Train the model (if not trained): `python train.py`
• 6. Run the Streamlit app: `streamlit run app.py`
• 7. Open the app in your browser at `http://localhost:8501`
