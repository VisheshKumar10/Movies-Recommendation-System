from flask import Flask, render_template, request
from model import recommed
import pandas as pd

app = Flask(__name__)

movies = pd.read_csv("movies_metadata.csv", low_memory=False)
movie_titles = sorted(movies['title'].dropna().unique())

@app.route("/", methods=["GET", "POST"])
def index():
    recommendations = []
    selected_movie = None

    if request.method == "POST":
        selected_movie = request.form.get("movie")
        recommendations = recommed(selected_movie)

    return render_template(
        "index.html",
        movies=movie_titles,
        recommendations=recommendations,
        selected_movie=selected_movie
    )

if __name__ == "__main__":
    app.run(debug=True)
