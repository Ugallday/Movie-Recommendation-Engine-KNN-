# 🎬 Movie Recommendation Engine (KNN-Based)

An interactive command‑line movie recommendation system built in Python that generates personalized movie suggestions using a custom **K‑Nearest Neighbors (KNN)-style similarity algorithm**.  
The system analyzes movie metadata such as genres, title keywords, and release year to compute similarity between movies and recommend relevant titles.

It also integrates with the **OMDb API** to fetch IMDb ratings and movie posters dynamically.

---

## 🚀 Key Features Used in This Project

### 🧠 Recommendation System
- Custom KNN‑style similarity algorithm
- Distance metric based on:
  - Genre similarity  
  - Release year difference  
  - Title keyword overlap  
- Dynamic recommendations based on selected movies
- Random recommendations when no movie is selected

### 🔍 Search & Interaction
- Search movies by title
- Select movies to refine recommendations
- Personalized recommendations update in real time
- Command‑line interface with menu system

### 🌐 API Integration
- OMDb API integration
- Fetches:
  - IMDb ratings  
  - Movie posters  
- Caching system to reduce repeated API calls

### 🖼 Poster Handling
- Downloads posters locally
- Opens posters automatically on:
  - Windows  
  - macOS  
  - Linux  

### 🧹 Data Processing
- Extracts year from title
- Cleans movie titles
- Splits genres into lists
- Tokenizes title words
- Handles missing values gracefully

### 🏗 Software Design
- Object‑Oriented Python (OOP)
- Modular class structure
- Local caching for performance
- Cross‑platform support
- CLI application workflow

---

## 🛠 Tech Stack
- Python  
- Pandas  
- NumPy  
- Scikit‑learn  
- Requests  
- Pillow (PIL)  
- Regex  
- OOP Design  

---

## 📂 Dataset
Uses a `movies.csv` dataset containing:
- Movie titles  
- Genres  
- IMDb IDs  

*(Dataset can be replaced with any similar movie dataset.)*

---

## ▶️ How to Run

### 1. Install dependencies
```bash
pip install pandas numpy scikit-learn requests pillow
```

### 2. Place dataset
Put `movies.csv` in the project folder.

### 3. Run program
```bash
python movieReccomendationEngine.py
```

---

## 💡 Example Usage
- Select a movie from recommendations  
- Search for a movie  
- View posters  
- Get personalized suggestions  
- See IMDb ratings  

---

## 📈 Skills Demonstrated
- Recommendation system development  
- Data preprocessing  
- Similarity algorithms  
- API integration  
- CLI application design  
- Object‑oriented programming  
- Real‑world dataset handling  

---

## 📌 Notes
You will need an OMDb API key.  
Replace the key in the script if needed.

---

## ⭐ Short Repo Description
**Python movie recommendation engine using a KNN‑style similarity algorithm with IMDb API integration and interactive CLI.**
