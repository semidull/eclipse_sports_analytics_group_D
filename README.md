# NBA Breakout Player Predictor

**Eclipse Analytics | Fall 2026 | Group D**

## Project Overview

The goal of this project is to develop a machine learning model that predicts whether an NBA player is likely to experience a breakout season based on their previous performance.

Using historical NBA player statistics, we will identify patterns that may indicate future improvement and train machine learning models to predict potential breakout players.

Our final deliverable will be an **interactive web application** where users can explore player statistics and view breakout predictions.

## Research Question

**Can we predict which NBA players are likely to have a breakout season based on their previous season's statistics?**

We will explore:

- Which statistics are most associated with breakout seasons?
- Can machine learning identify potential breakout players?
- How accurately can our models predict breakouts?
- Which features contribute most to a player's predicted breakout probability?

## Technologies

| Technology | Purpose |
|---|---|
| Python | Primary programming language |
| pandas | Data cleaning and manipulation |
| NumPy | Numerical calculations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualizations |
| scikit-learn | Machine learning |
| Jupyter Notebook | Data exploration and experimentation |
| Streamlit | Interactive web application |
| Plotly | Interactive dashboard visualizations |
| Git/GitHub | Version control and collaboration |

## Dataset

We plan to use historical NBA player statistics covering approximately the 2020–21 through 2025–26 seasons.

**Dataset Source:**

[NBA/ABA/BAA Stats — Kaggle](https://www.kaggle.com/datasets/sumitrodatta/nba-aba-baa-stats)

Potential features include:

- Points per game (PTS)
- Assists per game (AST)
- Rebounds per game (TRB)
- Minutes per game (MP)
- Field goal percentage (FG%)
- Three-point percentage (3P%)
- Player age
- Previous season performance

We will use historical player-season data to predict whether a player breaks out in the following season.

## Breakout Definition

For this project, a breakout season is defined as a significant increase in scoring production by a young NBA player.

A player is classified as a breakout player (`breakout = 1`) if they meet **all** of the following criteria:

- Their points per game increase by at least **5.0 PPG** compared to the previous season.
- They average at least **20 minutes per game** during the breakout season.
- They play at least **40 games** during the breakout season.
- They are **25 years old or younger** at the start of the breakout season.

To establish a reliable baseline, players must have participated in at least 20 games during the previous season.

Players who meet the baseline eligibility requirement but fail one or more breakout criteria are labeled `breakout = 0`, except where the next season's data is unavailable.

The machine learning models will use statistics from the previous season to predict breakout status in the following season.

## Machine Learning Approach

We plan to implement and compare the following models:

### 1. Logistic Regression (Baseline)

Our initial model will estimate the probability that a player experiences a breakout season.

This provides a baseline to compare against more advanced models.

### 2. Random Forest Classifier

A tree-based machine learning model that can identify more complex relationships between player statistics.

### 3. Model Evaluation

We will evaluate our models using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

We will also investigate feature importance to understand which statistics contribute most to predictions.

**Note:** Our definition of a breakout season will be finalized during the research and data preparation phase.

## Project Structure

```text
eclipse-nba-breakout-predictor/
│
├── data/             # NBA datasets
├── notebooks/        # Data exploration and experiments
├── src/              # Data preprocessing and ML models
├── figures/          # Graphs and visualizations
├── app/              # Streamlit dashboard
├── requirements.txt  # Python dependencies
└── README.md         # Project documentation
```

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/eclipse-nba-breakout-predictor.git
```

Replace `YOUR-USERNAME` with the repository owner's GitHub username.

### 2. Navigate to the Project

```bash
cd eclipse-nba-breakout-predictor
```

### 3. Install Dependencies

Make sure Python is installed, then run:

```bash
python -m pip install -r requirements.txt
```

### 4. Begin Working

Members can use Jupyter Notebook or their preferred Python IDE to explore datasets and develop models.

## Project Timeline

| Week | Goals |
|---|---|
| Week 3 | Finalize project idea and research question |
| Week 4 | Define breakout criteria and receive project approval |
| Week 5 | Clean dataset and perform exploratory data analysis |
| Week 6 | Engineer features and build Logistic Regression baseline |
| Week 7 | Train Random Forest and evaluate models |
| Week 8 | Mid-quarter presentation and initial dashboard |
| Week 9 | Improve models and develop interactive application |
| Week 10 | Final presentation and completed project |

*Timeline is subject to adjustment based on team progress.*

## Team Collaboration

All members are encouraged to participate in every stage of the project, including data cleaning, visualization, machine learning, and presentation preparation.

We will use GitHub to collaborate, track progress, and maintain our code.

Recommended workflow:

1. Pull the latest changes before starting work.
2. Create a separate branch for your changes.
3. Write and test your code.
4. Commit changes with descriptive messages.
5. Push your branch and open a pull request.
6. Review and merge changes into the main branch.

## Final Deliverables

- Cleaned NBA player dataset
- Exploratory data analysis and visualizations
- Trained machine learning models
- Model evaluation and comparison
- Interactive Streamlit application
- Final project presentation

## Project Team

**Organization:** Eclipse Analytics

**Project Manager:** Matthew Riwong

**Team:** Group D — Fall 2026

---

*This project is developed for educational purposes as part of Eclipse Analytics.*
