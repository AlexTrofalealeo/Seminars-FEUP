# Seminários 2025/2026

> This repository contains the practical assignments for the **`Seminars`** course in the **`Master's in Informatics and Computing Engineering (MEIC)`** at **`FEUP (Faculdade de Engenharia da Universidade do Porto)`**, academic year 2025/2026.

## Modules

### [RDM (Research Data Management)](https://gitlab.up.pt/up202108671/unesco-whc-sites)

> This project develops a **Metadata Application Profile (MAP)** for UNESCO World Heritage Sites, following the FAIR principles (Findable, Accessible, Interoperable, Reusable) for Research Data Management. The work involves designing a custom RDF vocabulary to describe World Heritage Sites, creating SHACL shapes for data validation, and transforming the original UNESCO CSV dataset into validated RDF/Turtle format. The pipeline covers the full data lifecycle: data cleaning and enrichment of the raw CSV dataset, definition of a domain-specific ontology with classes and properties (including site category, region, UNESCO criteria, danger status, transboundary status, area, and justification), SHACL-based constraint validation ensuring data quality and consistency, and publication of the final knowledge graph as linked data.
>
> **Technologies:** RDF, Turtle (.ttl), SPARQL, SHACL, CSV, Python


**Final Grade:** 18.15/20

#### Group - G2

* Alexandre Santos ([AlexTrofalealeo](https://github.com/AlexTrofalealeo))
* Pedro Plácido ([PedroBasilioPlacido](https://github.com/PedroBasilioPlacido))

---

### [TDBM (The Data Behind the Music)](./TDBM)

> This project investigates **"What makes a good summer song?"** by analyzing Spotify global charts data to identify audio features that distinguish summer hits from non-summer tracks. The analysis pipeline includes data cleaning and preprocessing of the Spotify 200 dataset (filtering for global charts, handling missing values, extracting temporal features), exploratory data analysis with statistical hypothesis testing (t-tests, chi-squared tests) to compare audio feature distributions between summer months (June–August) and control months, and machine learning classification using Decision Trees, Random Forests, and Multi-Layer Perceptrons to predict whether a track is a summer hit based on its audio features (danceability, energy, loudness, valence, acousticness, instrumentalness, speechiness, tempo, duration, mode). Feature importance analysis via permutation importance and SHAP values reveals the most predictive characteristics of summer songs.
>
> **Technologies:** Python, Jupyter Notebook, pandas, NumPy, scikit-learn, SciPy, matplotlib, seaborn, imbalanced-learn


**Final Grade:** 17.7/20

#### Group - G3

* Alexandre Santos
* Hugo Gomes
* Luís Tavares
* Pedro Plácido
