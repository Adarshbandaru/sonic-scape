# Sonic-Scape: Spotify Audio Analytics

An end-to-end unsupervised learning web dashboard built with Python and Streamlit.

The app is zero-touch: it loads the Spotify songs dataset directly from the public raw GitHub URL, cleans the data, standardizes numeric audio features, runs k-Means clustering, evaluates clustering quality, detects anomalous tracks with Isolation Forest, and renders PCA plus t-SNE dashboards with Plotly.

## Run

```powershell
pip install -r requirements.txt
streamlit run app.py
```

## FastAPI Backend

```powershell
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

## React Frontend

```powershell
cd frontend
npm install
npm run dev
```

Then open:

```text
http://127.0.0.1:5173
```

Frontend packages used:

```powershell
npm create vite@latest frontend -- --template react
cd frontend
npm install
npm install -D tailwindcss@3 postcss autoprefixer
npm install recharts lucide-react
```

## Features

- Zero-touch public dataset loading
- CSV upload for custom numeric datasets
- Reset control to restore the default Spotify dataset
- Null cleaning and numeric audio feature selection
- StandardScaler preprocessing
- k-Means clustering with sidebar cluster control
- Inertia and Silhouette Score model metrics
- Isolation Forest anomaly detection
- Top 10 most anomalous tracks table
- Side-by-side 2D PCA and 2D t-SNE scatter plots
- Cluster profile radar chart
- Searchable model-scored data explorer
- React dashboard sections for overview, upload studio, model tuning, anomalies, and data preview
