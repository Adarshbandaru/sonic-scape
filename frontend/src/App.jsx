import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Database,
  FileUp,
  Gauge,
  Loader2,
  Network,
  RefreshCw,
  Search,
  SlidersHorizontal,
  Sparkles,
  Table2,
  UploadCloud,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";
import "./App.css";

const API_BASE = "http://localhost:8000";
const CLUSTER_COLORS = [
  "#22d3ee",
  "#fb7185",
  "#a3e635",
  "#facc15",
  "#c084fc",
  "#fb923c",
  "#5eead4",
  "#60a5fa",
  "#f472b6",
  "#34d399",
  "#f97316",
  "#818cf8",
];

const NAV_ITEMS = [
  { id: "overview", label: "Overview", icon: BarChart3 },
  { id: "upload", label: "Upload Studio", icon: FileUp },
  { id: "model", label: "Model Lab", icon: SlidersHorizontal },
  { id: "anomalies", label: "Anomalies", icon: AlertTriangle },
  { id: "data", label: "Data Preview", icon: Table2 },
];

function formatNumber(value) {
  return new Intl.NumberFormat("en-US").format(Math.round(value || 0));
}

function formatDecimal(value, digits = 3) {
  return Number(value || 0).toFixed(digits);
}

function MetricCard({ icon: Icon, label, value, accent, helper }) {
  return (
    <section className="metric-card">
      <div className="metric-glow" style={{ background: accent }} />
      <div className="metric-topline">
        <span className="metric-icon" style={{ color: accent }}>
          <Icon size={22} strokeWidth={2.2} />
        </span>
        <span>{label}</span>
      </div>
      <div className="metric-value">{value}</div>
      <p className="metric-helper">{helper}</p>
    </section>
  );
}

function buildScatterGroups(points, projection) {
  const clusters = [...new Set(points.map((point) => point.cluster))].sort((a, b) => a - b);
  return clusters.map((cluster) => ({
    cluster,
    color: CLUSTER_COLORS[cluster % CLUSTER_COLORS.length],
    data: points
      .filter((point) => point.cluster === cluster)
      .map((point) => ({
        x: point[projection].x,
        y: point[projection].y,
        z: 42,
        trackName: point.track_name,
        artist: point.track_artist,
        genre: point.playlist_genre,
        subgenre: point.playlist_subgenre,
        cluster: point.cluster,
      })),
  }));
}

function ChartTooltip({ active, payload }) {
  if (!active || !payload?.length) return null;
  const point = payload[0].payload;
  return (
    <div className="chart-tooltip">
      <strong>{point.trackName}</strong>
      <span>{point.artist}</span>
      <small>
        {point.genre} / {point.subgenre}
      </small>
      <small>Cluster {point.cluster}</small>
    </div>
  );
}

function ScatterPanel({ title, subtitle, points, projection }) {
  const groups = useMemo(() => buildScatterGroups(points, projection), [points, projection]);
  return (
    <section className="plot-panel">
      <div className="panel-heading">
        <div>
          <h2>{title}</h2>
          <p>{subtitle}</p>
        </div>
        <div className="panel-chip">{projection.toUpperCase()}</div>
      </div>
      <div className="chart-frame">
        <ResponsiveContainer width="100%" height={520}>
          <ScatterChart margin={{ top: 18, right: 18, bottom: 26, left: 4 }}>
            <CartesianGrid stroke="rgba(148, 163, 184, 0.13)" />
            <XAxis type="number" dataKey="x" tick={{ fill: "#94a3b8", fontSize: 12 }} tickLine={false} />
            <YAxis type="number" dataKey="y" tick={{ fill: "#94a3b8", fontSize: 12 }} tickLine={false} />
            <ZAxis type="number" dataKey="z" range={[36, 36]} />
            <Tooltip cursor={{ stroke: "rgba(226, 232, 240, 0.28)" }} content={<ChartTooltip />} />
            {groups.map((group) => (
              <Scatter key={group.cluster} data={group.data} fill={group.color} fillOpacity={0.82} />
            ))}
          </ScatterChart>
        </ResponsiveContainer>
      </div>
      <div className="cluster-legend">
        {groups.map((group) => (
          <span key={group.cluster}>
            <i style={{ background: group.color }} />
            Cluster {group.cluster}
          </span>
        ))}
      </div>
    </section>
  );
}

function DataTable({ rows }) {
  const columns = useMemo(() => Object.keys(rows?.[0] || {}).slice(0, 10), [rows]);
  if (!rows?.length) return <p className="empty-copy">No rows available.</p>;
  return (
    <div className="data-table-wrap">
      <table className="data-table">
        <thead>
          <tr>{columns.map((column) => <th key={column}>{column}</th>)}</tr>
        </thead>
        <tbody>
          {rows.map((row, rowIndex) => (
            <tr key={`${rowIndex}-${row.track_name || rowIndex}`}>
              {columns.map((column) => (
                <td key={column}>{String(row[column] ?? "")}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function App() {
  const [analytics, setAnalytics] = useState(null);
  const [activeTab, setActiveTab] = useState("overview");
  const [error, setError] = useState("");
  const [isLoading, setIsLoading] = useState(true);
  const [uploadStatus, setUploadStatus] = useState("");
  const [search, setSearch] = useState("");
  const [modelConfig, setModelConfig] = useState({
    k: 5,
    tsneSampleSize: 3000,
    contamination: 0.02,
  });

  async function loadAnalytics(nextConfig = modelConfig) {
    try {
      setIsLoading(true);
      setError("");
      const params = new URLSearchParams({
        k: nextConfig.k,
        tsne_sample_size: nextConfig.tsneSampleSize,
        contamination: nextConfig.contamination,
      });
      const response = await fetch(`${API_BASE}/api/analytics?${params.toString()}`);
      if (!response.ok) throw new Error(`API returned ${response.status}`);
      setAnalytics(await response.json());
    } catch (requestError) {
      setError(`Could not load analytics. Make sure FastAPI is running. ${requestError.message}`);
    } finally {
      setIsLoading(false);
    }
  }

  useEffect(() => {
    loadAnalytics();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function uploadDataset(event) {
    const file = event.target.files?.[0];
    if (!file) return;

    const formData = new FormData();
    formData.append("file", file);
    setUploadStatus("Uploading and validating CSV...");
    setError("");

    try {
      const response = await fetch(`${API_BASE}/api/dataset/upload`, {
        method: "POST",
        body: formData,
      });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail || "Upload failed");
      setUploadStatus(`${payload.name} loaded with ${formatNumber(payload.rows_after_cleaning)} clean rows.`);
      await loadAnalytics();
      setActiveTab("overview");
    } catch (uploadError) {
      setUploadStatus("");
      setError(uploadError.message);
    } finally {
      event.target.value = "";
    }
  }

  async function resetDataset() {
    setUploadStatus("Resetting to default Spotify dataset...");
    await fetch(`${API_BASE}/api/dataset/reset`, { method: "POST" });
    setUploadStatus("Default Spotify dataset restored.");
    await loadAnalytics();
  }

  function updateConfig(key, value) {
    setModelConfig((current) => ({ ...current, [key]: value }));
  }

  const points = analytics?.embeddings?.points ?? [];
  const previewRows = analytics?.tables?.preview ?? [];
  const anomalyRows = analytics?.tables?.top_anomalies ?? [];
  const featureSummary = analytics?.tables?.feature_summary ?? {};
  const clusterSizes = analytics?.kmeans?.cluster_sizes ?? [];
  const filteredPreview = previewRows.filter((row) =>
    JSON.stringify(row).toLowerCase().includes(search.toLowerCase()),
  );

  return (
    <main className="min-h-screen overflow-hidden bg-slate-950 text-slate-100">
      <div className="ambient ambient-cyan" />
      <div className="ambient ambient-rose" />

      <div className="mx-auto flex w-full max-w-[1800px] flex-col gap-6 px-5 py-6 sm:px-8 lg:px-10">
        <header className="hero-shell compact">
          <nav className="top-nav">
            <div className="brand-mark">
              <Sparkles size={18} />
              Sonic-Scape
            </div>
            <div className="api-pill">
              <span className={error ? "status-dot offline" : "status-dot"} />
              {error ? "Needs attention" : "Live FastAPI feed"}
            </div>
          </nav>
          <section className="hero-content compact">
            <div>
              <p className="eyebrow">Custom Dataset Audio Intelligence</p>
              <h1>
                Analyze any numeric dataset,
                <span> not just Spotify.</span>
              </h1>
              <p className="hero-copy">
                Upload CSV files, tune clustering, inspect anomalies, compare PCA and t-SNE maps,
                and preview the data powering each model run.
              </p>
            </div>
            <div className="hero-stat">
              <Network size={24} />
              <div>
                <strong>{analytics?.kmeans?.k ?? modelConfig.k}</strong>
                <span>active clusters</span>
              </div>
            </div>
          </section>
        </header>

        <nav className="dashboard-nav">
          {NAV_ITEMS.map(({ id, label, icon: Icon }) => (
            <button key={id} className={activeTab === id ? "active" : ""} onClick={() => setActiveTab(id)}>
              <Icon size={17} />
              {label}
            </button>
          ))}
        </nav>

        {isLoading && (
          <section className="loading-shell">
            <Loader2 className="animate-spin text-cyan-300" size={28} />
            <div>
              <h2>Building the model workspace</h2>
              <p>Loading data, scaling features, clustering, and projecting embeddings.</p>
            </div>
          </section>
        )}

        {error && !isLoading && (
          <section className="error-shell">
            <AlertTriangle size={22} />
            <p>{error}</p>
          </section>
        )}

        {analytics && !isLoading && (
          <>
            {activeTab === "overview" && (
              <>
                <section className="dataset-strip">
                  <div>
                    <span>Active Dataset</span>
                    <strong>{analytics.dataset.name}</strong>
                    <p>{analytics.dataset.source === "uploaded" ? "Uploaded CSV" : "Default Spotify public dataset"}</p>
                  </div>
                  <div>
                    <span>Features Used</span>
                    <strong>{analytics.basic_stats.features_used.length}</strong>
                    <p>{analytics.basic_stats.features_used.join(", ")}</p>
                  </div>
                </section>

                <section className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-4">
                  <MetricCard icon={Database} label="Clean Rows" value={formatNumber(analytics.basic_stats.total_tracks)} accent="#22d3ee" helper="Rows after numeric validation" />
                  <MetricCard icon={Gauge} label="WCSS / Inertia" value={formatNumber(analytics.kmeans.inertia_wcss)} accent="#facc15" helper="Within-cluster compactness score" />
                  <MetricCard icon={Activity} label="Silhouette Score" value={formatDecimal(analytics.kmeans.silhouette_score)} accent="#a3e635" helper="Cluster separation quality" />
                  <MetricCard icon={AlertTriangle} label="Anomalies Found" value={formatNumber(analytics.isolation_forest.anomalies_detected)} accent="#fb7185" helper="Isolation Forest outlier rows" />
                </section>

                <section className="plot-grid">
                  <ScatterPanel title="PCA Projection" subtitle="Linear structure of the standardized feature space." points={points} projection="pca" />
                  <ScatterPanel title="t-SNE Projection" subtitle="Local neighborhoods and similarity pockets." points={points} projection="tsne" />
                </section>
              </>
            )}

            {activeTab === "upload" && (
              <section className="workspace-grid">
                <div className="tool-panel upload-panel">
                  <UploadCloud size={38} />
                  <h2>Upload Your CSV</h2>
                  <p>
                    Sonic-Scape automatically detects numeric columns, scales them, and reruns
                    clustering. Text columns like name, artist, genre, or category are used as labels.
                  </p>
                  <label className="upload-button">
                    <FileUp size={18} />
                    Choose CSV
                    <input type="file" accept=".csv" onChange={uploadDataset} />
                  </label>
                  <button className="ghost-button" onClick={resetDataset}>
                    <RefreshCw size={17} />
                    Restore Spotify Dataset
                  </button>
                  {uploadStatus && <p className="status-copy">{uploadStatus}</p>}
                </div>
                <div className="tool-panel">
                  <h2>Upload Rules</h2>
                  <ul className="feature-list">
                    <li>At least 2 numeric columns are required.</li>
                    <li>At least 10 valid rows are required after cleaning.</li>
                    <li>Spotify audio columns are prioritized when present.</li>
                    <li>For generic CSVs, the first 12 numeric columns are modeled.</li>
                  </ul>
                </div>
              </section>
            )}

            {activeTab === "model" && (
              <section className="workspace-grid">
                <div className="tool-panel">
                  <h2>Model Controls</h2>
                  <label>
                    Clusters: {modelConfig.k}
                    <input type="range" min="2" max="12" value={modelConfig.k} onChange={(event) => updateConfig("k", Number(event.target.value))} />
                  </label>
                  <label>
                    t-SNE sample: {formatNumber(modelConfig.tsneSampleSize)}
                    <input type="range" min="250" max="10000" step="250" value={modelConfig.tsneSampleSize} onChange={(event) => updateConfig("tsneSampleSize", Number(event.target.value))} />
                  </label>
                  <label>
                    Anomaly rate: {modelConfig.contamination}
                    <input type="range" min="0.005" max="0.1" step="0.005" value={modelConfig.contamination} onChange={(event) => updateConfig("contamination", Number(event.target.value))} />
                  </label>
                  <button className="primary-button" onClick={() => loadAnalytics()}>
                    <RefreshCw size={17} />
                    Rerun Analytics
                  </button>
                </div>
                <div className="tool-panel">
                  <h2>Cluster Sizes</h2>
                  <ResponsiveContainer width="100%" height={300}>
                    <BarChart data={clusterSizes}>
                      <CartesianGrid stroke="rgba(148, 163, 184, 0.12)" />
                      <XAxis dataKey="cluster" tick={{ fill: "#94a3b8" }} />
                      <YAxis tick={{ fill: "#94a3b8" }} />
                      <Tooltip contentStyle={{ background: "#0f172a", border: "1px solid rgba(148,163,184,.25)" }} />
                      <Bar dataKey="count" fill="#22d3ee" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <div className="tool-panel wide-panel">
                  <h2>Feature Summary</h2>
                  <DataTable rows={Object.entries(featureSummary).map(([feature, stats]) => ({ feature, ...stats }))} />
                </div>
              </section>
            )}

            {activeTab === "anomalies" && (
              <section className="tool-panel">
                <h2>Most Unusual Rows</h2>
                <p className="panel-copy">Lower anomaly scores indicate records that look least like the rest of the dataset.</p>
                <DataTable rows={anomalyRows} />
              </section>
            )}

            {activeTab === "data" && (
              <section className="tool-panel">
                <div className="table-toolbar">
                  <div>
                    <h2>Cleaned Data Preview</h2>
                    <p className="panel-copy">A quick view of the rows currently feeding the unsupervised pipeline.</p>
                  </div>
                  <label className="search-box">
                    <Search size={16} />
                    <input value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Search preview" />
                  </label>
                </div>
                <DataTable rows={filteredPreview} />
              </section>
            )}
          </>
        )}
      </div>
    </main>
  );
}
