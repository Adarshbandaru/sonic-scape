import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  Database,
  Gauge,
  Loader2,
  Network,
  Sparkles,
} from "lucide-react";
import {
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

const API_URL = "http://localhost:8000/api/analytics";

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

function formatNumber(value) {
  return new Intl.NumberFormat("en-US").format(Math.round(value));
}

function formatDecimal(value, digits = 3) {
  return Number(value).toFixed(digits);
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
  if (!active || !payload?.length) {
    return null;
  }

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
        <ResponsiveContainer width="100%" height={590}>
          <ScatterChart margin={{ top: 18, right: 18, bottom: 26, left: 4 }}>
            <CartesianGrid stroke="rgba(148, 163, 184, 0.13)" />
            <XAxis
              type="number"
              dataKey="x"
              tick={{ fill: "#94a3b8", fontSize: 12 }}
              axisLine={{ stroke: "rgba(148, 163, 184, 0.22)" }}
              tickLine={false}
              domain={["auto", "auto"]}
            />
            <YAxis
              type="number"
              dataKey="y"
              tick={{ fill: "#94a3b8", fontSize: 12 }}
              axisLine={{ stroke: "rgba(148, 163, 184, 0.22)" }}
              tickLine={false}
              domain={["auto", "auto"]}
            />
            <ZAxis type="number" dataKey="z" range={[38, 38]} />
            <Tooltip cursor={{ stroke: "rgba(226, 232, 240, 0.28)" }} content={<ChartTooltip />} />
            {groups.map((group) => (
              <Scatter
                key={group.cluster}
                name={`Cluster ${group.cluster}`}
                data={group.data}
                fill={group.color}
                fillOpacity={0.82}
              />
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

export default function App() {
  const [analytics, setAnalytics] = useState(null);
  const [error, setError] = useState("");
  const [isLoading, setIsLoading] = useState(true);

  useEffect(() => {
    let ignore = false;

    async function loadAnalytics() {
      try {
        setIsLoading(true);
        setError("");
        const response = await fetch(`${API_URL}?k=5&tsne_sample_size=3000`);

        if (!response.ok) {
          throw new Error(`API returned ${response.status}`);
        }

        const payload = await response.json();
        if (!ignore) {
          setAnalytics(payload);
        }
      } catch (requestError) {
        if (!ignore) {
          setError(
            `Could not load Sonic-Scape analytics. Make sure FastAPI is running on port 8000. ${requestError.message}`,
          );
        }
      } finally {
        if (!ignore) {
          setIsLoading(false);
        }
      }
    }

    loadAnalytics();

    return () => {
      ignore = true;
    };
  }, []);

  const points = analytics?.embeddings?.points ?? [];
  const totalTracks = analytics?.basic_stats?.total_tracks ?? 0;
  const wcss = analytics?.kmeans?.inertia_wcss ?? 0;
  const silhouette = analytics?.kmeans?.silhouette_score ?? 0;
  const anomalies = analytics?.isolation_forest?.anomalies_detected ?? 0;

  return (
    <main className="min-h-screen overflow-hidden bg-slate-950 text-slate-100">
      <div className="ambient ambient-cyan" />
      <div className="ambient ambient-rose" />

      <div className="mx-auto flex w-full max-w-[1800px] flex-col gap-7 px-5 py-6 sm:px-8 lg:px-10">
        <header className="hero-shell">
          <nav className="top-nav">
            <div className="brand-mark">
              <Sparkles size={18} />
              Sonic-Scape
            </div>
            <div className="api-pill">
              <span className={error ? "status-dot offline" : "status-dot"} />
              {error ? "API offline" : "Live FastAPI feed"}
            </div>
          </nav>

          <section className="hero-content">
            <div>
              <p className="eyebrow">Unsupervised Audio Intelligence</p>
              <h1>
                Spotify soundscapes,
                <span> clustered in real time.</span>
              </h1>
              <p className="hero-copy">
                A premium analytics cockpit for k-Means clustering, anomaly detection,
                PCA structure, and t-SNE neighborhood discovery across Spotify audio features.
              </p>
            </div>
            <div className="hero-stat">
              <Network size={24} />
              <div>
                <strong>{analytics?.kmeans?.k ?? 5}</strong>
                <span>active clusters</span>
              </div>
            </div>
          </section>
        </header>

        {isLoading && (
          <section className="loading-shell">
            <Loader2 className="animate-spin text-cyan-300" size={28} />
            <div>
              <h2>Building the sonic map</h2>
              <p>Fetching analytics from FastAPI and preparing high-density visualizations.</p>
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
            <section className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-4">
              <MetricCard
                icon={Database}
                label="Total Tracks"
                value={formatNumber(totalTracks)}
                accent="#22d3ee"
                helper="Cleaned rows after feature validation"
              />
              <MetricCard
                icon={Gauge}
                label="WCSS / Inertia"
                value={formatNumber(wcss)}
                accent="#facc15"
                helper="Within-cluster compactness score"
              />
              <MetricCard
                icon={Activity}
                label="Silhouette Score"
                value={formatDecimal(silhouette)}
                accent="#a3e635"
                helper="Cluster separation quality"
              />
              <MetricCard
                icon={AlertTriangle}
                label="Anomalies Found"
                value={formatNumber(anomalies)}
                accent="#fb7185"
                helper="Isolation Forest outlier tracks"
              />
            </section>

            <section className="plot-grid">
              <ScatterPanel
                title="PCA Projection"
                subtitle="Linear structure of the standardized Spotify audio feature space."
                points={points}
                projection="pca"
              />
              <ScatterPanel
                title="t-SNE Projection"
                subtitle="Local neighborhoods that reveal similar sonic personalities."
                points={points}
                projection="tsne"
              />
            </section>
          </>
        )}
      </div>
    </main>
  );
}
