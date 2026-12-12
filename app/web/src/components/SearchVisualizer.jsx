import { useMemo } from 'react';
import './SearchVisualizer.css';

export default function SearchVisualizer({ events = [], active = false, compact = false }) {
  const ceEvents = useMemo(() => events.filter(e => e.stage === 'ce_rl'), [events]);
  const latest = ceEvents[ceEvents.length - 1] || null;
  const lastStage = events[events.length - 1] || null;

  const sparkline = useMemo(() => {
    if (ceEvents.length === 0) return null;
    const w = 220;
    const h = 68;
    const vals = ceEvents.map(e => Number(e.best_margin ?? 0));
    const minV = Math.min(...vals, -0.5);
    const maxV = Math.max(...vals, 0.25);
    const span = Math.max(1e-4, maxV - minV);
    const pts = vals.map((v, i) => {
      const x = ceEvents.length === 1 ? w / 2 : (i / (ceEvents.length - 1)) * (w - 16) + 8;
      const y = h - 8 - ((v - minV) / span) * (h - 16);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    });
    const zeroY = h - 8 - ((0 - minV) / span) * (h - 16);
    return { w, h, poly: pts.join(' '), zeroY };
  }, [ceEvents]);

  const liveGraph = useMemo(() => {
    if (!latest || !latest.nodes) return null;
    const n = latest.nodes;
    const r = 46;
    const cx = 64;
    const cy = 60;
    const coords = Array.from({ length: n }, (_, i) => {
      const a = -Math.PI / 2 + (2 * Math.PI * i) / n;
      return { x: cx + r * Math.cos(a), y: cy + r * Math.sin(a) };
    });
    return { coords, edges: latest.edges || [], n };
  }, [latest]);

  if (!events || events.length === 0) return null;

  const headline = latest
    ? `CE-RL Order n=${latest.order} · Gen ${latest.generation}/${latest.max_generations} · Best Margin ${Number(latest.best_margin).toFixed(4)}`
    : lastStage?.message ||
      (lastStage?.stage === 'route'
        ? `Routed via ${lastStage.route_source || 'controller'} → ${lastStage.route}`
        : lastStage?.stage === 'translated'
          ? `Parsed ${lastStage.graph_class} (${lastStage.translator_source})`
          : 'Evaluating mathematical kernel…');

  return (
    <div className={`sv-box ${compact ? 'sv-box--compact' : ''}`}>
      <div className="sv-header">
        <span className={`sv-dot ${active ? 'sv-dot--pulse' : ''}`} />
        <span className="sv-title">{active ? 'Live Search Telemetry' : 'Search Telemetry'}</span>
        <span className="sv-headline">{headline}</span>
      </div>

      {(liveGraph || sparkline) && (
        <div className="sv-grid">
          {liveGraph && (
            <div className="sv-pane">
              <div className="sv-pane__label">Best Candidate Graph (n={liveGraph.n}, m={liveGraph.edges.length})</div>
              <svg viewBox="0 0 128 120" className="sv-svg-graph">
                {liveGraph.edges.map(([u, v], idx) => {
                  const a = liveGraph.coords[u];
                  const b = liveGraph.coords[v];
                  if (!a || !b) return null;
                  return <line key={idx} x1={a.x} y1={a.y} x2={b.x} y2={b.y} className="sv-edge" />;
                })}
                {liveGraph.coords.map((pt, idx) => (
                  <circle key={idx} cx={pt.x} cy={pt.y} r="3.8" className="sv-node" />
                ))}
              </svg>
            </div>
          )}

          {sparkline && (
            <div className="sv-pane">
              <div className="sv-pane__label">Violation Margin (LHS − RHS, &gt;0 refutes)</div>
              <svg viewBox={`0 0 ${sparkline.w} ${sparkline.h}`} className="sv-spark">
                <line
                  x1="0"
                  y1={sparkline.zeroY}
                  x2={sparkline.w}
                  y2={sparkline.zeroY}
                  className="sv-zero-line"
                />
                <polyline fill="none" points={sparkline.poly} className="sv-line" />
              </svg>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
