import { useMemo, useRef, useState } from 'react';
import katex from 'katex';
import RichMathText from './RichMathText';
import './InlineWidgets.css';

const PLOT_W = 640;
const PLOT_H = 300;
const PAD = { left: 50, right: 20, top: 20, bottom: 34 };
const SERIES_COLORS = ['#f3f4f6', '#9ca3af', '#d1d5db', '#6b7280'];

function fmtTick(v) {
  if (Math.abs(v) < 1e-9) return '0';
  if (Math.abs(v) >= 1000 || (Math.abs(v) < 0.01 && v !== 0)) return v.toExponential(1);
  return Number(v.toFixed(2)).toString();
}

function niceTicks(minVal, maxVal, count = 5) {
  const span = maxVal - minVal;
  if (!(span > 0)) return [minVal];
  const rawStep = span / Math.max(1, count - 1);
  const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const norm = rawStep / mag;
  let nice = 1;
  if (norm > 5) nice = 10;
  else if (norm > 2.5) nice = 5;
  else if (norm > 1.5) nice = 2;
  const step = nice * mag;
  const start = Math.ceil(minVal / step) * step;
  const ticks = [];
  for (let v = start; v <= maxVal + step * 1e-6; v += step) {
    ticks.push(v);
  }
  return ticks;
}

function FunctionPlotWidget({ widget }) {
  const baseX = widget.x_range || [-5, 5];
  const baseY = widget.y_range || [-5, 5];
  const [zoom, setZoom] = useState(1);
  const [hover, setHover] = useState(null);
  const svgRef = useRef(null);

  const [xMin, xMax, yMin, yMax] = useMemo(() => {
    const cx = (baseX[0] + baseX[1]) / 2;
    const cy = (baseY[0] + baseY[1]) / 2;
    const rx = ((baseX[1] - baseX[0]) / 2) / zoom;
    const ry = ((baseY[1] - baseY[0]) / 2) / zoom;
    return [cx - rx, cx + rx, cy - ry, cy + ry];
  }, [baseX, baseY, zoom]);

  const innerW = PLOT_W - PAD.left - PAD.right;
  const innerH = PLOT_H - PAD.top - PAD.bottom;

  const toPxX = x => PAD.left + ((x - xMin) / Math.max(1e-9, xMax - xMin)) * innerW;
  const toPxY = y => PAD.top + (1 - (y - yMin) / Math.max(1e-9, yMax - yMin)) * innerH;

  const xTicks = useMemo(() => niceTicks(xMin, xMax, 6), [xMin, xMax]);
  const yTicks = useMemo(() => niceTicks(yMin, yMax, 5), [yMin, yMax]);

  const zeroX = xMin <= 0 && 0 <= xMax ? toPxX(0) : null;
  const zeroY = yMin <= 0 && 0 <= yMax ? toPxY(0) : null;

  const shadePath = useMemo(() => {
    const shade = widget.shade;
    if (!shade) return '';
    const targetSeries = widget.series?.[shade.series_index ?? 0];
    if (!targetSeries) return '';
    const pts = [];
    for (const seg of targetSeries.segments || []) {
      for (const [px, py] of seg) {
        if (px >= shade.x_min - 1e-6 && px <= shade.x_max + 1e-6) {
          pts.push([px, py]);
        }
      }
    }
    if (pts.length < 2) return '';
    const baseLineY = toPxY(Math.min(Math.max(0, yMin), yMax));
    const dParts = [`M ${toPxX(pts[0][0]).toFixed(1)} ${baseLineY.toFixed(1)}`];
    for (const [px, py] of pts) {
      dParts.push(`L ${toPxX(px).toFixed(1)} ${toPxY(py).toFixed(1)}`);
    }
    dParts.push(`L ${toPxX(pts[pts.length - 1][0]).toFixed(1)} ${baseLineY.toFixed(1)} Z`);
    return dParts.join(' ');
  }, [widget.shade, widget.series, xMin, xMax, yMin, yMax]);

  const handleMouseMove = e => {
    if (!svgRef.current) return;
    const rect = svgRef.current.getBoundingClientRect();
    const svgX = ((e.clientX - rect.left) / rect.width) * PLOT_W;
    const svgY = ((e.clientY - rect.top) / rect.height) * PLOT_H;
    if (svgX < PAD.left || svgX > PLOT_W - PAD.right || svgY < PAD.top || svgY > PLOT_H - PAD.bottom) {
      setHover(null);
      return;
    }
    const worldX = xMin + ((svgX - PAD.left) / innerW) * (xMax - xMin);
    let nearest = null;
    let bestDist = Infinity;
    for (const seg of widget.series?.[0]?.segments || []) {
      for (const [px, py] of seg) {
        const d = Math.abs(px - worldX);
        if (d < bestDist) {
          bestDist = d;
          nearest = { x: px, y: py };
        }
      }
    }
    if (nearest) {
      setHover({ x: nearest.x, y: nearest.y, cx: toPxX(nearest.x), cy: toPxY(nearest.y) });
    }
  };

  const clipId = useMemo(() => `plot-clip-${Math.random().toString(36).slice(2, 9)}`, []);

  return (
    <div className="iw-card">
      <div className="iw-head">
        <div className="iw-title">{widget.title || 'Function Plot'}</div>
        <div className="iw-actions">
          {hover && (
            <span className="iw-coord">
              ({hover.x.toFixed(3)}, {hover.y.toFixed(3)})
            </span>
          )}
          <button type="button" className="iw-btn" onClick={() => setZoom(z => Math.min(8, z * 1.4))} title="Zoom in">
            +
          </button>
          <button type="button" className="iw-btn" onClick={() => setZoom(z => Math.max(0.25, z / 1.4))} title="Zoom out">
            −
          </button>
          {zoom !== 1 && (
            <button type="button" className="iw-btn" onClick={() => setZoom(1)}>
              Reset
            </button>
          )}
        </div>
      </div>

      <svg
        ref={svgRef}
        viewBox={`0 0 ${PLOT_W} ${PLOT_H}`}
        className="iw-svg"
        onMouseMove={handleMouseMove}
        onMouseLeave={() => setHover(null)}
      >
        <defs>
          <clipPath id={clipId}>
            <rect x={PAD.left} y={PAD.top} width={innerW} height={innerH} />
          </clipPath>
        </defs>

        {xTicks.map((t, i) => {
          const px = toPxX(t);
          return (
            <g key={`xt-${i}`}>
              <line x1={px} y1={PAD.top} x2={px} y2={PLOT_H - PAD.bottom} className="iw-grid" />
              <text x={px} y={PLOT_H - PAD.bottom + 16} textAnchor="middle" className="iw-tick">
                {fmtTick(t)}
              </text>
            </g>
          );
        })}
        {yTicks.map((t, i) => {
          const py = toPxY(t);
          return (
            <g key={`yt-${i}`}>
              <line x1={PAD.left} y1={py} x2={PLOT_W - PAD.right} y2={py} className="iw-grid" />
              <text x={PAD.left - 8} y={py + 4} textAnchor="end" className="iw-tick">
                {fmtTick(t)}
              </text>
            </g>
          );
        })}

        {zeroX !== null && <line x1={zeroX} y1={PAD.top} x2={zeroX} y2={PLOT_H - PAD.bottom} className="iw-axis" />}
        {zeroY !== null && <line x1={PAD.left} y1={zeroY} x2={PLOT_W - PAD.right} y2={zeroY} className="iw-axis" />}

        <g clipPath={`url(#${clipId})`}>
          {shadePath && <path d={shadePath} className="iw-shade" />}

          {(widget.series || []).map((ser, sIdx) => {
            const stroke = SERIES_COLORS[sIdx % SERIES_COLORS.length];
            const pathD = (ser.segments || [])
              .map(seg =>
                seg
                  .map(([px, py], ptIdx) => `${ptIdx === 0 ? 'M' : 'L'} ${toPxX(px).toFixed(1)} ${toPxY(py).toFixed(1)}`)
                  .join(' ')
              )
              .join(' ');
            return (
              <path
                key={sIdx}
                d={pathD}
                fill="none"
                stroke={stroke}
                strokeWidth={sIdx === 0 ? 2.2 : 1.7}
                strokeDasharray={ser.dashed ? '6 4' : undefined}
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            );
          })}

          {(widget.markers || []).map((mk, mIdx) => {
            const mx = toPxX(mk.x);
            const my = toPxY(mk.y);
            return (
              <g key={`mk-${mIdx}`}>
                <circle cx={mx} cy={my} r={5} className="iw-marker" />
                {mk.label && (
                  <text x={mx} y={Math.max(PAD.top + 14, my - 10)} textAnchor="middle" className="iw-marker-label">
                    {mk.label}
                  </text>
                )}
              </g>
            );
          })}

          {hover && (
            <g>
              <line x1={hover.cx} y1={PAD.top} x2={hover.cx} y2={PLOT_H - PAD.bottom} className="iw-crosshair" />
              <line x1={PAD.left} y1={hover.cy} x2={PLOT_W - PAD.right} y2={hover.cy} className="iw-crosshair" />
              <circle cx={hover.cx} cy={hover.cy} r={4.5} className="iw-hover-dot" />
            </g>
          )}
        </g>

        <rect x={PAD.left} y={PAD.top} width={innerW} height={innerH} className="iw-frame" />
      </svg>

      {(widget.series || []).length > 1 && (
        <div className="iw-legend">
          {widget.series.map((ser, sIdx) => (
            <span key={sIdx} className="iw-legend-item">
              <span
                className={`iw-legend-swatch ${ser.dashed ? 'is-dashed' : ''}`}
                style={{ borderColor: SERIES_COLORS[sIdx % SERIES_COLORS.length] }}
              />
              <RichMathText text={ser.label} />
            </span>
          ))}
        </div>
      )}
    </div>
  );
}

function SpectrumChartWidget({ widget }) {
  const values = widget.values || [];
  const [hovered, setHovered] = useState(null);
  if (values.length === 0) return null;

  const w = 640;
  const h = 180;
  const pad = { left: 42, right: 16, top: 18, bottom: 28 };
  const innerW = w - pad.left - pad.right;
  const innerH = h - pad.top - pad.bottom;

  const minV = Math.min(0, ...values);
  const maxV = Math.max(0, ...values);
  const span = Math.max(1e-6, maxV - minV);
  const zeroY = pad.top + ((maxV - 0) / span) * innerH;
  const slotW = innerW / values.length;
  const barW = Math.min(38, Math.max(6, slotW * 0.64));

  return (
    <div className="iw-card">
      <div className="iw-head">
        <div className="iw-title">{widget.title || 'Eigenvalue Spectrum'}</div>
        {hovered !== null && (
          <span className="iw-coord">
            λ{hovered + 1} = {values[hovered]}
          </span>
        )}
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="iw-svg">
        <line x1={pad.left} y1={zeroY} x2={w - pad.right} y2={zeroY} className="iw-axis" />
        <text x={pad.left - 8} y={pad.top + 8} textAnchor="end" className="iw-tick">
          {fmtTick(maxV)}
        </text>
        {minV < 0 && (
          <text x={pad.left - 8} y={h - pad.bottom} textAnchor="end" className="iw-tick">
            {fmtTick(minV)}
          </text>
        )}
        {values.map((val, idx) => {
          const valY = pad.top + ((maxV - val) / span) * innerH;
          const bx = pad.left + idx * slotW + (slotW - barW) / 2;
          const by = Math.min(valY, zeroY);
          const bh = Math.max(2, Math.abs(valY - zeroY));
          return (
            <g key={idx} onMouseEnter={() => setHovered(idx)} onMouseLeave={() => setHovered(null)}>
              <rect
                x={bx}
                y={by}
                width={barW}
                height={bh}
                rx={3}
                className={val >= 0 ? 'iw-bar-pos' : 'iw-bar-neg'}
              />
              {values.length <= 10 && (
                <text x={bx + barW / 2} y={h - 8} textAnchor="middle" className="iw-tick">
                  {val}
                </text>
              )}
            </g>
          );
        })}
      </svg>
    </div>
  );
}

function ProofStepsWidget({ widget }) {
  const steps = widget.steps || [];
  if (steps.length === 0) return null;
  return (
    <div className="iw-card">
      <div className="iw-head">
        <div className="iw-title">{widget.title || 'Proof Steps'}</div>
      </div>
      <div className="iw-steps">
        {steps.map((st, idx) => {
          let html = st.goal_latex || '';
          try {
            html = katex.renderToString(st.goal_latex || '', { throwOnError: false, displayMode: false });
          } catch {
            html = st.goal_latex || '';
          }
          return (
            <div key={idx} className="iw-step">
              <span className="iw-step-num">{st.step === 0 ? '•' : st.step}</span>
              <div className="iw-step-body">
                <div className="iw-step-title">
                  <RichMathText text={st.title} />
                </div>
                {st.goal_latex && (
                  <div className="iw-step-math" dangerouslySetInnerHTML={{ __html: html }} />
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

function NetworkGraphWidget({ widget }) {
  if (!widget.graph6) return null;
  return (
    <div className="iw-card iw-network">
      <img
        src={`/api/graph.png?g6=${encodeURIComponent(widget.graph6)}`}
        alt={widget.title || 'Graph figure'}
        className="iw-network-img"
      />
      <div className="iw-network-info">
        <div className="iw-title">
          <RichMathText text={widget.title || 'Counterexample Graph'} />
        </div>
        <div className="iw-network-stats">
          {widget.num_nodes != null && <span>{widget.num_nodes} vertices</span>}
          {widget.num_edges != null && <span>· {widget.num_edges} edges</span>}
        </div>
      </div>
    </div>
  );
}

function ConjectureListWidget({ widget, onAsk }) {
  const items = widget.items || [];
  if (items.length === 0) return null;
  return (
    <div className="iw-card">
      <div className="iw-head">
        <div className="iw-title">{widget.title || 'Generated Conjectures'}</div>
      </div>
      <div className="iw-conj-list">
        {items.map((item, idx) => {
          let html = item.latex || '';
          try {
            html = katex.renderToString(item.latex || '', { throwOnError: false, displayMode: false });
          } catch {
            html = item.latex || '';
          }
          return (
            <div key={idx} className="iw-conj-row">
              <div className="iw-conj-main">
                <div className="iw-conj-math" dangerouslySetInnerHTML={{ __html: html }} />
                <div className="iw-conj-status">
                  {item.screen_violations === 0
                    ? 'Holds on 64 test graphs'
                    : `Disproved on ${item.screen_violations} graph(s)`}
                </div>
              </div>
              {onAsk && (
                <button
                  type="button"
                  className="iw-test-btn"
                  onClick={() => onAsk(`For connected graphs, prove or disprove ${item.latex}`)}
                >
                  Test
                </button>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}

function ContourPlotWidget({ widget }) {
  const grid = widget.grid || [];
  const rows = grid.length;
  const cols = rows > 0 ? grid[0].length : 0;
  const xRange = widget.x_range || [-5, 5];
  const yRange = widget.y_range || [-5, 5];
  const zMin = Number(widget.z_min ?? 0);
  const zMax = Number(widget.z_max ?? 1);
  const [hover, setHover] = useState(null);
  if (!rows || !cols) return null;

  const w = 540;
  const h = 320;
  const pad = { left: 46, right: 18, top: 18, bottom: 32 };
  const iw = w - pad.left - pad.right;
  const ih = h - pad.top - pad.bottom;
  const cw = iw / cols;
  const ch = ih / rows;
  const zSpan = Math.max(1e-9, zMax - zMin);

  const zeroX = xRange[0] <= 0 && 0 <= xRange[1] ? pad.left + ((0 - xRange[0]) / Math.max(1e-9, xRange[1] - xRange[0])) * iw : null;
  const zeroY = yRange[0] <= 0 && 0 <= yRange[1] ? pad.top + (1 - (0 - yRange[0]) / Math.max(1e-9, yRange[1] - yRange[0])) * ih : null;

  return (
    <div className="iw-card">
      <div className="iw-head">
        <div className="iw-title">{widget.title || '2D Heatmap'}</div>
        {hover ? (
          <span className="iw-coord">
            ({hover.x.toFixed(2)}, {hover.y.toFixed(2)}) → z = {hover.z.toFixed(3)}
          </span>
        ) : (
          <span className="iw-coord">
            {fmtTick(zMin)} .. {fmtTick(zMax)}
          </span>
        )}
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="iw-svg" onMouseLeave={() => setHover(null)}>
        {grid.map((rowArr, rIdx) => {
          const wy = yRange[0] + ((rIdx + 0.5) / rows) * (yRange[1] - yRange[0]);
          const py = pad.top + (rows - 1 - rIdx) * ch;
          return rowArr.map((val, cIdx) => {
            if (val === null || val === undefined) return null;
            const wx = xRange[0] + ((cIdx + 0.5) / cols) * (xRange[1] - xRange[0]);
            const t = Math.min(1, Math.max(0, (Number(val) - zMin) / zSpan));
            const lum = Math.round(24 + t * 210);
            return (
              <rect
                key={`${rIdx}-${cIdx}`}
                x={pad.left + cIdx * cw}
                y={py}
                width={cw + 0.4}
                height={ch + 0.4}
                fill={`rgb(${lum}, ${lum + 1}, ${Math.min(255, lum + 4)})`}
                onMouseEnter={() => setHover({ x: wx, y: wy, z: Number(val) })}
              />
            );
          });
        })}
        {zeroX !== null && <line x1={zeroX} y1={pad.top} x2={zeroX} y2={h - pad.bottom} className="iw-axis" />}
        {zeroY !== null && <line x1={pad.left} y1={zeroY} x2={w - pad.right} y2={zeroY} className="iw-axis" />}
        <text x={pad.left} y={h - 10} className="iw-tick">{fmtTick(xRange[0])}</text>
        <text x={w - pad.right} y={h - 10} textAnchor="end" className="iw-tick">{fmtTick(xRange[1])}</text>
        <text x={pad.left - 8} y={pad.top + 8} textAnchor="end" className="iw-tick">{fmtTick(yRange[1])}</text>
        <text x={pad.left - 8} y={h - pad.bottom} textAnchor="end" className="iw-tick">{fmtTick(yRange[0])}</text>
        <rect x={pad.left} y={pad.top} width={iw} height={ih} className="iw-frame" />
      </svg>
    </div>
  );
}

function RegionPlotWidget({ widget }) {
  const mask = widget.mask || [];
  const rows = mask.length;
  const cols = rows > 0 ? mask[0].length : 0;
  const xRange = widget.x_range || [-5, 5];
  const yRange = widget.y_range || [-5, 5];
  const [hover, setHover] = useState(null);
  if (!rows || !cols) return null;

  const w = 540;
  const h = 320;
  const pad = { left: 46, right: 18, top: 18, bottom: 32 };
  const iw = w - pad.left - pad.right;
  const ih = h - pad.top - pad.bottom;
  const cw = iw / cols;
  const ch = ih / rows;
  const toPxX = x => pad.left + ((x - xRange[0]) / Math.max(1e-9, xRange[1] - xRange[0])) * iw;
  const toPxY = y => pad.top + (1 - (y - yRange[0]) / Math.max(1e-9, yRange[1] - yRange[0])) * ih;
  const zeroX = xRange[0] <= 0 && 0 <= xRange[1] ? toPxX(0) : null;
  const zeroY = yRange[0] <= 0 && 0 <= yRange[1] ? toPxY(0) : null;
  const clipId = `reg-clip-${cols}-${rows}`;

  return (
    <div className="iw-card">
      <div className="iw-head">
        <div className="iw-title">{widget.title || 'Solution Region'}</div>
        {hover && (
          <span className="iw-coord">
            ({hover.x.toFixed(2)}, {hover.y.toFixed(2)}) · {hover.inside ? 'Inside region' : 'Outside'}
          </span>
        )}
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="iw-svg" onMouseLeave={() => setHover(null)}>
        <defs>
          <clipPath id={clipId}>
            <rect x={pad.left} y={pad.top} width={iw} height={ih} />
          </clipPath>
        </defs>
        <g clipPath={`url(#${clipId})`}>
          {mask.map((rowArr, rIdx) => {
            const wy = yRange[0] + ((rIdx + 0.5) / rows) * (yRange[1] - yRange[0]);
            const py = pad.top + (rows - 1 - rIdx) * ch;
            return rowArr.map((bit, cIdx) => {
              const wx = xRange[0] + ((cIdx + 0.5) / cols) * (xRange[1] - xRange[0]);
              return (
                <rect
                  key={`${rIdx}-${cIdx}`}
                  x={pad.left + cIdx * cw}
                  y={py}
                  width={cw + 0.4}
                  height={ch + 0.4}
                  fill={bit ? 'rgba(229, 231, 235, 0.24)' : 'transparent'}
                  onMouseEnter={() => setHover({ x: wx, y: wy, inside: Boolean(bit) })}
                />
              );
            });
          })}
          {(widget.boundary_segments || []).map((seg, idx) => (
            <path
              key={idx}
              d={seg.map(([px, py], i) => `${i === 0 ? 'M' : 'L'} ${toPxX(px).toFixed(1)} ${toPxY(py).toFixed(1)}`).join(' ')}
              fill="none"
              stroke="#f3f4f6"
              strokeWidth={2}
              strokeDasharray={widget.strict ? '6 4' : undefined}
            />
          ))}
        </g>
        {zeroX !== null && <line x1={zeroX} y1={pad.top} x2={zeroX} y2={h - pad.bottom} className="iw-axis" />}
        {zeroY !== null && <line x1={pad.left} y1={zeroY} x2={w - pad.right} y2={zeroY} className="iw-axis" />}
        <text x={pad.left} y={h - 10} className="iw-tick">{fmtTick(xRange[0])}</text>
        <text x={w - pad.right} y={h - 10} textAnchor="end" className="iw-tick">{fmtTick(xRange[1])}</text>
        <text x={pad.left - 8} y={pad.top + 8} textAnchor="end" className="iw-tick">{fmtTick(yRange[1])}</text>
        <text x={pad.left - 8} y={h - pad.bottom} textAnchor="end" className="iw-tick">{fmtTick(yRange[0])}</text>
        <rect x={pad.left} y={pad.top} width={iw} height={ih} className="iw-frame" />
      </svg>
    </div>
  );
}

export default function InlineWidgets({ widgets, onAsk }) {
  if (!Array.isArray(widgets) || widgets.length === 0) return null;
  return (
    <div className="iw-stack">
      {widgets.map((w, idx) => {
        if (w.type === 'function_plot') return <FunctionPlotWidget key={idx} widget={w} />;
        if (w.type === 'contour_plot') return <ContourPlotWidget key={idx} widget={w} />;
        if (w.type === 'region_plot') return <RegionPlotWidget key={idx} widget={w} />;
        if (w.type === 'spectrum_chart') return <SpectrumChartWidget key={idx} widget={w} />;
        if (w.type === 'proof_steps') return <ProofStepsWidget key={idx} widget={w} />;
        if (w.type === 'network_graph') return <NetworkGraphWidget key={idx} widget={w} />;
        if (w.type === 'conjecture_list') return <ConjectureListWidget key={idx} widget={w} onAsk={onAsk} />;
        return null;
      })}
    </div>
  );
}
