import { useEffect, useMemo, useRef, useState } from 'react';
import katex from 'katex';
import './GraphLab.css';

const QUICK_CLAIMS = [
  'Is the spectral radius at most the square root of the number of edges?',
  'For any connected graph, is the average degree at most the largest eigenvalue?',
  'For any connected graph, is the spectral radius at most 1.5 times the average degree?',
  'For any triangle-free graph, is the number of edges at most (n^2) / 4?',
  'For any cubic graph, is the zero forcing number at most the independence number plus 1?'
];

const INV_LABELS = {
  N: 'Vertices (n)',
  M: 'Edges (m)',
  D_MAX: 'Max Degree (Delta)',
  D_MIN: 'Min Degree (delta)',
  D_AVG: 'Average Degree',
  LAM_1: 'Spectral Radius (lambda_1)',
  LAM_2: '2nd Eigenvalue (lambda_2)',
  LAM_N: 'Smallest Eigenvalue (lambda_n)',
  MU_2: 'Algebraic Conn. (mu_2)',
  MU_N: 'Largest Laplacian (mu_n)',
  ENERGY: 'Graph Energy E(G)',
  SPEC_GAP: 'Spectral Gap',
  DIAM: 'Diameter D(G)',
  RAD: 'Radius r(G)',
  WIENER: 'Wiener Index',
  RANDIC: 'Randic Index',
  HARMONIC: 'Harmonic Index',
  ZAGREB_1: '1st Zagreb Index',
  MATCHING: 'Matching nu(G)',
  TRIANGLES: 'Triangles',
  ALPHA: 'Independence alpha(G)',
  OMEGA: 'Clique omega(G)',
  CHI: 'Chromatic chi(G)',
  DOM: 'Domination gamma(G)',
  ZERO_FORCE: 'Zero Forcing Z(G)'
};

function ClaimKatex({ tex }) {
  const html = useMemo(() => {
    try {
      return katex.renderToString(tex || '', { throwOnError: false, displayMode: false });
    } catch {
      return tex || '';
    }
  }, [tex]);
  return <span className="gl-katex" dangerouslySetInnerHTML={{ __html: html }} />;
}

export default function GraphLab({ onAskInChat }) {
  const [presets, setPresets] = useState([]);
  const [nodes, setNodes] = useState([
    { id: 0, x: 0.5, y: 0.2 },
    { id: 1, x: 0.8, y: 0.5 },
    { id: 2, x: 0.5, y: 0.8 },
    { id: 3, x: 0.2, y: 0.5 }
  ]);
  const [edges, setEdges] = useState([
    [0, 1],
    [0, 2],
    [0, 3],
    [1, 2],
    [1, 3],
    [2, 3]
  ]);
  const [selected, setSelected] = useState(null);
  const [dragging, setDragging] = useState(null);
  const [claim, setClaim] = useState('Is the spectral radius at most the square root of the number of edges?');
  const [analysis, setAnalysis] = useState(null);
  const [err, setErr] = useState('');
  const [loading, setLoading] = useState(false);

  const svgRef = useRef(null);
  const dragMovedRef = useRef(false);

  useEffect(() => {
    fetch('/api/graph/presets')
      .then(r => (r.ok ? r.json() : { presets: [] }))
      .then(d => setPresets(d.presets || []))
      .catch(() => {});
  }, []);

  const runAnalysis = async (nextNodes = nodes, nextEdges = edges, nextClaim = claim) => {
    setLoading(true);
    setErr('');
    try {
      const res = await fetch('/api/graph/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          num_nodes: nextNodes.length,
          edges: nextEdges,
          claim: nextClaim
        })
      });
      const data = await res.json();
      if (!res.ok) {
        setErr(data.error || 'Could not analyze graph or claim.');
      } else {
        setAnalysis(data);
      }
    } catch (e) {
      setErr(String(e));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    runAnalysis(nodes, edges, claim);
  }, [nodes.length, edges]);

  const loadPreset = preset => {
    setSelected(null);
    const nextNodes = (preset.nodes || []).map((pt, idx) => ({ id: idx, x: pt.x, y: pt.y }));
    const nextEdges = (preset.edges || []).map(([u, v]) => [u, v]);
    setNodes(nextNodes);
    setEdges(nextEdges);
    runAnalysis(nextNodes, nextEdges, claim);
  };

  const toNormCoords = e => {
    const rect = svgRef.current?.getBoundingClientRect();
    if (!rect || !rect.width || !rect.height) return { x: 0.5, y: 0.5 };
    const x = Math.min(0.94, Math.max(0.06, (e.clientX - rect.left) / rect.width));
    const y = Math.min(0.94, Math.max(0.06, (e.clientY - rect.top) / rect.height));
    return { x, y };
  };

  const handleCanvasClick = e => {
    if (e.target !== svgRef.current && e.target.getAttribute('data-bg') !== '1') return;
    if (dragMovedRef.current) {
      dragMovedRef.current = false;
      return;
    }
    if (nodes.length >= 40) return;
    const pt = toNormCoords(e);
    const newId = nodes.length;
    const nextNodes = [...nodes, { id: newId, x: pt.x, y: pt.y }];
    setNodes(nextNodes);
    setSelected(null);
  };

  const toggleEdge = (a, b) => {
    if (a === b) return;
    const lo = Math.min(a, b);
    const hi = Math.max(a, b);
    const exists = edges.some(([u, v]) => Math.min(u, v) === lo && Math.max(u, v) === hi);
    const nextEdges = exists
      ? edges.filter(([u, v]) => !(Math.min(u, v) === lo && Math.max(u, v) === hi))
      : [...edges, [lo, hi]];
    setEdges(nextEdges);
  };

  const removeNode = idxToRemove => {
    const nextNodes = nodes
      .filter((_, i) => i !== idxToRemove)
      .map((node, newIdx) => ({ ...node, id: newIdx }));
    const remap = old => (old > idxToRemove ? old - 1 : old);
    const nextEdges = edges
      .filter(([u, v]) => u !== idxToRemove && v !== idxToRemove)
      .map(([u, v]) => [remap(u), remap(v)]);
    setSelected(null);
    setNodes(nextNodes);
    setEdges(nextEdges);
  };

  const handleNodeMouseDown = (idx, e) => {
    e.stopPropagation();
    dragMovedRef.current = false;
    setDragging(idx);
  };

  const handleMouseMove = e => {
    if (dragging === null) return;
    dragMovedRef.current = true;
    const pt = toNormCoords(e);
    setNodes(prev => prev.map((n, i) => (i === dragging ? { ...n, x: pt.x, y: pt.y } : n)));
  };

  const handleMouseUp = () => {
    setDragging(null);
  };

  const handleNodeClick = (idx, e) => {
    e.stopPropagation();
    if (dragMovedRef.current) {
      dragMovedRef.current = false;
      return;
    }
    if (selected === null) {
      setSelected(idx);
    } else if (selected === idx) {
      setSelected(null);
    } else {
      toggleEdge(selected, idx);
      setSelected(null);
    }
  };

  const clearGraph = () => {
    setSelected(null);
    setNodes([]);
    setEdges([]);
    runAnalysis([], [], claim);
  };

  const invEntries = Object.entries(analysis?.invariants || {});
  const predEntries = Object.entries(analysis?.predicates || {});

  return (
    <div className="gl-layout">
      <div className="gl-left">
        <div className="gl-presets">
          {presets.map(p => (
            <button key={p.id} type="button" className="gl-preset-btn" title={p.description} onClick={() => loadPreset(p)}>
              {p.name}
            </button>
          ))}
          {selected !== null && (
            <button type="button" className="gl-preset-btn gl-preset-btn--danger" onClick={() => removeNode(selected)}>
              Delete Node {selected}
            </button>
          )}
          <button type="button" className="gl-preset-btn" onClick={clearGraph}>
            Clear
          </button>
        </div>

        <div className="gl-canvas-wrap">
          <svg
            ref={svgRef}
            viewBox="0 0 600 440"
            className="gl-svg"
            onClick={handleCanvasClick}
            onMouseMove={handleMouseMove}
            onMouseUp={handleMouseUp}
            onMouseLeave={handleMouseUp}
          >
            <rect width="600" height="440" fill="transparent" data-bg="1" />
            {edges.map(([u, v], idx) => {
              const a = nodes[u];
              const b = nodes[v];
              if (!a || !b) return null;
              return (
                <line
                  key={`${u}-${v}-${idx}`}
                  x1={a.x * 600}
                  y1={a.y * 440}
                  x2={b.x * 600}
                  y2={b.y * 440}
                  className="gl-edge"
                  onClick={e => {
                    e.stopPropagation();
                    toggleEdge(u, v);
                  }}
                />
              );
            })}
            {nodes.map((n, idx) => (
              <g
                key={idx}
                transform={`translate(${n.x * 600}, ${n.y * 440})`}
                className="gl-node-grp"
                onMouseDown={e => handleNodeMouseDown(idx, e)}
                onClick={e => handleNodeClick(idx, e)}
                onContextMenu={e => {
                  e.preventDefault();
                  removeNode(idx);
                }}
              >
                <circle r={selected === idx ? 17 : 14} className={`gl-node ${selected === idx ? 'is-selected' : ''}`} />
                <text dy="0.34em" textAnchor="middle" className="gl-node-lbl">
                  {idx}
                </text>
              </g>
            ))}
          </svg>
          <div className="gl-hint">
            Click canvas: add node · Click two nodes: toggle edge · Click edge: remove · Drag node: move · Right-click node: delete
          </div>
        </div>

        <div className="gl-claim-box">
          <form
            className="gl-claim-form"
            onSubmit={e => {
              e.preventDefault();
              runAnalysis(nodes, edges, claim);
            }}
          >
            <input
              type="text"
              className="gl-claim-input"
              value={claim}
              onChange={e => setClaim(e.target.value)}
              placeholder="Test any conjecture on this graph (e.g. lambda_1 <= sqrt(m))"
            />
            <button type="submit" className="gl-btn-primary" disabled={loading}>
              {loading ? 'Checking…' : 'Evaluate on G'}
            </button>
            {onAskInChat && claim.trim() && (
              <button type="button" className="gl-btn-secondary" onClick={() => onAskInChat(claim)}>
                Prove / Refute All G
              </button>
            )}
          </form>

          <div className="gl-quick-claims">
            {QUICK_CLAIMS.map(q => (
              <button
                key={q}
                type="button"
                className="gl-chip"
                onClick={() => {
                  setClaim(q);
                  runAnalysis(nodes, edges, q);
                }}
              >
                {q}
              </button>
            ))}
          </div>

          {err && <div className="gl-error">{err}</div>}

          {analysis?.claim_eval && (
            <div className={`gl-verdict ${analysis.claim_eval.satisfied ? 'gl-verdict--ok' : 'gl-verdict--ce'}`}>
              <div className="gl-verdict__top">
                <span className="gl-verdict__pill">
                  {analysis.claim_eval.satisfied ? 'SATISFIED ON G' : 'COUNTEREXAMPLE FOUND (50-dp)'}
                </span>
                <ClaimKatex tex={analysis.claim_eval.latex} />
              </div>
              <div className="gl-verdict__msg">{analysis.claim_eval.reason}</div>
            </div>
          )}
        </div>
      </div>

      <div className="gl-right">
        <div className="gl-summary-card">
          <div className="gl-summary-row">
            <span>Vertices: <strong>{analysis?.num_nodes ?? nodes.length}</strong></span>
            <span>Edges: <strong>{analysis?.num_edges ?? edges.length}</strong></span>
            <span>graph6: <code>{analysis?.graph6 || '—'}</code></span>
          </div>
          {analysis?.famous_name && (
            <div className="gl-famous">Recognized: <strong>{analysis.famous_name}</strong></div>
          )}
          <div className="gl-preds">
            {predEntries.map(([k, ok]) => (
              <span key={k} className={`gl-pred ${ok ? 'is-true' : ''}`}>
                {k}
              </span>
            ))}
          </div>
        </div>

        <div className="gl-inv-card">
          <div className="gl-inv-head">All 25 Kernel Invariants</div>
          {!analysis?.connected_ok ? (
            <div className="gl-inv-empty">Connect at least 3 vertices to compute all Tier-1 &amp; exact Tier-2 invariants.</div>
          ) : (
            <div className="gl-inv-grid">
              {invEntries.map(([tok, val]) => (
                <div key={tok} className="gl-inv-item">
                  <span className="gl-inv-name">{INV_LABELS[tok] || tok}</span>
                  <code className="gl-inv-val">{val === null ? 'timeout' : String(val)}</code>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
