import { useEffect, useMemo, useRef, useState } from 'react';
import katex from 'katex';
import {
  Cancel01Icon,
  ChartLineData01Icon,
  File02Icon,
  GitBranchIcon,
  Globe02Icon,
  Key01Icon,
  PlusSignIcon,
  SparklesIcon,
  Tick02Icon
} from '@hugeicons/core-free-icons';
import { HugeiconsIcon } from '@hugeicons/react';
import InlineWidgets from './components/InlineWidgets';
import MagicBento from './components/MagicBento';
import PromptBar from './components/PromptBar';
import RichMathText from './components/RichMathText';
import SearchVisualizer from './components/SearchVisualizer';
import ThoughtLine from './components/ThoughtLine';

const GRAPH_SOURCES = [
  { key: 'connected', name: 'connected', description: 'All connected simple graphs', icon: Globe02Icon },
  { key: 'tree', name: 'tree', description: 'Trees', icon: GitBranchIcon },
  { key: 'bipartite', name: 'bipartite', description: 'Bipartite graphs', icon: ChartLineData01Icon },
  { key: 'cubic', name: 'cubic', description: 'Cubic (3-regular) graphs', icon: SparklesIcon },
  { key: 'triangle-free', name: 'triangle-free', description: 'Triangle-free graphs', icon: File02Icon },
  { key: 'planar', name: 'planar', description: 'Planar graphs', icon: Key01Icon }
];

const CROP_COMMANDS = [
  { key: 'plot', name: '/plot', description: 'Plot a 2D mathematical function interactively' },
  { key: 'prove', name: '/prove', description: 'Search for a verified step-by-step proof' },
  { key: 'disprove', name: '/disprove', description: 'Search for an exact counterexample' },
  { key: 'conjecture', name: '/conjecture', description: 'Generate & screen new graph inequalities' }
];

const CROP_MODELS = [
  { key: 'crop-20m', name: 'CROP AI', tag: 'Full' },
  { key: 'kernel-only', name: 'Exact Kernel', tag: 'Direct' }
];

const EFFORT_LEVELS = ['Low', 'Medium', 'High', 'Extra', 'Max'];

const HUMAN_CLASS = {
  CLASS_CONN: 'Connected graphs',
  CLASS_TREE: 'Trees',
  CLASS_BIP: 'Bipartite graphs',
  CLASS_REG: 'Regular graphs',
  CLASS_CUBIC: 'Cubic graphs',
  CLASS_TRIFREE: 'Triangle-free graphs',
  CLASS_CLAWFREE: 'Claw-free graphs',
  CLASS_PLANAR: 'Planar graphs'
};

function KatexBlock({ tex }) {
  const html = useMemo(() => {
    try {
      return katex.renderToString(tex || '', { throwOnError: false, displayMode: true });
    } catch {
      return tex || '';
    }
  }, [tex]);
  return <div className="katex-render" dangerouslySetInnerHTML={{ __html: html }} />;
}

function buildLatexDocument(msg) {
  const verdict = (msg.status || 'result').toUpperCase();
  const formula = msg.latex ? `\\[\n${msg.latex}\n\\]\n` : '';
  const body = (msg.explanation || '').replace(/\*\*/g, '');
  const meta = [];
  if (msg.graph6) meta.push(`Canonical graph6 witness: \\texttt{${msg.graph6}}`);
  if (msg.margin_50dp) meta.push(`Verified 50-digit violation margin: \\texttt{${msg.margin_50dp}}`);
  return [
    '\\documentclass[11pt]{article}',
    '\\usepackage{amsmath,amssymb}',
    '\\begin{document}',
    `\\section*{CROP Verified Result (${verdict})}`,
    formula,
    body,
    meta.length ? `\n\\paragraph{Verification Details}\n${meta.join(' \\\\ ')}` : '',
    '\\end{document}'
  ]
    .filter(Boolean)
    .join('\n\n');
}

function StatusBadge({ status }) {
  if (!status || status === 'chat' || status === 'concept') return null;
  const map = {
    proved: { label: 'Proved', cls: 'badge--proved' },
    disproved: { label: 'Disproved', cls: 'badge--disproved' },
    solved: { label: 'Solved', cls: 'badge--proved' },
    out_of_scope: { label: 'Out of scope', cls: 'badge--unbroken' },
    unbroken: { label: 'Unbroken', cls: 'badge--unbroken' },
    conjectures: { label: 'Conjectures', cls: 'badge--conj' },
    audited: { label: 'Audited', cls: 'badge--proved' },
    error: { label: 'Needs clarification', cls: 'badge--disproved' }
  };
  const info = map[status];
  if (!info) return null;
  return <span className={`verdict-badge ${info.cls}`}>{info.label}</span>;
}

export default function App() {
  const [nav, setNav] = useState('chat');
  const [status, setStatus] = useState(null);
  const [discoveries, setDiscoveries] = useState({ logs: {}, metrics: [], targets: [] });
  const [chats, setChats] = useState(() => {
    try {
      return JSON.parse(localStorage.getItem('crop_chats_v1') || '[]');
    } catch {
      return [];
    }
  });
  const [activeChatId, setActiveChatId] = useState(null);
  const [busy, setBusy] = useState(false);
  const [mathInput, setMathInput] = useState('');
  const [narInput, setNarInput] = useState('');
  const [ctrlInput, setCtrlInput] = useState('');
  const [chatInput, setChatInput] = useState('');
  const [setupMsg, setSetupMsg] = useState('');
  const [setupErr, setSetupErr] = useState('');
  const [discFilter, setDiscFilter] = useState('all');
  const [copiedId, setCopiedId] = useState(null);

  const copyLatexFor = async msg => {
    const tex = buildLatexDocument(msg);
    try {
      await navigator.clipboard.writeText(tex);
      setCopiedId(msg.id);
      setTimeout(() => setCopiedId(prev => (prev === msg.id ? null : prev)), 1600);
    } catch {
      // clipboard blocked fallback ignored
    }
  };

  const downloadLatexFor = msg => {
    const tex = buildLatexDocument(msg);
    const blob = new Blob([tex], { type: 'application/x-tex;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `crop_${msg.status || 'result'}.tex`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  };

  const abortRef = useRef(null);
  const bottomRef = useRef(null);

  const activeChat = useMemo(() => chats.find(c => c.id === activeChatId) || null, [chats, activeChatId]);

  const refreshBackend = async () => {
    try {
      const [stRes, disRes] = await Promise.all([fetch('/api/status'), fetch('/api/discoveries')]);
      if (stRes.ok) {
        const st = await stRes.json();
        setStatus(st);
        if (!mathInput && st.math_weights) setMathInput(st.math_weights);
        if (!narInput && st.narrator_weights) setNarInput(st.narrator_weights);
        if (!ctrlInput && st.controller_weights) setCtrlInput(st.controller_weights);
        if (!chatInput && st.chat_weights) setChatInput(st.chat_weights);
      }
      if (disRes.ok) setDiscoveries(await disRes.json());
    } catch {
      // ignore initial offline poll
    }
  };

  useEffect(() => {
    refreshBackend();
  }, []);

  useEffect(() => {
    try {
      localStorage.setItem('crop_chats_v1', JSON.stringify(chats.slice(0, 25)));
    } catch {
      // ignore storage quota
    }
  }, [chats]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [activeChat?.messages?.length, busy]);

  const startNewChat = () => {
    setActiveChatId(null);
    setNav('chat');
  };

  const deleteChat = (id, e) => {
    e.stopPropagation();
    setChats(prev => prev.filter(c => c.id !== id));
    if (activeChatId === id) setActiveChatId(null);
  };

  const askQuestion = async (text, { model, effort } = {}) => {
    const q = (text || '').trim();
    if (!q || busy) return;
    setNav('chat');
    setBusy(true);

    const msgUser = { id: `${Date.now()}-u`, role: 'user', text: q };
    const pendingId = `${Date.now()}-a`;
    const msgPending = {
      id: pendingId,
      role: 'assistant',
      loading: true,
      thoughtSteps: ['Analyzing mathematical request', 'Running exact verification']
    };

    let targetId = activeChatId;
    const recentHistory = (activeChat?.messages || [])
      .filter(m => !m.loading && (m.role === 'user' || m.explanation || m.text))
      .slice(-6)
      .map(m => ({
        role: m.role,
        content: m.role === 'user' ? m.text : (m.explanation || m.text || '')
      }));

    if (!targetId) {
      targetId = `chat-${Date.now()}`;
      const title = q.length > 42 ? `${q.slice(0, 42)}…` : q;
      setChats(prev => [{ id: targetId, title, messages: [msgUser, msgPending] }, ...prev]);
      setActiveChatId(targetId);
    } else {
      setChats(prev =>
        prev.map(c => (c.id === targetId ? { ...c, messages: [...c.messages, msgUser, msgPending] } : c))
      );
    }

    abortRef.current = new AbortController();
    const pushTrace = ev => {
      setChats(prev =>
        prev.map(c =>
          c.id === targetId
            ? {
                ...c,
                messages: c.messages.map(m =>
                  m.id === pendingId ? { ...m, searchTrace: [...(m.searchTrace || []), ev] } : m
                )
              }
            : c
        )
      );
    };

    try {
      const res = await fetch('/api/ask-stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          question: q,
          model: model?.key || 'crop-20m',
          effort: effort || 'Medium',
          history: recentHistory
        }),
        signal: abortRef.current.signal
      });
      if (!res.ok || !res.body) {
        const errBody = await res.json().catch(() => ({}));
        throw new Error(errBody.error || 'Request failed');
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buf = '';
      let finalPayload = null;
      let streamErr = null;
      const collectedTrace = [];

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const blocks = buf.split('\n\n');
        buf = blocks.pop() || '';
        for (const blk of blocks) {
          let evName = 'message';
          let dataLine = '';
          for (const ln of blk.split('\n')) {
            if (ln.startsWith('event:')) evName = ln.slice(6).trim();
            else if (ln.startsWith('data:')) dataLine += ln.slice(5).trim();
          }
          if (!dataLine) continue;
          const parsed = JSON.parse(dataLine);
          if (evName === 'step') {
            collectedTrace.push(parsed);
            pushTrace(parsed);
          } else if (evName === 'result') {
            finalPayload = parsed;
          } else if (evName === 'error') {
            streamErr = parsed.error || 'Could not understand or evaluate that expression.';
          }
        }
      }

      const updatedMsg = finalPayload
        ? { id: pendingId, role: 'assistant', loading: false, searchTrace: collectedTrace, ...finalPayload }
        : {
            id: pendingId,
            role: 'assistant',
            loading: false,
            searchTrace: collectedTrace,
            status: 'error',
            explanation: streamErr || 'Could not understand or evaluate that expression.',
            thought_steps: ['Could not parse input format'],
            elapsed_sec: 0.1
          };
      setChats(prev =>
        prev.map(c =>
          c.id === targetId ? { ...c, messages: c.messages.map(m => (m.id === pendingId ? updatedMsg : m)) } : c
        )
      );
      refreshBackend();
    } catch (err) {
      if (err.name !== 'AbortError') {
        setChats(prev =>
          prev.map(c =>
            c.id === targetId
              ? {
                  ...c,
                  messages: c.messages.map(m =>
                    m.id === pendingId
                      ? {
                          id: pendingId,
                          role: 'assistant',
                          loading: false,
                          status: 'error',
                          explanation: err.message || 'Connection interrupted or stopped.',
                          thought_steps: ['Stopped'],
                          elapsed_sec: 0.0
                        }
                      : m
                  )
                }
              : c
          )
        );
      }
    } finally {
      setBusy(false);
    }
  };

  const handleLoadWeights = async e => {
    e.preventDefault();
    setSetupMsg('');
    setSetupErr('');
    try {
      const res = await fetch('/api/load-weights', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          math_weights: mathInput.trim(),
          narrator_weights: narInput.trim(),
          controller_weights: ctrlInput.trim(),
          chat_weights: chatInput.trim()
        })
      });
      const data = await res.json();
      if (!res.ok) {
        setSetupErr(data.error || 'Failed to load weights');
      } else {
        setStatus(data);
        setSetupMsg('Model weights loaded successfully.');
      }
    } catch (err) {
      setSetupErr(String(err));
    }
  };

  const starterCards = [
    {
      label: 'Interactive Plot',
      title: 'Plot a Function',
      description: 'Graph sin(x) · exp(-x/5) with hover coordinates and zoom.',
      icon: <HugeiconsIcon icon={ChartLineData01Icon} size={15} strokeWidth={2.2} />,
      onClick: () => askQuestion('plot sin(x) * exp(-x/5) from 0 to 12')
    },
    {
      label: 'Calculus & Area',
      title: 'Definite Integral',
      description: 'Integrate sin(x) from 0 to π with shaded geometric area.',
      icon: <HugeiconsIcon icon={SparklesIcon} size={15} strokeWidth={2.2} />,
      onClick: () => askQuestion('integral of sin(x) from 0 to pi')
    },
    {
      label: 'Theorem Prover',
      title: 'Prove a Statement',
      description: 'Is the average degree of a connected graph always at most its largest eigenvalue?',
      icon: <HugeiconsIcon icon={Tick02Icon} size={15} strokeWidth={2.2} />,
      onClick: () => askQuestion('For any connected graph, is the average degree at most the largest eigenvalue?')
    },
    {
      label: 'Counterexamples',
      title: 'Disprove & Visualize',
      description: 'Test a spectral radius bound and inspect its counterexample + spectrum.',
      icon: <HugeiconsIcon icon={GitBranchIcon} size={15} strokeWidth={2.2} />,
      onClick: () => askQuestion('Is the spectral radius at most the square root of the number of edges?')
    }
  ];

  const discoveryKPIs = useMemo(() => {
    const counts = status?.discovery_counts || {};
    return [
      { label: 'Proved', title: `${counts.proved || 0}`, description: 'Verified step-by-step theorems', visual: 'automation' },
      { label: 'Disproved', title: `${counts.disproved || 0}`, description: 'Refuted with exact counterexamples', visual: 'analytics' },
      { label: 'Discovered', title: `${counts.created_and_proved || 0}`, description: 'New theorems found & proved', visual: 'integration' },
      { label: 'Extremal', title: `${counts.extremal || 0}`, description: 'Sharp boundary graphs explored', visual: 'dashboard' }
    ];
  }, [status]);

  const flatDiscoveries = useMemo(() => {
    const logs = discoveries.logs || {};
    const rows = [];
    for (const kind of ['disproved', 'proved', 'created_and_proved', 'extremal']) {
      if (discFilter !== 'all' && discFilter !== kind) continue;
      for (const item of logs[kind] || []) rows.push({ kind, ...item });
    }
    return rows.reverse();
  }, [discoveries, discFilter]);

  const anyNeuralLoaded = Boolean(
    status?.math_loaded || status?.controller_loaded || status?.chat_loaded || status?.lora_language_loaded
  );

  return (
    <div className="crop-shell">
      <aside className="crop-sidebar">
        <div className="sidebar-top">
          <div className="brand-row">
            <img src="/crop-logo.svg" alt="CROP logo" className="brand-logo" />
            <span className="brand-name">CROP</span>
          </div>

          <button type="button" className="new-chat-btn" onClick={startNewChat}>
            <HugeiconsIcon icon={PlusSignIcon} size={15} strokeWidth={2.2} />
            <span>New Chat</span>
          </button>

          <nav className="nav-list">
            {[
              { id: 'chat', label: 'Chat', icon: SparklesIcon },
              { id: 'explore', label: 'Explore', icon: ChartLineData01Icon }
            ].map(item => (
              <button
                key={item.id}
                type="button"
                className={`nav-item ${nav === item.id ? 'is-active' : ''}`}
                onClick={() => setNav(item.id)}
              >
                <HugeiconsIcon icon={item.icon} size={16} strokeWidth={1.9} />
                <span>{item.label}</span>
              </button>
            ))}
          </nav>
        </div>

        <div className="sidebar-history">
          <div className="history-label">RECENT</div>
          {chats.length === 0 ? (
            <div className="history-empty">No recent chats</div>
          ) : (
            chats.map(c => (
              <div
                key={c.id}
                role="button"
                tabIndex={0}
                className={`history-row ${c.id === activeChatId && nav === 'chat' ? 'is-active' : ''}`}
                onClick={() => {
                  setActiveChatId(c.id);
                  setNav('chat');
                }}
                onKeyDown={e => {
                  if (e.key === 'Enter') {
                    setActiveChatId(c.id);
                    setNav('chat');
                  }
                }}
              >
                <span className="history-title">{c.title}</span>
                <button type="button" className="history-del" aria-label="Delete chat" onClick={e => deleteChat(c.id, e)}>
                  <HugeiconsIcon icon={Cancel01Icon} size={12} strokeWidth={2} />
                </button>
              </div>
            ))
          )}
        </div>

        <div className="sidebar-footer">
          <button
            type="button"
            className={`nav-item settings-btn ${nav === 'setup' ? 'is-active' : ''}`}
            onClick={() => setNav('setup')}
          >
            <span className={`dot ${anyNeuralLoaded ? 'dot--on' : 'dot--idle'}`} />
            <span>Settings</span>
          </button>
        </div>
      </aside>

      <main className="crop-main">
        {nav === 'chat' && (
          <div className="chat-stage">
            <div className="chat-scroll">
              {!activeChat ? (
                <div className="hero-wrap">
                  <div className="hero-emblem">
                    <img src="/crop-logo.svg" alt="CROP" className="hero-logo" />
                  </div>
                  <h1 className="hero-title">What can I help you solve?</h1>
                  <p className="hero-sub">
                    Ask a question in plain English, plot functions interactively, or test mathematical theorems with exact verification.
                  </p>
                  <div className="hero-bento">
                    <MagicBento
                      items={starterCards}
                      columns={4}
                      rowHeight={164}
                      gap={12}
                      radius={14}
                      theme="dark"
                      glowColor="#d4d7dc"
                      enableBorderGlow={true}
                      enableSpotlight={true}
                      enableStars={false}
                      clickEffect={true}
                      textAutoHide={false}
                    />
                  </div>
                </div>
              ) : (
                <div className="messages-wrap">
                  {activeChat.messages.map(msg =>
                    msg.role === 'user' ? (
                      <div key={msg.id} className="msg-row msg-row--user">
                        <div className="user-bubble">{msg.text}</div>
                      </div>
                    ) : (
                      <div key={msg.id} className="msg-row msg-row--ai">
                        <div className="ai-card">
                          <div className="ai-card__top">
                            <ThoughtLine
                              working={Boolean(msg.loading)}
                              label="Thinking…"
                              doneLabel="Verified in"
                              steps={msg.thought_steps || msg.thoughtSteps || []}
                              elapsed={msg.loading ? undefined : msg.elapsed_sec}
                              fontSize={13}
                              color="#9ca3af"
                              glyphColor="#e5e7eb"
                              collapsible={true}
                              collapseOnSettle={!msg.loading}
                            />
                            {!msg.loading && <StatusBadge status={msg.status} />}
                          </div>

                          {(msg.loading || (msg.searchTrace || []).some(ev => ev.stage === 'ce_rl')) && (
                            <SearchVisualizer
                              events={msg.searchTrace || []}
                              active={Boolean(msg.loading)}
                              compact={!msg.loading}
                              finalMargin={msg.status === 'disproved' ? msg.margin_50dp : undefined}
                            />
                          )}

                          {!msg.loading && (
                            <div className="ai-card__body">
                              {msg.latex && msg.status !== 'chat' && (
                                <div className="formula-card">
                                  <KatexBlock tex={msg.latex} />
                                </div>
                              )}

                              <RichMathText text={msg.explanation} />

                              <InlineWidgets widgets={msg.widgets} onAsk={askQuestion} />

                              {msg.try_prompt && (
                                <div className="try-row">
                                  <button type="button" className="run-btn" onClick={() => askQuestion(msg.try_prompt)}>
                                    Try: {msg.try_prompt}
                                  </button>
                                </div>
                              )}

                              {msg.graph6 && !(msg.widgets || []).some(w => w.type === 'network_graph') && (
                                <div className="ce-panel">
                                  <img
                                    src={`/api/graph.png?g6=${encodeURIComponent(msg.graph6)}`}
                                    alt="Counterexample graph"
                                    className="ce-image"
                                  />
                                </div>
                              )}

                              {(msg.graph6 ||
                                (msg.prefix_tokens && msg.prefix_tokens.length > 0) ||
                                msg.margin_50dp ||
                                (msg.latex && ['proved', 'disproved', 'solved', 'unbroken'].includes(msg.status))) && (
                                <div className="msg-actions-row">
                                  {(msg.graph6 || (msg.prefix_tokens && msg.prefix_tokens.length > 0) || msg.margin_50dp) && (
                                    <details className="tech-details">
                                      <summary>Verification details</summary>
                                      <div className="tech-details__body">
                                        {msg.graph_class && (
                                          <div>
                                            <span className="muted">Domain:</span>{' '}
                                            {HUMAN_CLASS[msg.graph_class] || msg.graph_class}
                                          </div>
                                        )}
                                        {msg.graph6 && (
                                          <div>
                                            <span className="muted">Graph encoding:</span> <code>{msg.graph6}</code>
                                          </div>
                                        )}
                                        {msg.margin_50dp && (
                                          <div>
                                            <span className="muted">50-digit margin:</span>{' '}
                                            <code>{msg.margin_50dp}</code>
                                          </div>
                                        )}
                                        {msg.prefix_tokens && msg.prefix_tokens.length > 0 && (
                                          <div>
                                            <span className="muted">Formal expression:</span>{' '}
                                            <code>{msg.prefix_tokens.join(' ')}</code>
                                          </div>
                                        )}
                                      </div>
                                    </details>
                                  )}
                                  {msg.latex && ['proved', 'disproved', 'solved', 'unbroken'].includes(msg.status) && (
                                    <div className="latex-export-group">
                                      <button
                                        type="button"
                                        className="ghost-action-btn"
                                        onClick={() => copyLatexFor(msg)}
                                      >
                                        {copiedId === msg.id ? 'Copied LaTeX' : 'Copy LaTeX'}
                                      </button>
                                      <button
                                        type="button"
                                        className="ghost-action-btn"
                                        onClick={() => downloadLatexFor(msg)}
                                      >
                                        Download .tex
                                      </button>
                                    </div>
                                  )}
                                </div>
                              )}
                            </div>
                          )}
                        </div>
                      </div>
                    )
                  )}
                  <div ref={bottomRef} />
                </div>
              )}
            </div>

            <div className="composer-dock">
              <PromptBar
                placeholder="Ask a math question, plot a function, or test a theorem..."
                sources={GRAPH_SOURCES}
                commands={CROP_COMMANDS}
                models={CROP_MODELS}
                defaultModel="crop-20m"
                efforts={EFFORT_LEVELS}
                defaultEffort="Medium"
                busy={busy}
                onSend={askQuestion}
                onStop={() => abortRef.current?.abort()}
                background="#1c1e22"
                color="#f3f4f6"
                menuBackground="#23262b"
                sparkColor="#e5e7eb"
                width={760}
                radius={14}
              />
            </div>
          </div>
        )}

        {nav === 'explore' && (
          <div className="panel-scroll">
            <div className="panel-head">
              <div>
                <h2>Explore Mathematics &amp; Discoveries</h2>
                <p>Verified theorems, counterexamples, and ready-to-run problems you can test live in Chat.</p>
              </div>
              <div className="filter-pills">
                {[
                  { id: 'all', label: 'All' },
                  { id: 'proved', label: 'Proved' },
                  { id: 'disproved', label: 'Disproved' },
                  { id: 'created_and_proved', label: 'Discovered' },
                  { id: 'extremal', label: 'Extremal' }
                ].map(k => (
                  <button
                    key={k.id}
                    type="button"
                    className={`filter-pill ${discFilter === k.id ? 'is-active' : ''}`}
                    onClick={() => setDiscFilter(k.id)}
                  >
                    {k.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="bento-kpis">
              <MagicBento
                items={discoveryKPIs}
                columns={4}
                rowHeight={154}
                gap={12}
                radius={14}
                theme="dark"
                glowColor="#d4d7dc"
                enableBorderGlow={true}
                enableSpotlight={true}
                enableStars={false}
              />
            </div>

            {flatDiscoveries.length > 0 && (
              <>
                <h3 className="section-subhead">Verified Library</h3>
                <div className="disc-grid">
                  {flatDiscoveries.map((item, idx) => (
                    <div key={`${item.ast_hash || idx}-${idx}`} className="disc-card">
                      <div className="disc-card__head">
                        <StatusBadge status={item.kind === 'created_and_proved' ? 'proved' : item.kind} />
                        <span className="muted-sm">{HUMAN_CLASS[item.graph_class] || 'Connected graphs'}</span>
                      </div>
                      {item.latex && <KatexBlock tex={item.latex} />}
                      {item.graph6 && (
                        <img
                          src={`/api/graph.png?g6=${encodeURIComponent(item.graph6)}`}
                          alt="Verified witness graph"
                          className="ce-image"
                        />
                      )}
                    </div>
                  ))}
                </div>
              </>
            )}

            <h3 className="section-subhead">Try Open &amp; Classic Problems</h3>
            <div className="bench-list">
              {(discoveries.targets || []).map((t, idx) => {
                const promptText = t.description.includes(':') ? t.description.split(':').slice(1).join(':').trim() : t.description;
                return (
                  <div key={t.id || idx} className="bench-row">
                    <div className="bench-info">
                      <div className="bench-top">
                        <span className="bench-group">{HUMAN_CLASS[t.graph_class] || 'Connected graphs'}</span>
                        {t.group && <span className="muted-sm">{t.group}</span>}
                      </div>
                      <div className="bench-desc">
                        <RichMathText text={promptText} />
                      </div>
                    </div>
                    <button type="button" className="run-btn" onClick={() => askQuestion(promptText)}>
                      Ask in Chat
                    </button>
                  </div>
                );
              })}
            </div>
          </div>
        )}

        {nav === 'setup' && (
          <div className="panel-scroll">
            <div className="panel-head">
              <div>
                <h2>Settings &amp; Model Weights</h2>
                <p>Configure trained neural checkpoints or run directly with exact symbolic verification.</p>
              </div>
            </div>

            <div className="setup-card">
              <div className="status-summary-row">
                <div className="status-chip">
                  <span className={`dot ${status?.controller_loaded ? 'dot--on' : 'dot--idle'}`} />
                  Router {status?.controller_loaded ? 'Neural' : 'Guard'}
                </div>
                <div className="status-chip">
                  <span className={`dot ${status?.lora_language_loaded || status?.chat_loaded ? 'dot--on' : 'dot--idle'}`} />
                  Language {status?.lora_language_loaded ? 'Qwen2.5 LoRA' : status?.chat_loaded ? 'Loaded' : 'Grounded'}
                </div>
                <div className="status-chip">
                  <span className={`dot ${status?.math_loaded ? 'dot--on' : 'dot--idle'}`} />
                  Math Model {status?.math_loaded ? 'Loaded' : 'Exact Kernel'}
                </div>
                <div className="status-chip">
                  <span className={`dot ${status?.narrator_loaded ? 'dot--on' : 'dot--idle'}`} />
                  Translator {status?.narrator_loaded ? 'Neural' : 'Exact'}
                </div>
              </div>

              <form onSubmit={handleLoadWeights} className="setup-form">
                <label className="field-label">
                  <span>Router Weights (.pt)</span>
                  <input
                    type="text"
                    value={ctrlInput}
                    onChange={e => setCtrlInput(e.target.value)}
                    placeholder="checkpoints/controller_weights.pt"
                    className="field-input"
                  />
                </label>

                <label className="field-label">
                  <span>Chat Model Weights (.pt)</span>
                  <input
                    type="text"
                    value={chatInput}
                    onChange={e => setChatInput(e.target.value)}
                    placeholder="checkpoints/chat_weights.pt"
                    className="field-input"
                  />
                </label>

                <label className="field-label">
                  <span>Math Brain Weights (.pt)</span>
                  <input
                    type="text"
                    value={mathInput}
                    onChange={e => setMathInput(e.target.value)}
                    placeholder="checkpoints/latest.pt"
                    className="field-input"
                  />
                </label>

                <label className="field-label">
                  <span>Translator Weights (.pt)</span>
                  <input
                    type="text"
                    value={narInput}
                    onChange={e => setNarInput(e.target.value)}
                    placeholder="checkpoints/narrator_weights.pt"
                    className="field-input"
                  />
                </label>

                <button type="submit" className="primary-btn">Load Weights</button>
              </form>

              {setupMsg && <div className="alert-ok">{setupMsg}</div>}
              {setupErr && <div className="alert-err">{setupErr}</div>}

              <div className="detected-box">
                <div className="detected-title">Available Local Checkpoints</div>
                {(status?.detected_checkpoints || []).length === 0 ? (
                  <div className="muted">
                    No checkpoint files detected inside <code>checkpoints/</code> yet.
                  </div>
                ) : (
                  <div className="detected-list">
                    {status.detected_checkpoints.map(p => (
                      <div key={p} className="detected-item">
                        <code>{p}</code>
                        <div className="detected-actions">
                          <button type="button" onClick={() => setCtrlInput(p)}>Router</button>
                          <button type="button" onClick={() => setChatInput(p)}>Chat</button>
                          <button type="button" onClick={() => setMathInput(p)}>Math</button>
                          <button type="button" onClick={() => setNarInput(p)}>Translator</button>
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
