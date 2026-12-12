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
import GlassSurface from './components/GlassSurface';
import GraphLab from './components/GraphLab';
import MagicBento from './components/MagicBento';
import PromptBar from './components/PromptBar';
import SearchVisualizer from './components/SearchVisualizer';
import ThoughtLine from './components/ThoughtLine';

const GRAPH_SOURCES = [
  { key: 'connected', name: 'connected', description: 'All connected simple graphs (n >= 3)', icon: Globe02Icon },
  { key: 'tree', name: 'tree', description: 'Connected trees (m = n - 1)', icon: GitBranchIcon },
  { key: 'bipartite', name: 'bipartite', description: 'Connected bipartite graphs', icon: ChartLineData01Icon },
  { key: 'cubic', name: 'cubic', description: 'Connected 3-regular graphs', icon: SparklesIcon },
  { key: 'triangle-free', name: 'triangle-free', description: 'Connected triangle-free graphs', icon: File02Icon },
  { key: 'planar', name: 'planar', description: 'Connected planar graphs', icon: Key01Icon }
];

const CROP_COMMANDS = [
  { key: 'prove', name: '/prove', description: 'Translate and search for a formal symbolic proof' },
  { key: 'disprove', name: '/disprove', description: 'Hunt for a 50-digit verified counterexample' },
  { key: 'conjecture', name: '/conjecture', description: 'Generate & screen 5 novel graph inequalities' },
  { key: 'audit', name: '/audit', description: 'Re-verify discoveries in zero-ML subprocess' }
];

const CROP_MODELS = [
  { key: 'crop-20m', name: 'CROP 20M + Narrator', tag: 'Neural' },
  { key: 'kernel-only', name: 'Deterministic Kernel', tag: 'Exact' }
];

const EFFORT_LEVELS = ['Low', 'Medium', 'High', 'Extra', 'Max'];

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

function StatusBadge({ status }) {
  const map = {
    proved: { label: 'PROVED TRUE', cls: 'badge--proved' },
    disproved: { label: 'DISPROVED', cls: 'badge--disproved' },
    solved: { label: 'SOLVED', cls: 'badge--proved' },
    concept: { label: 'CONCEPT', cls: 'badge--conj' },
    chat: { label: 'CHAT', cls: 'badge--chat' },
    out_of_scope: { label: 'OUT OF SCOPE', cls: 'badge--unbroken' },
    unbroken: { label: 'UNBROKEN', cls: 'badge--unbroken' },
    conjectures: { label: 'CONJECTURES', cls: 'badge--conj' },
    audited: { label: 'AUDITED', cls: 'badge--proved' },
    error: { label: 'PARSE ERROR', cls: 'badge--disproved' }
  };
  const info = map[status] || { label: (status || 'RESULT').toUpperCase(), cls: 'badge--conj' };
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
      thoughtSteps: ['Parsing English question into CROP prefix DSL', 'Screening 64 canonical graphs']
    };

    let targetId = activeChatId;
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
          effort: effort || 'Medium'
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
            streamErr = parsed.error || 'Could not parse or evaluate question.';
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
            explanation: streamErr || 'Could not parse or evaluate question.',
            thought_steps: ['Translator reported syntax ambiguity'],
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
                          thought_steps: ['Request aborted'],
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
        setSetupMsg('Weights loaded successfully into memory.');
      }
    } catch (err) {
      setSetupErr(String(err));
    }
  };

  const starterCards = [
    {
      label: 'Symbolic Proof',
      title: 'Prove a Graph Theorem',
      description: 'Is the average degree of a connected graph always at most its largest eigenvalue?',
      icon: <HugeiconsIcon icon={Tick02Icon} size={15} strokeWidth={2.2} />,
      onClick: () => askQuestion('For any connected graph, is the average degree at most the largest eigenvalue?')
    },
    {
      label: '50-dp Refuter',
      title: 'Disprove & Draw Graph',
      description: 'Is the spectral radius at most the square root of the number of edges?',
      icon: <HugeiconsIcon icon={SparklesIcon} size={15} strokeWidth={2.2} />,
      onClick: () => askQuestion('Is the spectral radius at most the square root of the number of edges?')
    },
    {
      label: 'Calculus & Matrices',
      title: 'Solve College Math',
      description: 'Compute symbolic derivatives, definite integrals, limits, and matrix eigenvalues.',
      icon: <HugeiconsIcon icon={ChartLineData01Icon} size={15} strokeWidth={2.2} />,
      onClick: () => askQuestion('derivative of x^3 * sin(x)')
    },
    {
      label: 'Concept Tutor',
      title: 'Explain a Theorem',
      description: 'Ask about spectral radius, Mantel’s theorem, Cauchy-Schwarz, or say Hello!',
      icon: <HugeiconsIcon icon={GitBranchIcon} size={15} strokeWidth={2.2} />,
      onClick: () => askQuestion("What is Mantel's theorem?")
    }
  ];

  const discoveryKPIs = useMemo(() => {
    const counts = status?.discovery_counts || {};
    return [
      { label: 'Verified Proofs', title: `${counts.proved || 0}`, description: 'Closed formally inside ProofEnv', visual: 'automation' },
      { label: 'Disproved', title: `${counts.disproved || 0}`, description: 'Verified at 50-digit mpmath precision', visual: 'analytics' },
      { label: 'Created & Proved', title: `${counts.created_and_proved || 0}`, description: 'Novel theorems discovered autonomously', visual: 'integration' },
      { label: 'Extremal Bounds', title: `${counts.extremal || 0}`, description: 'Sharp witnesses & saliency probes', visual: 'dashboard' }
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

  return (
    <div className="crop-shell">
      <aside className="crop-sidebar">
        <div className="sidebar-top">
          <div className="brand-row">
            <img src="/crop-logo.svg" alt="CROP AI logo" className="brand-logo" />
            <span className="brand-name">CROP AI</span>
            <span className="brand-tag">20M</span>
          </div>

          <button type="button" className="new-chat-btn" onClick={startNewChat}>
            <HugeiconsIcon icon={PlusSignIcon} size={15} strokeWidth={2.2} />
            <span>New Chat</span>
          </button>

          <nav className="nav-list">
            {[
              { id: 'chat', label: 'Chat', icon: SparklesIcon },
              { id: 'lab', label: 'Graph Lab', icon: Globe02Icon },
              { id: 'discoveries', label: 'Discoveries', icon: ChartLineData01Icon },
              { id: 'benchmarks', label: 'Benchmarks', icon: GitBranchIcon },
              { id: 'setup', label: 'Model Setup', icon: Key01Icon }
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
          <div className="history-label">RECENT SESSIONS</div>
          {chats.length === 0 ? (
            <div className="history-empty">No sessions yet</div>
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
                <button type="button" className="history-del" aria-label="Delete session" onClick={e => deleteChat(c.id, e)}>
                  <HugeiconsIcon icon={Cancel01Icon} size={12} strokeWidth={2} />
                </button>
              </div>
            ))
          )}
        </div>

        <div className="sidebar-footer">
          <div className="engine-card">
            <div className="engine-card__title">Modular Brains Status</div>
            <div className="engine-pill">
              <span className={`dot ${status?.controller_loaded ? 'dot--on' : 'dot--idle'}`} />
              <span>Controller: {status?.controller_loaded ? 'Neural' : 'Guard Router'}</span>
            </div>
            <div className="engine-pill">
              <span className={`dot ${status?.lora_language_loaded || status?.chat_loaded ? 'dot--on' : 'dot--idle'}`} />
              <span>
                Language:{' '}
                {status?.lora_language_loaded ? 'Qwen2.5 LoRA' : status?.chat_loaded ? 'Chat Neural' : 'Grounded'}
              </span>
            </div>
            <div className="engine-pill">
              <span className={`dot ${status?.math_loaded ? 'dot--on' : 'dot--idle'}`} />
              <span>Math Brain: {status?.math_loaded ? 'Loaded (20M)' : 'Kernel Mode'}</span>
            </div>
            <div className="engine-pill">
              <span className={`dot ${status?.narrator_loaded ? 'dot--on' : 'dot--idle'}`} />
              <span>Narrator: {status?.narrator_loaded ? 'Neural' : 'Exact Fallback'}</span>
            </div>
            <button type="button" className="setup-cta" onClick={() => setNav('setup')}>
              Load Weights / Setup
            </button>
          </div>
        </div>
      </aside>

      <main className="crop-main">
        {nav === 'chat' && (
          <div className="chat-stage">
            <div className="chat-scroll">
              {!activeChat ? (
                <div className="hero-wrap">
                  <div className="hero-emblem">
                    <img src="/crop-logo.svg" alt="CROP AI" className="hero-logo" />
                  </div>
                  <div className="hero-eyebrow">CROP AI · Neuro-Symbolic Discovery Engine</div>
                  <h1 className="hero-title">Prove, Disprove &amp; Inspect Mathematics</h1>
                  <p className="hero-sub">
                    Chat naturally, watch CROP evolve counterexamples live, or construct graphs in the Graph Lab — every mathematical claim passes exact SymPy deduction and 50-digit verification.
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
                              label="Verifying with Math Kernel…"
                              doneLabel="Verified in"
                              steps={msg.thought_steps || msg.thoughtSteps || []}
                              elapsed={msg.loading ? undefined : msg.elapsed_sec}
                              fontSize={13}
                              color="#d4d4d8"
                              glyphColor="#e5e7eb"
                              collapsible={true}
                              collapseOnSettle={!msg.loading}
                            />
                            {!msg.loading && (
                              <div className="badge-cluster">
                                {msg.route && <span className="route-pill">Controller → {msg.route.replaceAll('_', ' ')}</span>}
                                <StatusBadge status={msg.status} />
                              </div>
                            )}
                          </div>

                          {(msg.loading || (msg.searchTrace || []).some(ev => ev.stage === 'ce_rl')) && (
                            <SearchVisualizer
                              events={msg.searchTrace || []}
                              active={Boolean(msg.loading)}
                              compact={!msg.loading}
                            />
                          )}

                          {!msg.loading && (
                            <div className="ai-card__body">
                              {msg.latex && (
                                <GlassSurface
                                  width="100%"
                                  height="auto"
                                  borderRadius={14}
                                  refraction={false}
                                  backgroundOpacity={0.08}
                                  className="formula-glass"
                                >
                                  <KatexBlock tex={msg.latex} />
                                </GlassSurface>
                              )}

                              {(msg.translator_source || msg.domain || msg.extracted_claim || (msg.prefix_tokens && msg.prefix_tokens.length > 0)) && (
                                <div className="meta-strip">
                                  {msg.domain && <span>Domain: <strong>{msg.domain}</strong></span>}
                                  {msg.translator_source && <span>Engine: <strong>{msg.translator_source}</strong></span>}
                                  {msg.graph_class && <span>Class: <code>{msg.graph_class}</code></span>}
                                  {msg.extracted_claim && <span>Claim: <code>{msg.extracted_claim}</code></span>}
                                  {msg.prefix_tokens && msg.prefix_tokens.length > 0 && (
                                    <span>DSL: <code>{msg.prefix_tokens.join(' ')}</code></span>
                                  )}
                                </div>
                              )}

                              <pre className="explanation-text">{msg.explanation}</pre>

                              {msg.try_prompt && (
                                <div className="try-row">
                                  <button type="button" className="run-btn" onClick={() => askQuestion(msg.try_prompt)}>
                                    Verify Live: {msg.try_prompt}
                                  </button>
                                </div>
                              )}

                              {msg.graph6 && (
                                <div className="ce-panel">
                                  <img
                                    src={`/api/graph.png?g6=${encodeURIComponent(msg.graph6)}`}
                                    alt={`Counterexample ${msg.graph6}`}
                                    className="ce-image"
                                  />
                                  <div className="ce-meta">
                                    <div><span className="muted">Canonical graph6:</span> <code>{msg.graph6}</code></div>
                                    <div><span className="muted">50-digit margin:</span> <code>{msg.margin_50dp}</code></div>
                                  </div>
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
                placeholder="Ask a graph-theory question in plain English (try @cubic or /conjecture)..."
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

        {nav === 'lab' && (
          <div className="panel-scroll panel-scroll--wide">
            <div className="panel-head">
              <div>
                <h2>Interactive Graph Lab</h2>
                <p>Construct custom graphs or load famous specimens, inspect all 25 invariants live, and audit conjectures to 50 digits.</p>
              </div>
            </div>
            <GraphLab onAskInChat={q => askQuestion(q)} />
          </div>
        )}

        {nav === 'discoveries' && (
          <div className="panel-scroll">
            <div className="panel-head">
              <div>
                <h2>Verified Discoveries</h2>
                <p>Every proof and counterexample listed here is independently verified by the kernel.</p>
              </div>
              <div className="filter-pills">
                {['all', 'disproved', 'proved', 'created_and_proved', 'extremal'].map(k => (
                  <button
                    key={k}
                    type="button"
                    className={`filter-pill ${discFilter === k ? 'is-active' : ''}`}
                    onClick={() => setDiscFilter(k)}
                  >
                    {k.replaceAll('_', ' ')}
                  </button>
                ))}
              </div>
            </div>

            <div className="bento-kpis">
              <MagicBento
                items={discoveryKPIs}
                columns={4}
                rowHeight={170}
                gap={12}
                radius={14}
                theme="dark"
                glowColor="#d4d7dc"
                enableBorderGlow={true}
                enableSpotlight={true}
                enableStars={false}
              />
            </div>

            <div className="disc-grid">
              {flatDiscoveries.length === 0 ? (
                <div className="empty-state">
                  No entries in <code>data/discoveries/</code> yet. Run Cloud Run 2/3 or ask a question in Chat!
                </div>
              ) : (
                flatDiscoveries.map((item, idx) => (
                  <div key={`${item.ast_hash || idx}-${idx}`} className="disc-card">
                    <div className="disc-card__head">
                      <StatusBadge status={item.kind === 'created_and_proved' ? 'proved' : item.kind} />
                      <code>{item.id}</code>
                    </div>
                    {item.latex && <KatexBlock tex={item.latex} />}
                    {item.graph6 && (
                      <img
                        src={`/api/graph.png?g6=${encodeURIComponent(item.graph6)}`}
                        alt={item.graph6}
                        className="ce-image"
                      />
                    )}
                    {item.tactics && (
                      <div className="tactic-list">Tactics: <code>{item.tactics.join(' -> ')}</code></div>
                    )}
                  </div>
                ))
              )}
            </div>
          </div>
        )}

        {nav === 'benchmarks' && (
          <div className="panel-scroll">
            <div className="panel-head">
              <div>
                <h2>Benchmark & Frontier Targets</h2>
                <p>Click any problem from <code>data/open_conjectures/targets.json</code> to test it live in Chat.</p>
              </div>
            </div>
            <div className="bench-list">
              {(discoveries.targets || []).map(t => (
                <div key={t.id} className="bench-row">
                  <div className="bench-info">
                    <div className="bench-top">
                      <span className="bench-id">{t.id}</span>
                      <span className="bench-group">{t.group}</span>
                      <code>{t.graph_class}</code>
                    </div>
                    <div className="bench-desc">{t.description}</div>
                    <div className="bench-tokens"><code>{t.prefix_tokens.join(' ')}</code></div>
                  </div>
                  <button
                    type="button"
                    className="run-btn"
                    onClick={() => askQuestion(`${t.description.split(':')[1] || t.description}`)}
                  >
                    Run in Chat
                  </button>
                </div>
              ))}
            </div>
          </div>
        )}

        {nav === 'setup' && (
          <div className="panel-scroll">
            <div className="panel-head">
              <div>
                <h2>Model Setup & Easy Configuration</h2>
                <p>Point CROP to your trained weights (from Colab Drive) or leave blank to use exact kernel verification.</p>
              </div>
            </div>

            <div className="setup-card">
              <form onSubmit={handleLoadWeights} className="setup-form">
                <label className="field-label">
                  <span>Controller Brain Weights (.pt) — Domain & Hybrid Router</span>
                  <input
                    type="text"
                    value={ctrlInput}
                    onChange={e => setCtrlInput(e.target.value)}
                    placeholder="e.g. checkpoints/controller_weights.pt"
                    className="field-input"
                  />
                </label>

                <label className="field-label">
                  <span>Chat & Concept Tutor Weights (.pt) — Custom Conversation Brain</span>
                  <input
                    type="text"
                    value={chatInput}
                    onChange={e => setChatInput(e.target.value)}
                    placeholder="e.g. checkpoints/chat_weights.pt"
                    className="field-input"
                  />
                </label>

                <label className="field-label">
                  <span>Math Brain Weights (.pt) — 20M CROPTransformer</span>
                  <input
                    type="text"
                    value={mathInput}
                    onChange={e => setMathInput(e.target.value)}
                    placeholder="e.g. checkpoints/latest.pt"
                    className="field-input"
                  />
                </label>

                <label className="field-label">
                  <span>Narrator Brain Weights (.pt) — English ↔ DSL Middleman</span>
                  <input
                    type="text"
                    value={narInput}
                    onChange={e => setNarInput(e.target.value)}
                    placeholder="e.g. checkpoints/narrator_weights.pt"
                    className="field-input"
                  />
                </label>

                <button type="submit" className="primary-btn">Load Weights into Engine</button>
              </form>

              {setupMsg && <div className="alert-ok">{setupMsg}</div>}
              {setupErr && <div className="alert-err">{setupErr}</div>}

              <div className="detected-box">
                <div className="detected-title">Auto-Detected Local Checkpoints (or run <code>crop train-all</code>)</div>
                {(status?.detected_checkpoints || []).length === 0 ? (
                  <div className="muted">
                    No <code>.pt</code> files detected inside <code>checkpoints/</code> or <code>data/</code> yet.
                    Download your unified checkpoints into <code>checkpoints/</code> (or run <code>crop train-all</code>) and restart!
                  </div>
                ) : (
                  <div className="detected-list">
                    {status.detected_checkpoints.map(p => (
                      <div key={p} className="detected-item">
                        <code>{p}</code>
                        <div className="detected-actions">
                          <button type="button" onClick={() => setCtrlInput(p)}>Controller</button>
                          <button type="button" onClick={() => setChatInput(p)}>Chat</button>
                          <button type="button" onClick={() => setMathInput(p)}>Math</button>
                          <button type="button" onClick={() => setNarInput(p)}>Narrator</button>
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
