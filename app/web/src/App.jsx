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
import InlineWidgets from './components/InlineWidgets';
import MagicBento from './components/MagicBento';
import MagneticSurface from './components/MagneticSurface';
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
  { key: 'discovery', name: '/discovery', description: 'Start a timed discovery session (e.g. /discovery 30m or /discovery 6h)' },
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

function fmtClock(sec) {
  const s = Math.max(0, Math.floor(Number(sec || 0)));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const r = s % 60;
  if (h > 0) return `${h}h ${String(m).padStart(2, '0')}m ${String(r).padStart(2, '0')}s`;
  return `${m}m ${String(r).padStart(2, '0')}s`;
}

function parseDiscoveryCommand(raw) {
  const low = raw.trim().toLowerCase();
  if (!/^\/discover(?:y)?\b/.test(low)) return null;
  let minutes = 30;
  const mDur = low.match(/(\d+(?:\.\d+)?)\s*(h|hr|hrs|hour|hours|m|min|mins|minute|minutes|s|sec|secs)?\b/);
  if (mDur) {
    const val = parseFloat(mDur[1]);
    const unit = mDur[2] || 'm';
    if (unit.startsWith('h')) minutes = val * 60;
    else if (unit.startsWith('s')) minutes = Math.max(0.25, val / 60);
    else minutes = val;
  }
  const mode = low.includes('clean')
    ? 'clean'
    : low.includes('frontier')
      ? 'frontier'
      : low.includes('mixed')
        ? 'mixed'
        : 'research';
  const allow_tier2 = low.includes('tier2') || low.includes('np');
  return { minutes, mode, allow_tier2 };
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
  const [discoverySessions, setDiscoverySessions] = useState([]);
  const [activeSessionId, setActiveSessionId] = useState(null);
  const [activeSessionData, setActiveSessionData] = useState(null);
  const [sessionFilter, setSessionFilter] = useState('all');
  const [sessionSort, setSessionSort] = useState('newest');
  const [sessionClassFilter, setSessionClassFilter] = useState('all');
  const [sessionSearch, setSessionSearch] = useState('');
  const [customMinutes, setCustomMinutes] = useState(30);
  const [customMode, setCustomMode] = useState('research');
  const [pinnedHashes, setPinnedHashes] = useState(() => {
    try {
      const saved = JSON.parse(localStorage.getItem('crop_pinned_discoveries_v1') || '[]');
      return Array.isArray(saved) ? saved : [];
    } catch {
      return [];
    }
  });

  useEffect(() => {
    try {
      localStorage.setItem('crop_pinned_discoveries_v1', JSON.stringify(pinnedHashes.slice(0, 200)));
    } catch {
      // ignore storage quota
    }
  }, [pinnedHashes]);

  const togglePinDiscovery = key => {
    if (!key) return;
    setPinnedHashes(prev => (prev.includes(key) ? prev.filter(x => x !== key) : [key, ...prev]));
  };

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

  const refreshDiscoverySessions = async () => {
    try {
      const res = await fetch('/api/discovery/sessions');
      if (res.ok) {
        const data = await res.json();
        setDiscoverySessions(data.sessions || []);
      }
      if (activeSessionId) {
        const sRes = await fetch(`/api/discovery/session?id=${encodeURIComponent(activeSessionId)}`);
        if (sRes.ok) setActiveSessionData(await sRes.json());
      }
    } catch {
      // ignore offline poll
    }
  };

  useEffect(() => {
    refreshBackend();
    refreshDiscoverySessions();
  }, []);

  const hasRunningDiscovery = useMemo(
    () => discoverySessions.some(s => s.status === 'running'),
    [discoverySessions]
  );

  useEffect(() => {
    if (!hasRunningDiscovery && nav !== 'discovery-session') return undefined;
    const timer = setInterval(() => {
      refreshDiscoverySessions();
      if (hasRunningDiscovery) refreshBackend();
    }, 1500);
    return () => clearInterval(timer);
  }, [hasRunningDiscovery, nav, activeSessionId]);

  const openDiscoverySession = async sid => {
    setActiveSessionId(sid);
    setNav('discovery-session');
    try {
      const res = await fetch(`/api/discovery/session?id=${encodeURIComponent(sid)}`);
      if (res.ok) setActiveSessionData(await res.json());
    } catch {
      // ignore
    }
  };

  const startDiscoverySession = async ({ minutes = 30, mode = 'research', allow_tier2 = false } = {}) => {
    const res = await fetch('/api/discovery/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ minutes, mode, allow_tier2 })
    });
    const snap = await res.json();
    if (!res.ok) throw new Error(snap.error || 'Could not start discovery session');
    setDiscoverySessions(prev => [snap, ...prev.filter(x => x.id !== snap.id)]);
    setActiveSessionId(snap.id);
    setActiveSessionData(snap);
    return snap;
  };

  const stopDiscoverySession = async sid => {
    try {
      const res = await fetch('/api/discovery/stop', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: sid })
      });
      if (res.ok) {
        const snap = await res.json();
        setDiscoverySessions(prev => prev.map(s => (s.id === sid ? snap : s)));
        if (activeSessionId === sid) setActiveSessionData(snap);
      }
    } catch {
      // ignore
    }
  };

  const deleteDiscoverySession = async sid => {
    try {
      const res = await fetch('/api/discovery/delete', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: sid })
      });
      if (res.ok) {
        setDiscoverySessions(prev => prev.filter(s => s.id !== sid));
        if (activeSessionId === sid) {
          setActiveSessionId(null);
          setActiveSessionData(null);
          if (nav === 'discovery-session') setNav('explore');
        }
      }
    } catch {
      // ignore
    }
  };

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

    const discCmd = parseDiscoveryCommand(q);
    if (discCmd) {
      setNav('chat');
      const msgUser = { id: `${Date.now()}-u`, role: 'user', text: q };
      let targetId = activeChatId;
      try {
        const snap = await startDiscoverySession(discCmd);
        const msgAi = {
          id: `${Date.now()}-a`,
          role: 'assistant',
          loading: false,
          status: 'conjectures',
          discoverySessionId: snap.id,
          explanation: `Started **${snap.title}** (${snap.mode} mode). CROP is mining, proving, and refuting conjectures in the background—click into the session anytime to inspect live math, proofs, and counterexamples.`,
          thought_steps: [
            `Allotted time: ${snap.minutes_allotted} min`,
            `Mode: ${snap.mode}`,
            'Background discovery worker started cleanly'
          ],
          elapsed_sec: 0.1
        };
        if (!targetId) {
          targetId = `chat-${Date.now()}`;
          setChats(prev => [{ id: targetId, title: q.slice(0, 42), messages: [msgUser, msgAi] }, ...prev]);
          setActiveChatId(targetId);
        } else {
          setChats(prev =>
            prev.map(c => (c.id === targetId ? { ...c, messages: [...c.messages, msgUser, msgAi] } : c))
          );
        }
      } catch (err) {
        const msgErr = {
          id: `${Date.now()}-a`,
          role: 'assistant',
          loading: false,
          status: 'error',
          explanation: err.message || 'Could not start discovery session.',
          thought_steps: ['Discovery launch failed'],
          elapsed_sec: 0.0
        };
        if (!targetId) {
          targetId = `chat-${Date.now()}`;
          setChats(prev => [{ id: targetId, title: q.slice(0, 42), messages: [msgUser, msgErr] }, ...prev]);
          setActiveChatId(targetId);
        } else {
          setChats(prev =>
            prev.map(c => (c.id === targetId ? { ...c, messages: [...c.messages, msgUser, msgErr] } : c))
          );
        }
      }
      return;
    }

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
    const defs = [
      { kind: 'proved', label: 'Proved', val: counts.proved || 0, desc: 'Verified step-by-step theorems' },
      { kind: 'disproved', label: 'Disproved', val: counts.disproved || 0, desc: 'Refuted with exact counterexamples' },
      { kind: 'created_and_proved', label: 'Discovered', val: counts.created_and_proved || 0, desc: 'New theorems found & proved' },
      { kind: 'extremal', label: 'Extremal', val: counts.extremal || 0, desc: 'Sharp boundary graphs explored' }
    ];
    return defs.map(d => ({
      id: d.kind,
      title: String(d.val),
      onClick: () => setDiscFilter(prev => (prev === d.kind ? 'all' : d.kind)),
      content: (
        <div className={`bento-kpi-inner ${discFilter === d.kind ? 'is-selected' : ''}`}>
          <div className="kpi-label">{d.label}</div>
          <div className="kpi-value">{d.val}</div>
          <div className="kpi-desc">{d.desc}</div>
        </div>
      )
    }));
  }, [status, discFilter]);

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
          {discoverySessions.length > 0 && (
            <div className="sidebar-sessions">
              <div className="history-label">DISCOVERY SESSIONS</div>
              {discoverySessions.map(s => (
                <button
                  key={s.id}
                  type="button"
                  className={`session-pill-row ${s.id === activeSessionId && nav === 'discovery-session' ? 'is-active' : ''}`}
                  onClick={() => openDiscoverySession(s.id)}
                >
                  <span className={`dot ${s.status === 'running' ? 'dot--pulse' : 'dot--idle'}`} />
                  <span className="session-pill-title">{s.title}</span>
                  <span className="session-pill-meta">
                    {fmtClock(s.elapsed_sec)} · {s.stats?.candidates_tested || 0}
                  </span>
                </button>
              ))}
            </div>
          )}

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
                    <GlassSurface
                      width={76}
                      height={76}
                      borderRadius={22}
                      distortionScale={-110}
                      displace={0.35}
                      backgroundOpacity={0.07}
                      brightness={48}
                      opacity={0.92}
                    >
                      <img src="/crop-logo.svg" alt="CROP" className="hero-logo" />
                    </GlassSurface>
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
                      glowColor="#e5e7eb"
                      enableTilt={true}
                      enableMagnetism={true}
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

                              {msg.discoverySessionId && (() => {
                                const sess = discoverySessions.find(s => s.id === msg.discoverySessionId);
                                return (
                                  <MagneticSurface className="disc-session-card" magnet={4} tilt={2.4}>
                                    <div className="disc-session-card__left">
                                      <div className="disc-session-card__title">
                                        <span className={`dot ${sess?.status === 'running' ? 'dot--pulse' : 'dot--idle'}`} />
                                        <span>{sess?.title || 'Discovery Session'}</span>
                                        <span className="muted-sm">({sess?.status || 'running'})</span>
                                      </div>
                                      <div className="disc-session-card__stats">
                                        {sess ? (
                                          <>
                                            <span>Elapsed: {fmtClock(sess.elapsed_sec)}</span>
                                            <span>· Tested: {sess.stats?.candidates_tested || 0}</span>
                                            <span>· Proved: {sess.stats?.proved || 0}</span>
                                            <span>· Disproved: {sess.stats?.disproved || 0}</span>
                                          </>
                                        ) : (
                                          <span>Background session active</span>
                                        )}
                                      </div>
                                    </div>
                                    <div className="disc-session-card__actions">
                                      <button
                                        type="button"
                                        className="run-btn"
                                        onClick={() => openDiscoverySession(msg.discoverySessionId)}
                                      >
                                        Open Live Session
                                      </button>
                                      {sess?.status === 'running' && (
                                        <button
                                          type="button"
                                          className="ghost-action-btn"
                                          onClick={() => stopDiscoverySession(msg.discoverySessionId)}
                                        >
                                          Stop
                                        </button>
                                      )}
                                    </div>
                                  </MagneticSurface>
                                );
                              })()}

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

        {nav === 'discovery-session' && activeSessionData && (() => {
          const s = activeSessionData;
          const rawList = s.discoveries || [];
          const qLower = sessionSearch.trim().toLowerCase();
          const pinnedCount = rawList.filter(it => pinnedHashes.includes(it.ast_hash || it.id)).length;
          const filtered = rawList.filter(item => {
            const pinKey = item.ast_hash || item.id;
            if (sessionFilter === 'proved' && item.status !== 'proved') return false;
            if (sessionFilter === 'disproved' && item.status !== 'disproved_screen' && item.status !== 'disproved_cerl') return false;
            if (sessionFilter === 'open' && item.status !== 'unbroken_extremal') return false;
            if (sessionFilter === 'promoted' && !item.proof?.promoted_to_lemma_bank) return false;
            if (sessionFilter === 'pinned' && !pinnedHashes.includes(pinKey)) return false;
            if (sessionClassFilter !== 'all' && item.graph_class !== sessionClassFilter) return false;
            if (qLower) {
              const hay = `${item.latex || ''} ${item.graph_class_human || ''} ${item.counterexample?.graph6 || ''} ${item.counterexample?.named_graph || ''} ${(item.pipeline_trace || []).join(' ')}`.toLowerCase();
              if (!hay.includes(qLower)) return false;
            }
            return true;
          });
          const displayed =
            sessionSort === 'score'
              ? [...filtered].sort((a, b) => (b.interestingness_score || 0) - (a.interestingness_score || 0))
              : filtered;

          const provedN = s.stats?.proved || 0;
          const hiddenCeN = s.stats?.disproved_cerl || 0;
          const screenCeN = Math.max(0, (s.stats?.disproved || 0) - hiddenCeN);
          const openN = s.stats?.open_created || 0;
          const distTotal = Math.max(1, provedN + hiddenCeN + screenCeN + openN);
          const scoreHist = s.score_history || [];
          const sparkPts =
            scoreHist.length > 1
              ? scoreHist
                  .map((v, i) => {
                    const x = (i / (scoreHist.length - 1)) * 220;
                    const y = 44 - (Math.max(0, Math.min(100, v)) / 100) * 38;
                    return `${x.toFixed(1)},${y.toFixed(1)}`;
                  })
                  .join(' ')
              : '';
          const classEntries = Object.entries(s.class_counts || {}).sort((a, b) => b[1] - a[1]);
          const maxClassCnt = Math.max(1, ...classEntries.map(([, c]) => c));

          return (
            <div className="panel-scroll">
              <div className="panel-head">
                <div>
                  <div className="session-crumb-row">
                    <button type="button" className="ghost-action-btn" onClick={() => setNav('chat')}>
                      ← Back to Chat
                    </button>
                    <span className={`dot ${s.status === 'running' ? 'dot--pulse' : 'dot--idle'}`} />
                    <span className="muted-sm">{s.status.toUpperCase()} · {s.mode} mode</span>
                  </div>
                  <h2>{s.title}</h2>
                  <p>
                    Elapsed: <strong>{fmtClock(s.elapsed_sec)}</strong>
                    {s.status === 'running' && <> · Remaining: <strong>{fmtClock(s.remaining_sec)}</strong></>}
                    {' '}· Pace: <strong>{s.candidates_per_min || 0}/min</strong>
                    {' '}· LemmaBank: <strong>{s.stats?.lemma_bank_size || 0}</strong>
                  </p>
                </div>

                <div className="session-top-actions">
                  {s.status === 'running' && (
                    <button type="button" className="ghost-action-btn" onClick={() => stopDiscoverySession(s.id)}>
                      Stop
                    </button>
                  )}
                  <a
                    href={`/api/discovery/report?id=${encodeURIComponent(s.id)}`}
                    className="run-btn"
                    style={{ textDecoration: 'none' }}
                  >
                    Download Log
                  </a>
                </div>
              </div>

              <div className="session-progress-bar">
                <div className="session-progress-fill" style={{ width: `${Math.min(100, s.progress_pct || 0)}%` }} />
              </div>

              <div className="bento-kpis" style={{ marginBottom: 12 }}>
                <MagicBento
                  items={[
                    {
                      id: 'tested',
                      title: String(s.stats?.candidates_tested || 0),
                      onClick: () => setSessionFilter('all'),
                      content: (
                        <div className={`bento-kpi-inner ${sessionFilter === 'all' ? 'is-selected' : ''}`}>
                          <div className="kpi-label">Tested</div>
                          <div className="kpi-value">{s.stats?.candidates_tested || 0}</div>
                          <div className="kpi-desc">{s.candidates_per_min || 0} candidates/min</div>
                        </div>
                      )
                    },
                    {
                      id: 'proved',
                      title: String(provedN),
                      onClick: () => setSessionFilter(prev => (prev === 'proved' ? 'all' : 'proved')),
                      content: (
                        <div className={`bento-kpi-inner ${sessionFilter === 'proved' ? 'is-selected' : ''}`}>
                          <div className="kpi-label">Proved</div>
                          <div className="kpi-value">{provedN}</div>
                          <div className="kpi-desc">Verified MCTS proofs</div>
                        </div>
                      )
                    },
                    {
                      id: 'disproved',
                      title: String(s.stats?.disproved || 0),
                      onClick: () => setSessionFilter(prev => (prev === 'disproved' ? 'all' : 'disproved')),
                      content: (
                        <div className={`bento-kpi-inner ${sessionFilter === 'disproved' ? 'is-selected' : ''}`}>
                          <div className="kpi-label">Disproved (Hidden CE)</div>
                          <div className="kpi-value">
                            {s.stats?.disproved || 0} <span className="muted-sm">({hiddenCeN})</span>
                          </div>
                          <div className="kpi-desc">Exact counterexamples</div>
                        </div>
                      )
                    },
                    {
                      id: 'open',
                      title: String(openN),
                      onClick: () => setSessionFilter(prev => (prev === 'open' ? 'all' : 'open')),
                      content: (
                        <div className={`bento-kpi-inner ${sessionFilter === 'open' ? 'is-selected' : ''}`}>
                          <div className="kpi-label">Open / Lemmas</div>
                          <div className="kpi-value">
                            {openN} <span className="muted-sm">/ +{s.stats?.lemmas_promoted || 0}</span>
                          </div>
                          <div className="kpi-desc">Extremal &amp; promoted</div>
                        </div>
                      )
                    }
                  ]}
                  columns={4}
                  rowHeight={122}
                  gap={12}
                  radius={14}
                  theme="dark"
                  glowColor="#e5e7eb"
                  enableTilt={true}
                  enableMagnetism={true}
                  enableSpotlight={true}
                  enableBorderGlow={true}
                  clickEffect={true}
                  enableStars={false}
                  textAutoHide={false}
                />
              </div>

              <div className="bento-kpis" style={{ marginBottom: 16 }}>
                <MagicBento
                  items={[
                    {
                      id: 'mix',
                      title: 'Outcome Mix',
                      content: (
                        <div className="bento-analytics-inner">
                          <div className="analytics-card__head">
                            <span>Outcome Mix</span>
                            <span className="muted-sm">{rawList.length} logged</span>
                          </div>
                          <div className="dist-bar">
                            <div className="dist-seg dist-seg--proved" style={{ width: `${(provedN / distTotal) * 100}%` }} title={`Proved: ${provedN}`} />
                            <div className="dist-seg dist-seg--cerl" style={{ width: `${(hiddenCeN / distTotal) * 100}%` }} title={`Hidden CE-RL: ${hiddenCeN}`} />
                            <div className="dist-seg dist-seg--open" style={{ width: `${(openN / distTotal) * 100}%` }} title={`Open Extremal: ${openN}`} />
                            <div className="dist-seg dist-seg--screen" style={{ width: `${(screenCeN / distTotal) * 100}%` }} title={`Disproved (Screen): ${screenCeN}`} />
                          </div>
                          <div className="dist-legend">
                            <span><i className="leg-dot leg-dot--proved" />Proved {provedN}</span>
                            <span><i className="leg-dot leg-dot--cerl" />Hidden CE {hiddenCeN}</span>
                            <span><i className="leg-dot leg-dot--open" />Open {openN}</span>
                            <span><i className="leg-dot leg-dot--screen" />Screen {screenCeN}</span>
                          </div>
                        </div>
                      )
                    },
                    {
                      id: 'trajectory',
                      title: 'Interestingness Trajectory',
                      content: (
                        <div className="bento-analytics-inner">
                          <div className="analytics-card__head">
                            <span>Interestingness Trajectory</span>
                            <span className="muted-sm">Top {s.top_score || 0} · Avg {s.avg_score || 0}</span>
                          </div>
                          {sparkPts ? (
                            <svg viewBox="0 0 220 48" className="score-sparkline" preserveAspectRatio="none">
                              <line x1="0" y1="24" x2="220" y2="24" stroke="rgba(255,255,255,0.08)" strokeDasharray="3 3" />
                              <polyline fill="none" stroke="#e5e7eb" strokeWidth="1.8" points={sparkPts} />
                            </svg>
                          ) : (
                            <div className="muted-sm" style={{ paddingTop: 12 }}>Collecting score samples…</div>
                          )}
                        </div>
                      )
                    },
                    {
                      id: 'classes',
                      title: 'Graph Class Coverage',
                      content: (
                        <div className="bento-analytics-inner">
                          <div className="analytics-card__head">
                            <span>Graph Class Coverage</span>
                            <span className="muted-sm">{classEntries.length} classes</span>
                          </div>
                          <div className="class-bars">
                            {classEntries.length === 0 ? (
                              <div className="muted-sm">Waiting for candidates…</div>
                            ) : (
                              classEntries.slice(0, 4).map(([clsName, cnt]) => (
                                <div key={clsName} className="class-bar-row">
                                  <span className="class-bar-name">{clsName.replace(' graphs', '')}</span>
                                  <div className="class-bar-track">
                                    <div className="class-bar-fill" style={{ width: `${(cnt / maxClassCnt) * 100}%` }} />
                                  </div>
                                  <span className="class-bar-cnt">{cnt}</span>
                                </div>
                              ))
                            )}
                          </div>
                        </div>
                      )
                    }
                  ]}
                  columns={3}
                  rowHeight={144}
                  gap={12}
                  radius={14}
                  theme="dark"
                  glowColor="#e5e7eb"
                  enableTilt={true}
                  enableMagnetism={true}
                  enableSpotlight={true}
                  enableBorderGlow={true}
                  clickEffect={true}
                  enableStars={false}
                  textAutoHide={false}
                />
              </div>

              <div className="live-thought-box">
                <div className="live-thought-head">
                  <span className={`dot ${s.status === 'running' ? 'dot--pulse' : 'dot--idle'}`} />
                  <span>{s.status === 'running' ? 'Live Thinking Process' : 'Session Summary'}</span>
                </div>
                <div className="live-thought-text">{s.current_thought}</div>
                {s.current_latex && s.status === 'running' && (
                  <GlassSurface
                    width="100%"
                    height="auto"
                    borderRadius={14}
                    distortionScale={-80}
                    displace={0.22}
                    backgroundOpacity={0.05}
                    className="live-glass-formula"
                    style={{ minHeight: 68, marginTop: 10 }}
                  >
                    <KatexBlock tex={s.current_latex} />
                  </GlassSurface>
                )}
                {(s.thought_log || []).length > 0 && (
                  <div className="thought-log-list">
                    {(s.thought_log || []).slice(0, 8).map((ev, eIdx) => (
                      <div key={eIdx} className="thought-log-row">
                        <span className="thought-log-ts">{fmtClock(ev.ts)}</span>
                        <span className={`thought-tag thought-tag--${ev.tag || 'think'}`}>
                          {String(ev.tag || 'step').replace('_', ' ').toUpperCase()}
                        </span>
                        <span className="thought-log-msg">{ev.text}</span>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              <div className="session-controls-row">
                <div className="filter-pills">
                  {[
                    { id: 'all', label: `All (${rawList.length})` },
                    { id: 'proved', label: 'Proved' },
                    { id: 'disproved', label: 'Disproved' },
                    { id: 'open', label: 'Open / Extremal' },
                    { id: 'promoted', label: 'Promoted Lemmas' },
                    { id: 'pinned', label: `Pinned (${pinnedCount})` }
                  ].map(f => (
                    <button
                      key={f.id}
                      type="button"
                      className={`filter-pill ${sessionFilter === f.id ? 'is-active' : ''}`}
                      onClick={() => setSessionFilter(f.id)}
                    >
                      {f.label}
                    </button>
                  ))}
                </div>
                <div className="session-filter-right">
                  <input
                    type="text"
                    className="session-search-input"
                    value={sessionSearch}
                    onChange={e => setSessionSearch(e.target.value)}
                    placeholder="Filter formula, graph6, trace…"
                  />
                  <select
                    className="session-select"
                    value={sessionClassFilter}
                    onChange={e => setSessionClassFilter(e.target.value)}
                  >
                    <option value="all">All Classes</option>
                    <option value="CLASS_CONN">Connected</option>
                    <option value="CLASS_TREE">Trees</option>
                    <option value="CLASS_BIP">Bipartite</option>
                    <option value="CLASS_CUBIC">Cubic</option>
                    <option value="CLASS_PLANAR">Planar</option>
                    <option value="CLASS_TRIFREE">Triangle-Free</option>
                  </select>
                  <div className="filter-pills">
                    <button
                      type="button"
                      className={`filter-pill ${sessionSort === 'newest' ? 'is-active' : ''}`}
                      onClick={() => setSessionSort('newest')}
                    >
                      Newest
                    </button>
                    <button
                      type="button"
                      className={`filter-pill ${sessionSort === 'score' ? 'is-active' : ''}`}
                      onClick={() => setSessionSort('score')}
                    >
                      Top Score
                    </button>
                  </div>
                </div>
              </div>

              <div className="disc-grid">
                {displayed.length === 0 ? (
                  <div className="muted">Waiting for matching discoveries in this session…</div>
                ) : (
                  displayed.map((item, idx) => {
                    const badgeKey =
                      item.status === 'proved'
                        ? 'proved'
                        : item.status === 'unbroken_extremal'
                          ? 'unbroken'
                          : 'disproved';
                    const g6 = item.counterexample?.graph6 || item.extremal?.sharpest_witness_graph6;
                    const pinKey = item.ast_hash || item.id;
                    const isPinned = pinnedHashes.includes(pinKey);
                    const cleanLatex = String(item.latex || '').replace(/^\\text\{[^}]+\}:\\;\s*/, '');
                    return (
                      <MagneticSurface
                        key={`${item.id || idx}-${idx}`}
                        className={`disc-card ${isPinned ? 'disc-card--pinned' : ''}`}
                        magnet={4}
                        tilt={2.8}
                      >
                        <div className="disc-card__head">
                          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                            <StatusBadge status={badgeKey} />
                            <span className="score-badge">Score {item.interestingness_score}</span>
                          </div>
                          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                            <span className="muted-sm">{item.graph_class_human || item.graph_class}</span>
                            <button
                              type="button"
                              className={`pin-btn ${isPinned ? 'is-pinned' : ''}`}
                              title={isPinned ? 'Unpin discovery' : 'Pin noteworthy discovery'}
                              onClick={() => togglePinDiscovery(pinKey)}
                            >
                              {isPinned ? '★' : '☆'}
                            </button>
                          </div>
                        </div>

                        {item.latex && <KatexBlock tex={item.latex} />}

                        {g6 && (
                          <img
                            src={`/api/graph.png?g6=${encodeURIComponent(g6)}`}
                            alt={`Graph ${g6}`}
                            className="ce-image"
                            style={{ marginTop: 8 }}
                          />
                        )}

                        {item.counterexample && (
                          <div className="muted-sm" style={{ marginTop: 8 }}>
                            Counterexample: {item.counterexample.num_nodes} vertices, {item.counterexample.num_edges} edges
                            {item.counterexample.named_graph ? ` (${item.counterexample.named_graph})` : ''}
                          </div>
                        )}
                        {item.proof && (
                          <div className="muted-sm" style={{ marginTop: 8 }}>
                            Proved in {item.proof.proved_in_steps} step(s)
                            {item.proof.promoted_to_lemma_bank ? ' · Promoted to LemmaBank' : ''}
                          </div>
                        )}
                        {item.extremal && (
                          <div className="muted-sm" style={{ marginTop: 8 }}>
                            Closest gap: {item.extremal.best_margin}
                          </div>
                        )}

                        <details className="tech-details" style={{ marginTop: 10 }}>
                          <summary>Thinking &amp; Verification Trace</summary>
                          <div className="tech-details__body">
                            {(item.pipeline_trace || []).map((step, sIdx) => (
                              <div key={sIdx}>• {step}</div>
                            ))}
                            {(item.proof?.human_steps || []).map((hs, hIdx) => (
                              <div key={`hs-${hIdx}`} className="muted">{hs}</div>
                            ))}
                            {item.counterexample?.margin_50dp && (
                              <div>50-dp margin: <code>{item.counterexample.margin_50dp}</code></div>
                            )}
                          </div>
                        </details>

                        <div style={{ marginTop: 10, display: 'flex', justifyContent: 'flex-end' }}>
                          <button
                            type="button"
                            className="ghost-action-btn"
                            onClick={() =>
                              askQuestion(
                                `For ${item.graph_class_human || 'connected graphs'}, prove or disprove ${cleanLatex}`
                              )
                            }
                          >
                            Inspect in Chat
                          </button>
                        </div>
                      </MagneticSurface>
                    );
                  })
                )}
              </div>
            </div>
          );
        })()}

        {nav === 'explore' && (
          <div className="panel-scroll">
            <div className="panel-head">
              <div>
                <h2>Explore Mathematics &amp; Discoveries</h2>
                <p>Manage live discovery sessions, browse verified theorems, or test problems in Chat.</p>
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

            <MagneticSurface className="master-discovery-bar" magnet={3.5} tilt={1.8}>
              <div>
                <div className="master-discovery-title">Autonomous Discovery Sessions</div>
                <div className="muted-sm">
                  Start a timed run (or type <code>/discovery 6h</code> in Chat) to mine, prove, and rank conjectures.
                </div>
              </div>
              <div className="session-top-actions">
                <input
                  type="number"
                  min={1}
                  max={720}
                  className="session-min-input"
                  value={customMinutes}
                  onChange={e => setCustomMinutes(Math.max(1, Math.min(720, Number(e.target.value) || 1)))}
                  title="Duration in minutes"
                />
                <span className="muted-sm">min</span>
                <select
                  className="session-select"
                  value={customMode}
                  onChange={e => setCustomMode(e.target.value)}
                >
                  <option value="research">Research (Sharp)</option>
                  <option value="mixed">Mixed</option>
                  <option value="clean">Clean</option>
                  <option value="frontier">Frontier</option>
                </select>
                <button
                  type="button"
                  className="ghost-action-btn"
                  onClick={() =>
                    startDiscoverySession({ minutes: customMinutes, mode: customMode }).then(s => openDiscoverySession(s.id))
                  }
                >
                  Start Custom
                </button>
                <button
                  type="button"
                  className="run-btn"
                  onClick={() => startDiscoverySession({ minutes: 360, mode: 'research' }).then(s => openDiscoverySession(s.id))}
                >
                  Start 6h Overnight
                </button>
              </div>
            </MagneticSurface>

            {discoverySessions.length > 0 && (
              <div className="master-sessions-list">
                {discoverySessions.map(s => (
                  <MagneticSurface key={s.id} className="master-session-row" magnet={3.5} tilt={1.8}>
                    <div className="disc-session-card__left">
                      <div className="disc-session-card__title">
                        <span className={`dot ${s.status === 'running' ? 'dot--pulse' : 'dot--idle'}`} />
                        <span>{s.title}</span>
                        <span className="muted-sm">({s.status} · {s.mode} · {s.candidates_per_min || 0}/min)</span>
                      </div>
                      <div className="disc-session-card__stats">
                        <span>Elapsed: {fmtClock(s.elapsed_sec)}</span>
                        <span>· Tested: {s.stats?.candidates_tested || 0}</span>
                        <span>· Proved: {s.stats?.proved || 0}</span>
                        <span>· Disproved: {s.stats?.disproved || 0}</span>
                        <span>· Open: {s.stats?.open_created || 0}</span>
                        <span>· Top Score: {s.top_score || 0}</span>
                      </div>
                    </div>
                    <div className="disc-session-card__actions">
                      <button type="button" className="run-btn" onClick={() => openDiscoverySession(s.id)}>
                        Open
                      </button>
                      {s.status === 'running' ? (
                        <button type="button" className="ghost-action-btn" onClick={() => stopDiscoverySession(s.id)}>
                          Stop
                        </button>
                      ) : (
                        <button type="button" className="ghost-action-btn" onClick={() => deleteDiscoverySession(s.id)}>
                          Remove
                        </button>
                      )}
                    </div>
                  </MagneticSurface>
                ))}
              </div>
            )}

            <div className="bento-kpis">
              <MagicBento
                items={discoveryKPIs}
                columns={4}
                rowHeight={136}
                gap={12}
                radius={14}
                theme="dark"
                glowColor="#e5e7eb"
                enableTilt={true}
                enableMagnetism={true}
                enableSpotlight={true}
                enableBorderGlow={true}
                clickEffect={true}
                enableStars={false}
                textAutoHide={false}
              />
            </div>

            {flatDiscoveries.length > 0 && (
              <>
                <h3 className="section-subhead">Verified Library</h3>
                <div className="disc-grid">
                  {flatDiscoveries.map((item, idx) => (
                    <MagneticSurface key={`${item.ast_hash || idx}-${idx}`} className="disc-card" magnet={4} tilt={2.6}>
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
                    </MagneticSurface>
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
