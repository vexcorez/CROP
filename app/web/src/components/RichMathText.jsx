import { useMemo } from 'react';
import katex from 'katex';

const CLASS_HUMAN = {
  CLASS_CONN: 'connected graphs',
  CLASS_TREE: 'trees',
  CLASS_BIP: 'bipartite graphs',
  CLASS_REG: 'regular graphs',
  CLASS_CUBIC: 'cubic graphs',
  CLASS_TRIFREE: 'triangle-free graphs',
  CLASS_CLAWFREE: 'claw-free graphs',
  CLASS_PLANAR: 'planar graphs'
};

/**
 * Normalize raw backend math/graph syntax outside LaTeX delimiters into clean inline KaTeX
 * or crisp Unicode symbols so no underscores, curly braces, or code tokens leak to users.
 */
function normalizePlainMath(text) {
  let out = String(text || '');
  for (const [tok, label] of Object.entries(CLASS_HUMAN)) {
    out = out.replaceAll(tok, label);
  }
  out = out
    .replace(/([A-Za-z0-9)])\*\*(\d+)/g, (_, b, p) => `$${b}^{${p}}$`)
    .replace(/\b([KCPQWS])_\{([0-9,]+)\}/g, (_, g, sub) => `$${g}_{${sub}}$`)
    .replace(/\b([KCPQWS])_(\d+)\b/g, (_, g, sub) => `$${g}_{${sub}}$`)
    .replace(/\b(?:lambda|lam)_([12n])\b/g, (_, s) => `$\\lambda_${s}$`)
    .replace(/\bmu_([2n])\b/g, (_, s) => `$\\mu_${s}$`)
    .replace(/\bd_avg\b/g, '$\\bar{d}$')
    .replace(/\bd_max\b/g, '$\\Delta$')
    .replace(/\bd_min\b/g, '$\\delta$')
    .replace(/\bM_1\(G\)/g, '$M_1(G)$')
    .replace(/\balpha\(G\)/g, '$\\alpha(G)$')
    .replace(/\bchi\(G\)/g, '$\\chi(G)$')
    .replace(/\bomega\(G\)/g, '$\\omega(G)$')
    .replace(/\bgamma\(G\)/g, '$\\gamma(G)$')
    .replace(/\bnu\(G\)/g, '$\\nu(G)$')
    .replace(/<=/g, '≤')
    .replace(/>=/g, '≥')
    .replace(/!=/g, '≠')
    .replace(/->/g, '→');
  return out;
}

function renderInlineLatex(tex, displayMode = false) {
  try {
    return katex.renderToString(tex, { throwOnError: false, displayMode });
  } catch {
    return tex;
  }
}

function InlineTokens({ text }) {
  const tokens = useMemo(() => {
    const normalized = normalizePlainMath(text);
    const parts = [];
    // Match $$...$$, $...$, `...`, or **...**
    const re = /(\$\$[\s\S]+?\$\$|\$[^$\n]+?\$|`[^`\n]+?`|\*\*[^*\n]+?\*\*)/g;
    let last = 0;
    let match;
    while ((match = re.exec(normalized)) !== null) {
      if (match.index > last) {
        parts.push({ type: 'text', value: normalized.slice(last, match.index) });
      }
      const raw = match[0];
      if (raw.startsWith('$$') && raw.endsWith('$$')) {
        parts.push({ type: 'math-display', value: raw.slice(2, -2).trim() });
      } else if (raw.startsWith('$') && raw.endsWith('$')) {
        parts.push({ type: 'math-inline', value: raw.slice(1, -1).trim() });
      } else if (raw.startsWith('`') && raw.endsWith('`')) {
        parts.push({ type: 'code', value: raw.slice(1, -1) });
      } else if (raw.startsWith('**') && raw.endsWith('**')) {
        parts.push({ type: 'bold', value: raw.slice(2, -2) });
      }
      last = match.index + raw.length;
    }
    if (last < normalized.length) {
      parts.push({ type: 'text', value: normalized.slice(last) });
    }
    return parts;
  }, [text]);

  return tokens.map((tok, i) => {
    if (tok.type === 'math-display') {
      return (
        <div
          key={i}
          className="rich-math__display"
          dangerouslySetInnerHTML={{ __html: renderInlineLatex(tok.value, true) }}
        />
      );
    }
    if (tok.type === 'math-inline') {
      return (
        <span
          key={i}
          className="rich-math__inline"
          dangerouslySetInnerHTML={{ __html: renderInlineLatex(tok.value, false) }}
        />
      );
    }
    if (tok.type === 'code') {
      return <code key={i} className="rich-math__code">{tok.value}</code>;
    }
    if (tok.type === 'bold') {
      return <strong key={i}><InlineTokens text={tok.value} /></strong>;
    }
    return <span key={i}>{tok.value}</span>;
  });
}

export default function RichMathText({ text, className = '' }) {
  const blocks = useMemo(() => {
    const rawLines = String(text || '').split(/\r?\n/);
    const out = [];
    let listItems = [];

    const flushList = () => {
      if (listItems.length > 0) {
        out.push({ kind: 'list', items: listItems });
        listItems = [];
      }
    };

    for (const line of rawLines) {
      const trimmed = line.trim();
      if (!trimmed) {
        flushList();
        continue;
      }
      if (/^(?:•|-|\*)\s+/.test(trimmed)) {
        listItems.push(trimmed.replace(/^(?:•|-|\*)\s+/, ''));
      } else {
        flushList();
        out.push({ kind: 'para', text: trimmed });
      }
    }
    flushList();
    return out;
  }, [text]);

  if (!text) return null;

  return (
    <div className={`rich-math ${className}`}>
      {blocks.map((blk, idx) =>
        blk.kind === 'list' ? (
          <ul key={idx} className="rich-math__list">
            {blk.items.map((item, j) => (
              <li key={j}>
                <InlineTokens text={item} />
              </li>
            ))}
          </ul>
        ) : (
          <p key={idx} className="rich-math__para">
            <InlineTokens text={blk.text} />
          </p>
        )
      )}
    </div>
  );
}
