/*
 * In-browser backend for the static demo (GitHub Pages).
 *
 * A line-by-line port of backend/app/text.py, retrieval.py, grounding.py and pipeline.py, plus the API routes
 * the frontend calls (/chat, /documents, /documents/{id}/compare/{id}, /feedback, /metrics, /evaluation/results).
 * The fitted TF-IDF vocabulary and LSA projection, version comparisons and evaluation results come from
 * docs/demo-data.json, built by scripts/export_static_demo.py. No LLM is called: answers use the deterministic
 * extractive generator, exactly as the API does when no LLM key is set.
 * scripts/check_static_parity.mjs checks this port against the Python pipeline on the evaluation questions.
 */
(function (root) {
  "use strict";

  // ---------- text.py ----------
  const TOKEN = /[a-z0-9]+(?:[._+\-][a-z0-9]+)*/g;
  const SENTENCE = /(?<=[.!?])\s+(?=[A-Z0-9])/;
  const COMPOUND = /[._+\-]/;
  const DERIVATIONAL = ["ations", "ation", "ments", "ment", "ate", "ness", "ly"];
  let STOPWORDS = new Set();

  function stem(word) {
    if (!/^[a-z]+$/.test(word) || word.length <= 3) return word;
    if (word.endsWith("ies") && word.length > 4) word = word.slice(0, -3) + "y";
    else if (word.endsWith("ied") && word.length > 4) word = word.slice(0, -3) + "y";
    else if (word.endsWith("sses")) word = word.slice(0, -2);
    else if (word.endsWith("s") && !["ss", "us", "is"].some((e) => word.endsWith(e))) word = word.slice(0, -1);
    for (const suffix of ["ating", "ated", "ing", "ed"]) {
      if (word.endsWith(suffix) && word.length - suffix.length >= 3) {
        word = word.slice(0, -suffix.length);
        if (word.length > 3 && word[word.length - 1] === word[word.length - 2] && !"lsz".includes(word[word.length - 1])) word = word.slice(0, -1);
        break;
      }
    }
    for (const suffix of DERIVATIONAL) {
      if (word.endsWith(suffix) && word.length - suffix.length >= 3) { word = word.slice(0, -suffix.length); break; }
    }
    return word.length > 4 && word.endsWith("e") ? word.slice(0, -1) : word;
  }

  const rawTokens = (text) => text.toLowerCase().match(TOKEN) || [];

  function tokens(text) {
    const out = [];
    for (const raw of rawTokens(text)) {
      out.push(stem(raw));
      const parts = raw.split(COMPOUND).filter((p) => p && !/^\d+$/.test(p));
      if (parts.length > 1) for (const p of parts) out.push(stem(p));
    }
    return out;
  }

  function contentTerms(text) {
    const seen = new Set(), out = [];
    for (const raw of rawTokens(text)) {
      if (STOPWORDS.has(raw)) continue;
      const term = stem(raw);
      if (!seen.has(term)) { seen.add(term); out.push(term); }
    }
    return out;
  }

  const sentences = (text) => text.split(SENTENCE).map((s) => s.trim()).filter(Boolean);

  // ---------- corpus.py ----------
  const searchable = (d) => `${d.title} ${d.tags.join(" ")} ${d.content}`;
  function versionsOf(family, docs) {
    return docs.filter((d) => d.family === family).map((d, i) => [d, i])
      .sort((a, b) => (b[0].date > a[0].date ? 1 : b[0].date < a[0].date ? -1 : a[1] - b[1])).map(([d]) => d);
  }

  // ---------- retrieval.py ----------
  const LEGACY_CUES = new Set(["previous", "old", "older", "legacy", "earlier", "former", "v1", "v2", "v2.1", "v1.3",
    "compare", "comparison", "changed", "change", "history", "deprecated", "still", "used"]);
  const VERSION_REF = /\bv?\d+\.\d+\b/;

  function wantsHistory(query) {
    const q = query.toLowerCase();
    const words = q.match(/[a-z0-9.]+/g) || [];
    return words.some((w) => LEGACY_CUES.has(w)) || VERSION_REF.test(q);
  }

  const counter = (items) => { const m = new Map(); for (const t of items) m.set(t, (m.get(t) || 0) + 1); return m; };
  const normalise = (v) => { const n = Math.hypot(...v); return n === 0 ? v : v.map((x) => x / n); };

  class Retriever {
    constructor(docs, lsa, k1 = 1.5, b = 0.75) {
      this.docs = docs; this.k1 = k1; this.b = b;
      this.docTokens = docs.map((d) => tokens(searchable(d)));
      this.titleTokens = docs.map((d) => new Set(tokens(d.title + " " + d.tags.join(" "))));
      this.docFreq = new Map();
      for (const toks of this.docTokens) for (const t of new Set(toks)) this.docFreq.set(t, (this.docFreq.get(t) || 0) + 1);
      this.avgLen = this.docTokens.reduce((s, t) => s + t.length, 0) / this.docTokens.length;
      this.termCounts = this.docTokens.map(counter);
      this.vocab = new Map(lsa.terms.map((t, i) => [t, i]));
      this.tfidfIdf = lsa.idf; this.components = lsa.components; this.docVectors = lsa.doc_vectors;
    }

    idf(term) {
      const n = this.docs.length, df = this.docFreq.get(term) || 0;
      return Math.log((n - df + 0.5) / (df + 0.5) + 1);
    }

    bm25(query) {
      const q = tokens(query);
      return this.termCounts.map((counts, i) => {
        const norm = 1 - this.b + (this.b * this.docTokens[i].length) / this.avgLen;
        let s = 0;
        for (const t of q) if (counts.has(t)) { const c = counts.get(t); s += (this.idf(t) * c * (this.k1 + 1)) / (c + this.k1 * norm); }
        return s;
      });
    }

    dense(query) {
      // TfidfVectorizer(analyzer=tokens, sublinear_tf=True, norm="l2") then TruncatedSVD.transform, then L2-normalise.
      const counts = counter(tokens(query).filter((t) => this.vocab.has(t)));
      let entries = [...counts].map(([t, c]) => [this.vocab.get(t), (1 + Math.log(c)) * this.tfidfIdf[this.vocab.get(t)]]);
      const norm = Math.hypot(...entries.map(([, v]) => v));
      if (norm > 0) entries = entries.map(([j, v]) => [j, v / norm]);
      const vec = normalise(this.components.map((row) => entries.reduce((s, [j, v]) => s + row[j] * v, 0)));
      return this.docVectors.map((d) => d.reduce((s, x, k) => s + x * vec[k], 0));
    }

    search(query, mode = "hybrid_rerank", limit = 5) {
      const started = performance.now();
      const allowed = this.docs.map((_, i) => i);
      const bm25 = this.bm25(query), dense = this.dense(query);
      const byBm25 = [...allowed].sort((a, b) => bm25[b] - bm25[a]);
      const byDense = [...allowed].sort((a, b) => dense[b] - dense[a]);
      let ranked;
      if (mode === "bm25") ranked = byBm25.filter((i) => bm25[i] > 0).map((i) => [i, bm25[i]]);
      else if (mode === "dense") ranked = byDense.map((i) => [i, dense[i]]);
      else {
        const fused = new Map();
        for (const order of [byBm25, byDense]) order.forEach((i, r) => fused.set(i, (fused.get(i) || 0) + 1 / (60 + r + 1)));
        ranked = mode === "hybrid_rerank" ? [...fused].map(([i, s]) => [i, this.rerank(query, i, s)]) : [...fused];
        ranked.sort((x, y) => y[1] - x[1]);
      }
      const hits = ranked.slice(0, limit).map(([i, s]) => ({ document: this.docs[i], score: s }));
      return [hits, Math.round((performance.now() - started) * 100) / 100];
    }

    rerank(query, i, fused) {
      const q = new Set(tokens(query));
      let num = 0, den = 0;
      for (const t of q) { den += this.idf(t); if (this.titleTokens[i].has(t)) num += this.idf(t); }
      let score = fused * (1 + num / (den || 1));
      if (this.docs[i].status === "superseded" && !wantsHistory(query)) score *= 0.6;
      return score;
    }
  }

  // ---------- grounding.py ----------
  let G = null; // thresholds and refusal text from the export
  const FRAMING_TERMS = new Set(["compare", "comparison", "current", "currently", "previous", "old", "older", "latest",
    "new", "newer", "version", "versions", "legacy", "earlier", "changed", "change"].map(stem));
  const SUPERSESSION = /\bsupersede[sd]?\b|\breplaced by\b/i;
  const QUANTITY_QUESTION = /\b(how (long|many|much|often|soon)|what is the (maximum|minimum|limit|default)|when)\b/i;
  const HAS_QUANTITY = /\d|\b(one|two|three|five|seven|ten|six|hour|day|week|month|year|sunday|monday)s?\b/i;

  const weight = (r, term) => (r.docFreq.has(term) ? r.idf(term) : Math.log(r.docs.length + 1) + 1);

  function coverage(r, query, hit) {
    const terms = contentTerms(query).filter((t) => !FRAMING_TERMS.has(t));
    if (!terms.length) return [0, []];
    const present = new Set(tokens(searchable(hit.document)));
    let total = 0, found = 0;
    for (const t of terms) { const w = weight(r, t); total += w; if (present.has(t)) found += w; }
    return [found / total, terms.filter((t) => !present.has(t))];
  }

  function ground(r, query, hits) {
    const threshold = G.coverage_threshold;
    if (!hits.length) return { evidence: [], coverage: 0, insufficient: true, missing: contentTerms(query) };
    const scored = hits.slice(0, G.max_evidence).map((h) => [h, ...coverage(r, query, h)]);
    const bestCov = Math.max(...scored.map((s) => s[1]));
    const missing = scored.reduce((best, s) => (s[2].length < best[2].length ? s : best))[2];
    if (bestCov < threshold) return { evidence: [], coverage: bestCov, insufficient: true, missing };
    const top = hits[0].score;
    let evidence = scored.filter(([h, c]) => h === hits[0] || (h.score >= G.evidence_relative_score * top && c >= threshold)).map(([h]) => h);
    if (wantsHistory(query)) {
      const family = evidence[0].document.family;
      const scores = new Map(hits.map((h) => [h.document.document_id, h.score]));
      evidence = versionsOf(family, r.docs).map((d) => ({ document: d, score: scores.get(d.document_id) || 0 }));
    }
    return { evidence: evidence.slice(0, G.max_evidence), coverage: bestCov, insufficient: false, missing };
  }

  function sentenceScore(r, terms, sentence, wantsQuantity) {
    const st = new Set(tokens(sentence));
    let score = 0;
    for (const t of terms) if (st.has(t)) score += weight(r, t);
    if (score && wantsQuantity && HAS_QUANTITY.test(sentence)) score *= 1.5;
    return score;
  }

  function extractiveAnswer(r, query, evidence, maxSentences = 3) {
    const terms = new Set(contentTerms(query).filter((t) => !FRAMING_TERMS.has(t)));
    const wantsQuantity = QUANTITY_QUESTION.test(query);
    const picked = [];
    evidence.forEach((hit, k) => {
      const n = k + 1;
      let ranked = sentences(hit.document.content).map((s, idx) => [sentenceScore(r, terms, s, wantsQuantity), idx, s])
        .sort((a, b) => b[0] - a[0] || a[1] - b[1]);
      const substantive = ranked.filter((x) => x[0] > 0 && !SUPERSESSION.test(x[2]));
      ranked = substantive.length ? substantive : ranked;
      if (!ranked.length || ranked[0][0] === 0) return;
      const best = [ranked[0]];
      if (ranked.length > 1 && ranked[1][0] >= 0.75 * ranked[0][0] && n === 1) best.push(ranked[1]);
      for (const [, , sentence] of best.sort((a, b) => a[1] - b[1])) picked.push(`${sentence} [${n}]`);
    });
    return picked.length ? picked.slice(0, maxSentences).join(" ") : G.refusal;
  }

  function highlightSentences(answer, evidence) {
    const docTokens = evidence.map((h) => sentences(h.document.content).map((s) => new Set(tokens(s))));
    const marks = evidence.map(() => new Set());
    for (const m of answer.matchAll(/(.+?)\s*((?:\[\d+\]\s*)+)(?=\s|$)/gs)) {
      const segment = m[1], cites = m[2];
      if (!new Set(tokens(segment)).size) continue;
      for (const n of (cites.match(/\d+/g) || []).map(Number)) {
        if (n < 1 || n > evidence.length) continue;
        for (const part of sentences(segment.trim())) {
          const pt = new Set(tokens(part));
          const scores = docTokens[n - 1].map((t) => {
            if (!t.size) return 0;
            let inter = 0; for (const x of pt) if (t.has(x)) inter++;
            return inter / new Set([...pt, ...t]).size;
          });
          if (scores.length && Math.max(...scores) >= 0.25) marks[n - 1].add(scores.indexOf(Math.max(...scores)));
        }
      }
    }
    return marks.map((s) => [...s].sort((a, b) => a - b));
  }

  function readableTerms(query, stems) {
    const wanted = new Set(stems), out = [];
    for (const raw of rawTokens(query)) if (wanted.has(stem(raw)) && !out.includes(raw) && !STOPWORDS.has(raw)) out.push(raw);
    return out;
  }

  // ---------- pipeline.py ----------
  const INTENTS = [
    ["payments", ["withdraw", "deposit", "fee", "wire", "card"]],
    ["security", ["login", "password", "secret", "2fa", "two-factor", "phishing", "allowlist", "session", "code"]],
    ["incident investigation", ["incident", "outage", "latency", "disconnected", "2025"]],
    ["trading", ["order", "market", "settle", "margin", "option", "split", "trade"]],
    ["api troubleshooting", ["api", "429", "401", "403", "token", "webhook", "websocket", "rate", "page", "sdk"]],
  ];
  const EXPANSIONS = [["429", "HTTP 429 rate limit exceeded Retry-After"], ["2fa", "two-factor authentication"], ["kyc", "identity verification"]];

  function classify(query) {
    const q = query.toLowerCase();
    const hit = INTENTS.find(([, cues]) => cues.some((c) => q.includes(c)));
    return hit ? hit[0] : "documentation lookup";
  }

  function rewrite(query) {
    const words = query.toLowerCase().split(/\s+/).filter(Boolean);
    const extra = EXPANSIONS.filter(([k]) => words.includes(k) || query.trim().toLowerCase() === k).map(([, v]) => v);
    return extra.length ? `${query} ${extra.join(" ")}` : query;
  }

  function answerQuestion(r, query) {
    const started = performance.now();
    const rewritten = rewrite(query);
    const [hits, retrievalMs] = r.search(rewritten);
    const g = ground(r, query, hits);
    const timings = { retrieval_ms: retrievalMs, generation_ms: 0 };
    const missing = readableTerms(query, g.missing);
    const total = () => Math.round((performance.now() - started) * 100) / 100;
    if (g.insufficient) {
      return { answer: G.refusal, insufficient: true, evidence: [], retrieved: hits, intent: classify(query), rewritten,
        coverage: g.coverage, generator: "refusal", timings: { ...timings, total_ms: total() }, missing };
    }
    return { answer: extractiveAnswer(r, query, g.evidence), insufficient: false, evidence: g.evidence, retrieved: hits,
      intent: classify(query), rewritten, coverage: g.coverage, generator: "extractive", timings: { ...timings, total_ms: total() }, missing };
  }

  // ---------- main.py routes ----------
  const round = (x, d) => Math.round(x * 10 ** d) / 10 ** d;
  const hitDict = (h) => ({ ...h.document, tags: [...h.document.tags], score: round(h.score, 4), passage: h.document.content });
  const uuid = () => (crypto.randomUUID ? crypto.randomUUID() : String(Date.now()) + Math.random().toString(16).slice(2));

  // Per-browser telemetry (the API keeps it in SQLite); wrapped because storage can be unavailable.
  const KEY = "tradedocs-demo-telemetry";
  const load = () => { try { return JSON.parse(localStorage.getItem(KEY)) || { events: [], feedback: [] }; } catch { return { events: [], feedback: [] }; } };
  const save = (t) => { try { localStorage.setItem(KEY, JSON.stringify(t)); } catch { /* demo works without storage */ } };

  function chat(r, query) {
    const request_id = uuid();
    const result = answerQuestion(r, query);
    const cited = (result.answer.match(/\[(\d+)\]/g) || []).map((c) => Number(c.slice(1, -1)));
    if (!result.insufficient && (!cited.length || Math.max(...cited) > result.evidence.length)) throw { status: 502, detail: "Citation validation failed" };
    const event = {
      request_id, query, intent: result.intent, rewritten_query: result.rewritten,
      retrieval_ms: result.timings.retrieval_ms, generation_ms: result.timings.generation_ms, total_ms: result.timings.total_ms,
      retrieved_document_ids: result.retrieved.map((h) => h.document.document_id),
      citations: result.evidence.map((h) => h.document.document_id), insufficient_evidence: result.insufficient,
    };
    const t = load(); t.events.push(event); save(t);
    const highlights = highlightSentences(result.answer, result.evidence);
    return {
      request_id, answer: result.answer, intent: result.intent, rewritten_query: result.rewritten,
      evidence: result.evidence.map((h, i) => ({ ...hitDict(h), sentences: sentences(h.document.content), highlight: highlights[i] })),
      retrieved: result.retrieved.map(hitDict), insufficient_evidence: result.insufficient,
      evidence_coverage: round(result.coverage, 3), coverage_threshold: G.coverage_threshold, missing_terms: result.missing,
      generator: result.generator, metrics: event,
    };
  }

  function metrics() {
    const { events, feedback } = load();
    const total = events.length, lat = events.map((e) => e.total_ms).sort((a, b) => a - b);
    const intents = {}; for (const e of events) intents[e.intent] = (intents[e.intent] || 0) + 1;
    const helpful = feedback.filter((f) => f.helpful).length;
    return {
      total_queries: total, helpful_rate: feedback.length ? helpful / feedback.length : null, feedback_count: feedback.length,
      unanswerable_rate: total ? events.filter((e) => e.insufficient_evidence).length / total : 0,
      average_latency_ms: total ? round(lat.reduce((s, x) => s + x, 0) / total, 2) : 0, intents,
      low_rated_questions: feedback.filter((f) => !f.helpful).slice(-10).reverse()
        .map((f) => ({ query: (events.find((e) => e.request_id === f.request_id) || {}).query, request_id: f.request_id })),
      p50_latency_ms: lat.length ? lat[Math.floor(lat.length / 2)] : 0,
      p95_latency_ms: lat.length ? lat[Math.max(0, Math.ceil(lat.length * 0.95) - 1)] : 0,
    };
  }

  // ---------- wiring ----------
  function create(data) {
    STOPWORDS = new Set(data.stopwords);
    G = data.grounding;
    const r = new Retriever(data.corpus, data.lsa);
    return { retriever: r, data, answerQuestion: (q) => answerQuestion(r, q), chat: (q) => chat(r, q), search: (q, m, l) => r.search(q, m, l) };
  }

  async function route(backend, url, opts) {
    const path = new URL(url, location.href).pathname.replace(/^.*?(\/(chat|feedback|metrics|documents|evaluation|search)\b)/, "$1");
    const body = opts && opts.body ? JSON.parse(opts.body) : {};
    const docs = backend.data.corpus;
    let m;
    if (path === "/chat") return chat(backend.retriever, String(body.query || ""));
    if (path === "/feedback") { const t = load(); t.feedback.push({ request_id: body.request_id, helpful: !!body.helpful }); save(t); return { stored: true }; }
    if (path === "/metrics") return metrics();
    if (path === "/evaluation/results") { if (!backend.data.evaluation) throw { status: 404, detail: "No evaluation results" }; return backend.data.evaluation; }
    if (path === "/documents") return docs;
    if ((m = path.match(/^\/documents\/([^/]+)\/compare\/([^/]+)$/))) {
      const out = backend.data.comparisons[`${decodeURIComponent(m[1])}|${decodeURIComponent(m[2])}`];
      if (!out) throw { status: 422, detail: "Only versions of the same policy can be compared" };
      return out;
    }
    if ((m = path.match(/^\/documents\/([^/]+)$/))) {
      const d = docs.find((x) => x.document_id === decodeURIComponent(m[1]));
      if (!d) throw { status: 404, detail: "Document not found" };
      return { ...d, versions: versionsOf(d.family, docs).map((v) => v.document_id) };
    }
    if (path === "/search") { const [hits, ms] = backend.retriever.search(String(body.query || ""), body.mode, body.limit || 5); return { results: hits.map(hitDict), retrieval_ms: ms }; }
    return null;
  }

  root.TradeDocsBackend = { create, tokens, stem, contentTerms, sentences };

  if (typeof window !== "undefined" && typeof fetch === "function") {
    const realFetch = window.fetch.bind(window);
    const ready = realFetch("demo-data.json").then((r) => r.json()).then(create);
    window.fetch = async (url, opts) => {
      const backend = await ready;
      try {
        const out = await route(backend, String(url), opts);
        if (out === null) return realFetch(url, opts);
        return new Response(JSON.stringify(out), { status: 200, headers: { "content-type": "application/json" } });
      } catch (e) {
        if (e && e.status) return new Response(JSON.stringify({ detail: e.detail }), { status: e.status, headers: { "content-type": "application/json" } });
        throw e;
      }
    };
  }
})(typeof window !== "undefined" ? window : globalThis);
