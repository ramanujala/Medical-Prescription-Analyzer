import React, { useState } from 'react';
import axios from 'axios';
import {
  UploadCloud, FileText, CheckCircle, AlertTriangle,
  ShieldCheck, ShieldAlert, Activity, GitCommit,
  Search, BriefcaseMedical, Eye, Zap
} from 'lucide-react';
import { motion, AnimatePresence } from 'framer-motion';

// ── OCR confidence thresholds (must match backend OCR_CONF_THRESHOLD) ─────────
const HIGH_CONF  = 0.75;   // green  – TrOCR or very clear EasyOCR
const MED_CONF   = 0.55;   // yellow – borderline, shown as-is
// below MED_CONF              red    – low confidence, highlight for review

function App() {
  const [file, setFile]           = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [loading, setLoading]     = useState(false);
  const [result, setResult]       = useState(null);
  const [error, setError]         = useState(null);
  const [dragActive, setDragActive] = useState(false);
  const [showLegend, setShowLegend] = useState(false);

  // ── File handling ────────────────────────────────────────────────────────────
  const setupFile = (selectedFile) => {
    setFile(selectedFile);
    setPreviewUrl(URL.createObjectURL(selectedFile));
    setResult(null);
    setError(null);
  };

  const handleFileChange = (e) => {
    if (e.target.files?.[0]) setupFile(e.target.files[0]);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    if (e.dataTransfer.files?.[0]) setupFile(e.dataTransfer.files[0]);
  };

  // ── Analysis ─────────────────────────────────────────────────────────────────
  const analyzePrescription = async () => {
    if (!file) return;
    setLoading(true);
    setError(null);
    const formData = new FormData();
    formData.append('file', file);
    try {
      const response = await axios.post('http://localhost:8000/api/analyze', formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
      });
      setResult(response.data);
    } catch (err) {
      console.error(err);
      setError(err.response?.data?.detail || 'An error occurred during analysis.');
    } finally {
      setLoading(false);
    }
  };

  // ── Confidence-aware text renderer ───────────────────────────────────────────
  /**
   * Renders extracted text with three layers of highlighting:
   *   1. Medicine names  → blue highlight (existing behaviour)
   *   2. Low-confidence words (< MED_CONF)  → red underline + tooltip
   *   3. Medium-confidence words (< HIGH_CONF) → yellow underline + tooltip
   *
   * Falls back to plain medicine-only highlighting when word_confidences is absent.
   */
  const renderHighlightedText = (text, medicines, wordConfidences) => {
    if (!text) return null;

    const medicineSet = new Set((medicines || []).map(m => m.toLowerCase()));

    // Build a lookup from word text → confidence info
    // (multiple words can share the same surface form; we pop from FIFO to handle duplicates)
    const confQueue = {};
    (wordConfidences || []).forEach(({ word, confidence, source }) => {
      const key = word.toLowerCase();
      if (!confQueue[key]) confQueue[key] = [];
      confQueue[key].push({ confidence, source });
    });

    const tokens = text.split(/(\s+)/);

    return tokens.map((token, idx) => {
      if (!token.trim()) return <span key={idx}>{token}</span>;

      const clean = token.replace(/[.,/#!$%^&*;:{}=\-_`~()]/g, '').toLowerCase();
      const isMed = medicineSet.has(clean);

      // Pop the next confidence entry for this word (FIFO)
      let conf = null;
      let src  = null;
      if (confQueue[clean]?.length > 0) {
        ({ confidence: conf, source: src } = confQueue[clean].shift());
      }

      // Determine highlight class
      let cls = '';
      let title = '';
      if (isMed) {
        cls   = 'highlight-med';
        title = `Medicine detected${conf !== null ? ` · confidence ${(conf * 100).toFixed(0)}%` : ''}`;
      } else if (conf !== null && conf < MED_CONF) {
        cls   = 'highlight-low-conf';
        title = `Low OCR confidence: ${(conf * 100).toFixed(0)}% (${src}) — review manually`;
      } else if (conf !== null && conf < HIGH_CONF) {
        cls   = 'highlight-med-conf';
        title = `Medium OCR confidence: ${(conf * 100).toFixed(0)}% (${src})`;
      }

      return cls
        ? <span key={idx} className={cls} title={title}>{token}</span>
        : <span key={idx}>{token}</span>;
    });
  };

  // ── OCR confidence summary stats ─────────────────────────────────────────────
  const getConfidenceStats = (wordConfidences) => {
    if (!wordConfidences?.length) return null;
    const total = wordConfidences.length;
    const low   = wordConfidences.filter(w => w.confidence < MED_CONF).length;
    const med   = wordConfidences.filter(w => w.confidence >= MED_CONF && w.confidence < HIGH_CONF).length;
    const high  = wordConfidences.filter(w => w.confidence >= HIGH_CONF).length;
    const trocr = wordConfidences.filter(w => w.source === 'trocr').length;
    const avgConf = (wordConfidences.reduce((s, w) => s + w.confidence, 0) / total * 100).toFixed(1);
    return { total, low, med, high, trocr, avgConf };
  };

  // ── Derived data ─────────────────────────────────────────────────────────────
  const fdaProfiles = result?.analysis?.filter(a => a.type === 'fda_clearance') || [];
  const nlpData     = result?.analysis?.find(a => a.type === 'nlp_extraction');
  const confStats   = getConfidenceStats(result?.word_confidences);

  const totalDrugs      = result?.medicines?.length || 0;
  const restrictedDrugs = fdaProfiles.filter(p => p.status === 'restricted').length;
  const riskStatus      = restrictedDrugs > 0 ? 'HIGH RISK DETECTED' : 'STANDARD PROFILE';
  const ocrQuality      = confStats
    ? confStats.avgConf >= 75 ? 'GOOD' : confStats.avgConf >= 55 ? 'FAIR' : 'POOR'
    : '—';
  const ocrQualityColor = ocrQuality === 'GOOD' ? '#10b981' : ocrQuality === 'FAIR' ? '#f59e0b' : '#ef4444';

  return (
    <div className="app-container">
      <header>
        <motion.div initial={{ y: -20, opacity: 0 }} animate={{ y: 0, opacity: 1 }}>
          <h1><BriefcaseMedical size={32} color="var(--accent-color)" /> Complete Clinical Analyzer</h1>
          <p className="subtitle">Advanced diagnostic intelligence and pharmacology vetting suite.</p>
        </motion.div>
      </header>

      <motion.main initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.1 }}>
        {!result ? (
          /* ── Upload screen ─────────────────────────────────────────────────── */
          <div className="card">
            <div
              id="upload-zone"
              className={`upload-area ${dragActive ? 'drag-active' : ''}`}
              onDragEnter={(e) => { e.preventDefault(); setDragActive(true); }}
              onDragLeave={(e) => { e.preventDefault(); setDragActive(false); }}
              onDragOver={(e)  => { e.preventDefault(); setDragActive(true); }}
              onDrop={handleDrop}
              onClick={() => document.getElementById('file-upload').click()}
            >
              <UploadCloud size={48} className="upload-icon" />
              <p className="upload-text">Upload Patient Prescription</p>
              <p className="upload-hint">Drag &amp; Drop Image · or · Click to Browse</p>
              <input id="file-upload" type="file" accept="image/*" onChange={handleFileChange} />
            </div>

            <AnimatePresence>
              {previewUrl && (
                <motion.div
                  initial={{ opacity: 0, height: 0 }}
                  animate={{ opacity: 1, height: 'auto' }}
                  exit={{ opacity: 0, height: 0 }}
                  style={{ marginTop: '2rem', textAlign: 'center' }}
                >
                  <img src={previewUrl} alt="Preview" className="img-preview" style={{ maxWidth: '420px' }} />
                  <div style={{ marginTop: '1.25rem' }}>
                    <button id="analyze-btn" className="btn" onClick={analyzePrescription} disabled={loading}>
                      {loading
                        ? <><span className="loader" /> Running Medical Heuristics…</>
                        : <><Activity size={20} /> Initialize Pipeline</>}
                    </button>
                  </div>
                </motion.div>
              )}
            </AnimatePresence>

            {error && (
              <div style={{ marginTop: '1rem', color: '#ef4444', textAlign: 'center' }}>
                <AlertTriangle size={20} style={{ verticalAlign: 'middle' }} /> {error}
              </div>
            )}
          </div>
        ) : (
          /* ── Results screen ────────────────────────────────────────────────── */
          <div className="results-section">

            {/* Analytics banner */}
            <div className="analytics-banner">
              <div className="stat-block">
                <span className="stat-label">System Status</span>
                <span className="stat-value" style={{ color: '#10b981' }}>Analysis Complete</span>
              </div>
              <div className="stat-block">
                <span className="stat-label">Pharmacology Targets</span>
                <span className="stat-value">{totalDrugs} Detected</span>
              </div>
              <div className="stat-block">
                <span className="stat-label">Safety Grade</span>
                <span className="stat-value" style={{ color: restrictedDrugs > 0 ? '#ef4444' : '#10b981' }}>
                  {riskStatus}
                </span>
              </div>
              {confStats && (
                <div className="stat-block">
                  <span className="stat-label">OCR Quality</span>
                  <span className="stat-value" style={{ color: ocrQualityColor }}>
                    {ocrQuality} · {confStats.avgConf}%
                  </span>
                </div>
              )}
              <button
                id="new-analysis-btn"
                className="btn btn-outline"
                onClick={() => { setResult(null); setFile(null); setPreviewUrl(null); }}
              >
                Analyze New Document
              </button>
            </div>

            <div className="results-grid">

              {/* ── Left column: OCR + NLP ───────────────────────────────────── */}
              <div className="grid-column">

                {/* OCR card */}
                <div className="card" style={{ marginBottom: '1.5rem' }}>
                  <div className="card-title">
                    <Search size={20} color="var(--accent-color)" /> Target Document (OCR)
                  </div>

                  <img src={previewUrl} alt="Analyzed Document" className="img-preview" style={{ marginBottom: '1rem' }} />

                  {/* Extraction header with legend toggle */}
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.5rem' }}>
                    <div className="list-title">Diagnostic Extraction Engine</div>
                    {confStats && (
                      <button
                        className="legend-toggle"
                        onClick={() => setShowLegend(v => !v)}
                        title="Toggle confidence legend"
                      >
                        <Eye size={14} /> Legend
                      </button>
                    )}
                  </div>

                  {/* Confidence legend */}
                  <AnimatePresence>
                    {showLegend && (
                      <motion.div
                        className="conf-legend"
                        initial={{ opacity: 0, height: 0 }}
                        animate={{ opacity: 1, height: 'auto' }}
                        exit={{ opacity: 0, height: 0 }}
                      >
                        <span className="legend-item"><span className="legend-dot blue" /> Medicine</span>
                        <span className="legend-item"><span className="legend-dot yellow" /> Medium confidence (&lt;75%)</span>
                        <span className="legend-item"><span className="legend-dot red" /> Low confidence (&lt;55%) — review</span>
                        {confStats && (
                          <span className="legend-item conf-meta">
                            <Zap size={12} />
                            {confStats.high} high · {confStats.med} medium · {confStats.low} low
                            {confStats.trocr > 0 && ` · ${confStats.trocr} via TrOCR`}
                          </span>
                        )}
                      </motion.div>
                    )}
                  </AnimatePresence>

                  {/* Highlighted text */}
                  <div className="extracted-text-box">
                    {renderHighlightedText(result.text, result.medicines, result.word_confidences)}
                  </div>
                  <div style={{ marginTop: '0.5rem', fontSize: '0.78rem', color: 'var(--text-secondary)' }}>
                    Blue = medicine entity · Yellow = medium OCR confidence · Red = low OCR confidence (hover for details)
                  </div>
                </div>

                {/* NLP card */}
                {nlpData && (
                  <div className="card">
                    <div className="card-title">
                      <GitCommit size={20} color="var(--accent-color)" /> Natural Language Context
                    </div>

                    <div className="list-block">
                      <div className="list-title">Posology (Dosages &amp; Frequencies)</div>
                      <div className="pills-container">
                        {nlpData.dosages_and_frequencies?.length > 0
                          ? nlpData.dosages_and_frequencies.map((d, i) =>
                              <span key={i} className="status-pill neutral">{d}</span>)
                          : <span style={{ fontSize: '0.85rem', color: '#94a3b8' }}>No implicit dosages mapped</span>}
                      </div>
                    </div>

                    <div className="list-block">
                      <div className="list-title">Temporal Constraints &amp; Directives</div>
                      <div className="pills-container" style={{ flexDirection: 'column', alignItems: 'flex-start' }}>
                        {nlpData.instructions_and_context?.length > 0
                          ? nlpData.instructions_and_context.map((c, i) =>
                              <div key={i} className="instruction-pill">{c}</div>)
                          : <span style={{ fontSize: '0.85rem', color: '#94a3b8' }}>None Detected</span>}
                      </div>
                    </div>
                  </div>
                )}
              </div>

              {/* ── Right column: FDA profiles ───────────────────────────────── */}
              <div className="grid-column">
                <div className="card">
                  <div className="card-title">
                    <ShieldCheck size={20} color="var(--safe-color)" /> FDA Intelligence Screening
                  </div>

                  {fdaProfiles.length > 0 ? (
                    fdaProfiles.map((profile, i) => {
                      const isSafe    = profile.status === 'safe';
                      const isUnknown = profile.status === 'unknown';
                      const altRecord = result.alternatives?.find(
                        alt => alt.original.toLowerCase() === profile.drug_name.toLowerCase()
                      );

                      return (
                        <motion.div
                          key={i}
                          className={`drug-profile-card ${isSafe ? 'border-safe' : isUnknown ? 'border-unknown' : 'border-restricted'}`}
                          initial={{ opacity: 0, y: 10 }}
                          animate={{ opacity: 1, y: 0 }}
                          transition={{ delay: i * 0.08 }}
                        >
                          <div className="profile-header">
                            <span className="profile-name">{profile.drug_name}</span>
                            <span className={`status-pill ${isSafe ? 'safe' : isUnknown ? 'unknown' : 'restricted'}`}>
                              {isSafe    ? <ShieldCheck size={16} /> : <ShieldAlert size={16} />}
                              {profile.status.toUpperCase()}
                            </span>
                          </div>

                          <div className="list-block">
                            <div className="list-title">Reported Biological Side Effects</div>
                            <ul className="clean-list">
                              {profile.side_effects.map((se, j) => <li key={j}>{se}</li>)}
                            </ul>
                          </div>

                          {profile.warnings?.length > 0 && (
                            <div className="list-block">
                              <div className="list-title" style={{ color: isSafe ? '#475569' : 'var(--restricted-color)' }}>
                                {isSafe ? 'Precautions' : 'Clinical Boxed Warnings'}
                              </div>
                              <ul className="clean-list" style={{ color: isSafe ? '#334155' : '#991b1b' }}>
                                {profile.warnings.map((w, j) => <li key={j}>{w}</li>)}
                              </ul>
                            </div>
                          )}

                          {altRecord && (
                            <div className="alternative-block">
                              <div className="alternative-title">
                                <CheckCircle size={16} /> System Pivot Recommended
                              </div>
                              <div style={{ marginBottom: '0.4rem', fontSize: '0.9rem', color: '#1e293b' }}>
                                <strong>Alternative Therapeutics:</strong> {altRecord.alternative.join(', ')}
                              </div>
                              <div style={{ fontSize: '0.85rem', color: '#065f46', fontStyle: 'italic' }}>
                                Analytic Pivot Reasoning: "{altRecord.reason}"
                              </div>
                            </div>
                          )}
                        </motion.div>
                      );
                    })
                  ) : (
                    <p style={{ color: 'var(--text-secondary)', padding: '1rem 0' }}>
                      No pharmacology data could be cross-indexed in the FDA registry for the extracted entities.
                    </p>
                  )}
                </div>
              </div>

            </div>
          </div>
        )}
      </motion.main>
    </div>
  );
}

export default App;
