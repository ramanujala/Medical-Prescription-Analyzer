import React, { useState } from 'react';
import axios from 'axios';
import {
  UploadCloud, FileText, CheckCircle, AlertTriangle,
  ShieldCheck, ShieldAlert, Activity, GitCommit,
  Search, BriefcaseMedical, Eye, Zap, Info
} from 'lucide-react';
import { motion, AnimatePresence } from 'framer-motion';

const HIGH_CONF  = 0.75;
const MED_CONF   = 0.55;

function App() {
  const [file, setFile]           = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [loading, setLoading]     = useState(false);
  const [result, setResult]       = useState(null);
  const [error, setError]         = useState(null);
  const [dragActive, setDragActive] = useState(false);
  const [showLegend, setShowLegend] = useState(false);
  const [zoomImage, setZoomImage]   = useState(false);

  const setupFile = (selectedFile) => {
    setFile(selectedFile);
    setPreviewUrl(URL.createObjectURL(selectedFile));
    setResult(null);
    setError(null);
    setZoomImage(false);
  };

  const handleFileChange = (e) => {
    if (e.target.files?.[0]) setupFile(e.target.files[0]);
  };

  const handleDrop = (e) => {
    e.preventDefault(); e.stopPropagation();
    setDragActive(false);
    if (e.dataTransfer.files?.[0]) setupFile(e.dataTransfer.files[0]);
  };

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
      setTimeout(() => {
        document.getElementById('analytics-root')?.scrollIntoView({ behavior: 'smooth' });
      }, 100);
    } catch (err) {
      setError(err.response?.data?.detail || 'An error occurred during analysis.');
    } finally {
      setLoading(false);
    }
  };

  const scrollToProfile = (medName) => {
    const id = `profile-${medName.toLowerCase().replace(/\s+/g, '-')}`;
    const element = document.getElementById(id);
    if (element) {
      element.scrollIntoView({ behavior: 'smooth', block: 'center' });
      element.classList.add('flash-highlight');
      setTimeout(() => element.classList.remove('flash-highlight'), 2000);
    }
  };

  const findVisualCrop = (medName) => {
    const clean = medName.toLowerCase().replace(/[.,/#!$%^&*;:{}=\-_`~()]/g, '').trim();
    const match = result.word_confidences?.find(w => 
      w.word.toLowerCase().replace(/[.,/#!$%^&*;:{}=\-_`~()]/g, '').trim() === clean
    );
    return match?.visual_crop ? `data:image/jpeg;base64,${match.visual_crop}` : null;
  };

  const renderHighlightedText = (text, medicines, wordConfidences) => {
    if (!text) return null;
    const medicineSet = new Set((medicines || []).map(m => m.toLowerCase()));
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
      let conf = null;
      if (confQueue[clean]?.length > 0) {
        const item = confQueue[clean].shift();
        conf = item.confidence;
      }
      let cls = '';
      if (isMed) cls = 'highlight-med';
      else if (conf !== null && conf < MED_CONF) cls = 'highlight-low-conf';
      else if (conf !== null && conf < HIGH_CONF) cls = 'highlight-med-conf';

      return cls ? (
        <span key={idx} className={cls} onClick={() => isMed && scrollToProfile(clean)}>
          {token}
        </span>
      ) : <span key={idx}>{token}</span>;
    });
  };

  const getConfidenceStats = (wordConfidences) => {
    if (!wordConfidences?.length) return null;
    const total = wordConfidences.length;
    const avgConf = (wordConfidences.reduce((s, w) => s + w.confidence, 0) / total * 100).toFixed(1);
    return { avgConf };
  };

  const fdaProfiles = result?.analysis?.filter(a => a.type === 'fda_clearance') || [];
  const confStats = getConfidenceStats(result?.word_confidences);
  const totalDrugs = result?.medicines?.length || 0;
  const restrictedDrugs = fdaProfiles.filter(p => p.status === 'restricted').length;
  const riskStatus = restrictedDrugs > 0 ? 'HIGH RISK' : 'STANDARD';
  const ocrQuality = confStats ? (confStats.avgConf >= 74 ? 'GOOD' : confStats.avgConf >= 55 ? 'FAIR' : 'POOR') : '—';
  const ocrQualityColor = ocrQuality === 'GOOD' ? '#10b981' : ocrQuality === 'FAIR' ? '#f59e0b' : '#ef4444';

  return (
    <div className="app-container">
      <header>
        <motion.div initial={{ y: -20, opacity: 0 }} animate={{ y: 0, opacity: 1 }}>
          <h1><BriefcaseMedical size={32} color="var(--accent-color)" /> AI Prescription Analyzer</h1>
          <p className="subtitle">OCR + NLP Intelligence Suite for Medical Records</p>
        </motion.div>
      </header>

      <AnimatePresence>
        {zoomImage && (
          <motion.div className="modal-overlay" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} onClick={() => setZoomImage(false)}>
            <motion.div className="modal-content" initial={{ scale: 0.9 }} animate={{ scale: 1 }} exit={{ scale: 0.9 }}>
              <img src={zoomImage === true ? previewUrl : zoomImage} alt="Zoomed" />
              <div className="modal-hint">Click anywhere to close</div>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>

      <motion.main initial={{ opacity: 0 }} animate={{ opacity: 1 }}>
        {!result ? (
          <div className="card main-card">
            <div className={`upload-area ${dragActive ? 'drag-active' : ''}`} onDragOver={(e) => { e.preventDefault(); setDragActive(true); }} onDragLeave={() => setDragActive(false)} onDrop={handleDrop} onClick={() => document.getElementById('file-upload').click()}>
              <UploadCloud size={64} className="upload-icon" />
              <p className="upload-text">Upload Prescription</p>
              <p className="upload-hint">Drag & Drop or Click to Browse</p>
              <input id="file-upload" type="file" accept="image/*" onChange={handleFileChange} />
            </div>
            {previewUrl && (
              <div className="preview-section">
                <div className="preview-container">
                  <img src={previewUrl} alt="Preview" className="img-preview-fixed" />
                  <button className="preview-zoom-btn" onClick={() => setZoomImage(true)}><Search size={18}/></button>
                </div>
                <button className="btn btn-primary-xl" onClick={analyzePrescription} disabled={loading}>
                  {loading ? <><span className="loader"/> Analyzing...</> : <><Activity size={20}/> Start Analysis</>}
                </button>
              </div>
            )}
            {error && <div className="error-box"><AlertTriangle size={20}/> {error}</div>}
          </div>
        ) : (
          <div className="results-section" id="analytics-root">
            <div className="analytics-banner">
              <div className="stat-block"><span className="stat-label">Findings</span><span className="stat-value">{totalDrugs} Medicines</span></div>
              <div className="stat-block"><span className="stat-label">Safety</span><span className="stat-value" style={{color: restrictedDrugs > 0 ? '#ef4444' : '#10b981'}}>{riskStatus}</span></div>
              {confStats && <div className="stat-block"><span className="stat-label">OCR Accuracy</span><span className="stat-value" style={{color: ocrQualityColor}}>{confStats.avgConf}%</span></div>}
              <button className="btn btn-outline" onClick={() => { setResult(null); setFile(null); setPreviewUrl(null); }}>New Upload</button>
            </div>

            <div className="results-grid">
              <div className="grid-column">
                <div className="card sticky-ocr">
                  <div className="card-title"><Search size={20} color="var(--accent-color)"/> Extraction Verification</div>
                  <div className="preview-container mini">
                    <img src={previewUrl} alt="Doc" className="img-preview clickable" onClick={() => setZoomImage(true)}/>
                    <div className="zoom-hint">Click to enlarge full page</div>
                  </div>
                  <div className="extraction-header">
                    <div className="list-title">Transcribed Text</div>
                    <button className="legend-toggle" onClick={() => setShowLegend(!showLegend)}><Eye size={14}/> Legend</button>
                  </div>
                  {showLegend && (
                    <div className="conf-legend">
                      <span className="legend-item"><span className="legend-dot blue"/> Med (Interactive)</span>
                      <span className="legend-item"><span className="legend-dot yellow"/> Med Conf</span>
                      <span className="legend-item"><span className="legend-dot red"/> Low Conf</span>
                    </div>
                  )}
                  <div className="extracted-text-box premium">{renderHighlightedText(result.cleaned_text || result.text, result.medicines, result.word_confidences)}</div>
                  <p className="text-hint">Tip: Click blue medicines to jump to pharmacology data.</p>
                </div>
              </div>

              <div className="grid-column">
                <div className="card">
                  <div className="card-title"><ShieldCheck size={20} color="var(--safe-color)"/> Clinical Explanations & Suggestions</div>
                  {fdaProfiles.length > 0 ? fdaProfiles.map((profile, i) => {
                    const visualCrop = findVisualCrop(profile.drug_name);
                    return (
                      <div key={i} id={`profile-${profile.drug_name.toLowerCase().replace(/\s+/g, '-')}`} className="drug-profile-card profile-entry">
                        {visualCrop && (
                          <div className="visual-proof-container">
                            <span className="proof-label">Word Source (Handwriting):</span>
                            <img src={visualCrop} alt="Proof" className="visual-proof-img" onClick={() => setZoomImage(visualCrop)} />
                          </div>
                        )}
                        <div className="profile-header">
                          <span className="profile-name">{profile.drug_name}</span>
                          <span className={`status-pill ${profile.status}`}>{profile.status.toUpperCase()}</span>
                        </div>
                        
                        <div className="info-box-compact">
                          <Info size={14} color="var(--accent-color)"/>
                          <p><strong>Primary Use:</strong> {profile.uses || 'Not specified'}</p>
                        </div>

                        <div className="list-title small">Side Effects</div>
                        <ul className="profile-list">{profile.side_effects.map((se, j) => <li key={j}>{se}</li>)}</ul>
                        
                        <div className="list-title small" style={{marginTop:'1.2rem'}}>Doctor's Suggestion / Precaution</div>
                        <div className={`suggestion-card ${profile.status === 'restricted' ? 'urgent' : ''}`}>
                          <Zap size={16} />
                          <p>{profile.suggestion || 'Follow prescribed timing.'}</p>
                        </div>

                        <div className="list-title small" style={{marginTop:'1.2rem'}}>Critical Warning</div>
                        <p className={`warning-text ${profile.status === 'restricted' ? 'urgent' : ''}`}>{profile.warnings?.[0] || 'No major issues.'}</p>
                      </div>
                    );
                  }) : <div className="empty-state">No matching profiles found.</div>}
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
