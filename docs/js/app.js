/**
 * VeriText Forensics Lab - UI Application Controller
 * ===================================================
 * Manages real-time interactions, radar gauge animations,
 * token-level attribution heatmap, forensic linguistics, and sample loader.
 */

document.addEventListener('DOMContentLoaded', async () => {
  // DOM Elements
  const reviewInput = document.getElementById('reviewInput');
  const analyzeBtn = document.getElementById('analyzeBtn');
  const clearBtn = document.getElementById('clearBtn');
  const copyReportBtn = document.getElementById('copyReportBtn');
  const charCounter = document.getElementById('charCounter');
  const wordCounter = document.getElementById('wordCounter');
  const emptyState = document.getElementById('emptyState');
  const resultsContainer = document.getElementById('resultsContainer');

  // Gauge & Verdict Elements
  const verdictBanner = document.getElementById('verdictBanner');
  const verdictIcon = document.getElementById('verdictIcon');
  const verdictTitle = document.getElementById('verdictTitle');
  const verdictSubtitle = document.getElementById('verdictSubtitle');
  const confidenceScore = document.getElementById('confidenceScore');
  const genuineBar = document.getElementById('genuineBar');
  const fakeBar = document.getElementById('fakeBar');
  const genuinePctLabel = document.getElementById('genuinePctLabel');
  const fakePctLabel = document.getElementById('fakePctLabel');

  // Attribution & Diagnostics Elements
  const tokenHeatmap = document.getElementById('tokenHeatmap');
  const activeFeaturesList = document.getElementById('activeFeaturesList');
  const hyperboleBar = document.getElementById('hyperboleBar');
  const hyperboleVal = document.getElementById('hyperboleVal');
  const specificityBar = document.getElementById('specificityBar');
  const specificityVal = document.getElementById('specificityVal');
  const urgencyBar = document.getElementById('urgencyBar');
  const urgencyVal = document.getElementById('urgencyVal');
  const diversityBar = document.getElementById('diversityBar');
  const diversityVal = document.getElementById('diversityVal');

  // Architecture Modal
  const modalToggle = document.getElementById('modalToggle');
  const archModal = document.getElementById('archModal');
  const closeModalBtn = document.getElementById('closeModalBtn');
  const modalBackdrop = document.getElementById('modalBackdrop');
  const topFakeTermsList = document.getElementById('topFakeTermsList');
  const topGenuineTermsList = document.getElementById('topGenuineTermsList');

  // Sample Presets
  const samplePills = document.querySelectorAll('.sample-pill');

  // Initialize Detector
  const detector = new ReviewDetector();
  let modelMetadata = null;

  try {
    modelMetadata = await detector.loadModel('./data/model_weights.json');
    console.log('✅ VeriText ML Engine ready:', modelMetadata);
    populateModelModal(detector.modelData);
  } catch (err) {
    console.error('Failed to initialize model:', err);
    showNotification('Error loading ML model. Please check connection.', 'error');
  }

  // Pre-configured Test Samples
  const PRESET_SAMPLES = {
    sample1: {
      type: 'fake',
      title: 'Bot Hyperbole & Promotional',
      text: "This is absolutely the BEST product I have ever purchased in my entire life!!! Amazing quality, super fast delivery, exceeded ALL my expectations!!! 5 stars is not enough! Buy this NOW you will NOT regret it!!!"
    },
    sample2: {
      type: 'genuine',
      title: 'Verified Consumer Long-term Test',
      text: "I've been using this blender for about three months now. It handles frozen fruit smoothies well and the motor is quiet compared to my old one. The lid seal could be tighter — it leaked once during a high-speed blend. Overall happy with the purchase for the price."
    },
    sample3: {
      type: 'fake',
      title: 'Suspicious Incentivized Seller Review',
      text: "Item arrived very fast. It seems great and photo matches description. See how well it looks! Amazing seller, highly recommend to everyone for great discount!"
    },
    sample4: {
      type: 'genuine',
      title: 'Grounded Critical Purchase Feedback',
      text: "Bought this last week. The material feels thinner than advertised and the closure got stuck on day two. Shipped on time, but I wouldn't buy it again for this price."
    }
  };

  // Sample Click Handler
  samplePills.forEach(pill => {
    pill.addEventListener('click', () => {
      const sampleKey = pill.getAttribute('data-sample');
      if (PRESET_SAMPLES[sampleKey]) {
        reviewInput.value = PRESET_SAMPLES[sampleKey].text;
        updateCounters();
        runAnalysis();
        reviewInput.scrollIntoView({ behavior: 'smooth', block: 'center' });
      }
    });
  });

  // Textarea Counters & Debounced Live Check
  let debounceTimeout = null;
  reviewInput.addEventListener('input', () => {
    updateCounters();
    clearTimeout(debounceTimeout);
    if (reviewInput.value.trim().length > 15) {
      debounceTimeout = setTimeout(() => {
        runAnalysis(false); // live preview without scrolling
      }, 350);
    } else if (reviewInput.value.trim().length === 0) {
      resetResults();
    }
  });

  function updateCounters() {
    const text = reviewInput.value;
    charCounter.textContent = `${text.length} chars`;
    const words = (text.match(/\b\S+\b/g) || []).length;
    wordCounter.textContent = `${words} words`;
  }

  // Analyze Button Click
  analyzeBtn.addEventListener('click', () => {
    runAnalysis(true);
  });

  // Clear Button Click
  clearBtn.addEventListener('click', () => {
    reviewInput.value = '';
    updateCounters();
    resetResults();
    reviewInput.focus();
  });

  // Reset Results UI
  function resetResults() {
    resultsContainer.classList.add('hidden');
    emptyState.classList.remove('hidden');
  }

  // Main Analysis Runner
  function runAnalysis(scrollToResults = false) {
    const rawText = reviewInput.value.trim();
    if (!rawText) {
      showNotification('Please enter or paste a review to inspect.', 'info');
      return;
    }

    if (!detector.isLoaded) {
      showNotification('ML model is still loading...', 'info');
      return;
    }

    const result = detector.predict(rawText);
    if (!result) return;

    renderResults(result, rawText);

    if (scrollToResults && window.innerWidth < 992) {
      resultsContainer.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  }

  // Render Analysis Results
  function renderResults(res, rawText) {
    emptyState.classList.add('hidden');
    resultsContainer.classList.remove('hidden');

    const isFake = res.label === 1;

    // Verdict Banner & Styling
    verdictBanner.className = `verdict-banner ${isFake ? 'verdict-fake' : 'verdict-genuine'}`;
    verdictIcon.innerHTML = isFake
      ? `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path stroke-linecap="round" stroke-linejoin="round" d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z"/></svg>`
      : `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path stroke-linecap="round" stroke-linejoin="round" d="M9 12l2 2 4-4m5.618-4.016A11.955 11.955 0 0112 2.944a11.955 11.955 0 01-8.618 3.04A12.02 12.02 0 003 9c0 5.591 3.824 10.29 9 11.622 5.176-1.332 9-6.03 9-11.622 0-1.042-.133-2.052-.382-3.016z"/></svg>`;

    verdictTitle.textContent = isFake ? 'HIGH RISK: DECEPTIVE REVIEW' : 'VERIFIED AUTHENTIC REVIEW';
    verdictSubtitle.textContent = isFake
      ? 'NLP patterns indicate synthetic, incentivized, or manipulative language.'
      : 'Natural consumer patterns, grounded usage context, and balanced sentiment detected.';

    confidenceScore.textContent = `${res.confidence.toFixed(1)}%`;

    // Probability Dual Bars
    genuineBar.style.width = `${res.genuineProb.toFixed(1)}%`;
    fakeBar.style.width = `${res.fakeProb.toFixed(1)}%`;
    genuinePctLabel.textContent = `${res.genuineProb.toFixed(1)}%`;
    fakePctLabel.textContent = `${res.fakeProb.toFixed(1)}%`;

    // Render X-Ray Token Heatmap
    renderTokenHeatmap(rawText, res.activeFeatures);

    // Render Active Features Drawer
    renderActiveFeaturesList(res.activeFeatures);

    // Render Forensic Linguistics Matrix
    const ling = res.linguistics;
    hyperboleBar.style.width = `${ling.hyperboleScore}%`;
    hyperboleVal.textContent = `${ling.hyperboleScore}%`;

    specificityBar.style.width = `${ling.specificityScore}%`;
    specificityVal.textContent = `${ling.specificityScore}%`;

    urgencyBar.style.width = `${ling.urgencyScore}%`;
    urgencyVal.textContent = `${ling.urgencyScore}%`;

    diversityBar.style.width = `${ling.lexicalDiversity}%`;
    diversityVal.textContent = `${ling.lexicalDiversity}%`;
  }

  // Token Heatmap Renderer with Interactive Popovers
  function renderTokenHeatmap(rawText, activeFeatures) {
    tokenHeatmap.innerHTML = '';

    // Create lookup table for active feature terms
    const termMap = new Map();
    activeFeatures.forEach(f => {
      termMap.set(f.term.toLowerCase(), f);
    });

    // Tokenize text preserving punctuation and spacing
    const tokens = rawText.split(/(\s+|[.,!?;:()"])/);

    tokens.forEach(tok => {
      if (!tok) return;
      const cleanTok = tok.toLowerCase().replace(/[^a-z0-9'-]/g, '');

      if (termMap.has(cleanTok)) {
        const feat = termMap.get(cleanTok);
        const span = document.createElement('span');
        const isThreat = feat.contribution > 0;
        span.className = `token-badge ${isThreat ? 'token-fake' : 'token-genuine'}`;
        span.textContent = tok;

        // Tooltip data
        span.setAttribute('data-tooltip', `${feat.term} | Impact: ${isThreat ? '+' : ''}${feat.contribution.toFixed(3)} | W: ${feat.weight.toFixed(2)}`);
        tokenHeatmap.appendChild(span);
      } else {
        const textNode = document.createTextNode(tok);
        tokenHeatmap.appendChild(textNode);
      }
    });
  }

  // Active Model Features List
  function renderActiveFeaturesList(features) {
    activeFeaturesList.innerHTML = '';

    if (features.length === 0) {
      activeFeaturesList.innerHTML = '<div class="text-muted small py-2">No distinctive vocabulary features recognized.</div>';
      return;
    }

    const displayFeatures = features.slice(0, 8);
    displayFeatures.forEach(f => {
      const isThreat = f.contribution > 0;
      const row = document.createElement('div');
      row.className = 'feature-row';
      row.innerHTML = `
        <div class="feature-term">
          <span class="feature-indicator ${isThreat ? 'indicator-fake' : 'indicator-genuine'}"></span>
          <code>${escapeHtml(f.term)}</code>
        </div>
        <div class="feature-meta">
          <span class="feature-val ${isThreat ? 'text-coral' : 'text-mint'}">
            ${isThreat ? '+' : ''}${f.contribution.toFixed(3)}
          </span>
          <span class="badge-weight">W: ${f.weight.toFixed(2)}</span>
        </div>
      `;
      activeFeaturesList.appendChild(row);
    });
  }

  // Populate Architecture Modal
  function populateModelModal(data) {
    if (!data || !data.top_features) return;

    // Top Fake Features
    topFakeTermsList.innerHTML = '';
    data.top_features.fake.slice(0, 15).forEach((item, idx) => {
      const tr = document.createElement('tr');
      tr.innerHTML = `
        <td class="text-muted">${idx + 1}</td>
        <td><code>${escapeHtml(item.term)}</code></td>
        <td class="text-coral font-bold">+${item.weight.toFixed(3)}</td>
        <td class="text-muted font-mono">${item.idf.toFixed(2)}</td>
      `;
      topFakeTermsList.appendChild(tr);
    });

    // Top Genuine Features
    topGenuineTermsList.innerHTML = '';
    data.top_features.genuine.slice(0, 15).forEach((item, idx) => {
      const tr = document.createElement('tr');
      tr.innerHTML = `
        <td class="text-muted">${idx + 1}</td>
        <td><code>${escapeHtml(item.term)}</code></td>
        <td class="text-mint font-bold">${item.weight.toFixed(3)}</td>
        <td class="text-muted font-mono">${item.idf.toFixed(2)}</td>
      `;
      topGenuineTermsList.appendChild(tr);
    });
  }

  // Modal Open/Close Controls
  modalToggle.addEventListener('click', () => {
    archModal.classList.remove('hidden');
  });

  closeModalBtn.addEventListener('click', () => {
    archModal.classList.add('hidden');
  });

  modalBackdrop.addEventListener('click', () => {
    archModal.classList.add('hidden');
  });

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && !archModal.classList.contains('hidden')) {
      archModal.classList.add('hidden');
    }
  });

  // Copy Forensic Report
  copyReportBtn.addEventListener('click', () => {
    const rawText = reviewInput.value.trim();
    if (!rawText) return;

    const res = detector.predict(rawText);
    if (!res) return;

    const report = `[VeriText Review Audit Report]
Verdict: ${res.verdict} (${res.verdictText})
Confidence: ${res.confidence.toFixed(1)}%
Genuine Probability: ${res.genuineProb.toFixed(1)}%
Deceptive Probability: ${res.fakeProb.toFixed(1)}%

Forensic Signals:
- Superlative/Hyperbole: ${res.linguistics.hyperboleScore}%
- Concrete Specificity: ${res.linguistics.specificityScore}%
- Urgency Density: ${res.linguistics.urgencyScore}%
- Lexical Diversity: ${res.linguistics.lexicalDiversity}%

Sample: "${rawText.slice(0, 100)}..."
Audited locally via VeriText In-Browser ML Engine.`;

    navigator.clipboard.writeText(report).then(() => {
      showNotification('Forensic report copied to clipboard!', 'success');
    }).catch(() => {
      showNotification('Could not copy report.', 'error');
    });
  });

  // Custom Notification Toast
  function showNotification(msg, type = 'info') {
    const toast = document.createElement('div');
    toast.className = `toast toast-${type}`;
    toast.textContent = msg;
    document.body.appendChild(toast);

    setTimeout(() => {
      toast.classList.add('toast-show');
    }, 10);

    setTimeout(() => {
      toast.classList.remove('toast-show');
      setTimeout(() => toast.remove(), 300);
    }, 2800);
  }

  function escapeHtml(str) {
    return str.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }

  // Load Initial Sample by default so user sees instant live forensic audit
  if (!reviewInput.value.trim()) {
    reviewInput.value = PRESET_SAMPLES.sample1.text;
    updateCounters();
    runAnalysis();
  }
});
