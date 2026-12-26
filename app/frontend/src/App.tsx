import { lazy, Suspense, useEffect, useState } from 'react'
import type { FormEvent } from 'react'
import { BrowserRouter, NavLink, Route, Routes, useLocation, useNavigate } from 'react-router-dom'
import { motion } from 'framer-motion'
import {
  BarChart3, BrainCircuit, Building2, ChevronRight, CircleHelp, Compass,
  Map, Menu, Sparkles, X,
} from 'lucide-react'
const AnalyticsCharts = lazy(() => import('./components/AnalyticsCharts'))
const AnalyticsMap = lazy(() => import('./components/AnalyticsMap'))

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, '') || ''

async function getJson<T>(path: string): Promise<T> {
  const response = await fetch(`${API_BASE}/api${path}`)
  if (!response.ok) throw new Error(`Request failed: ${response.status}`)
  return response.json()
}

function Shell() {
  const [open, setOpen] = useState(false)
  const [backendStatus, setBackendStatus] = useState<'checking' | 'online' | 'offline'>('checking')
  const location = useLocation()
  useEffect(() => {
    window.scrollTo({ top: 0, behavior: 'auto' })
  }, [location.pathname])
  useEffect(() => {
    const controller = new AbortController()
    fetch(`${API_BASE}/api/health`, { signal: controller.signal })
      .then(response => { if (response.ok) setBackendStatus('online'); else setBackendStatus('offline') })
      .catch(() => setBackendStatus('offline'))
    return () => controller.abort()
  }, [])
  const links = [
    ['/', 'Home'], ['/predict', 'Complaint Prediction'], ['/analytics', 'City Analytics'],
    ['/models', 'Model Performance'], ['/insights', 'Prediction Insights'], ['/about', 'About'],
  ]
  return (
    <div className="app-shell">
      {backendStatus === 'checking' && <div className="backend-banner">Connecting to the CivicEcho backend… Cold starts may take a moment.</div>}
      {backendStatus === 'offline' && <div className="backend-banner backend-offline">The CivicEcho backend is unavailable. Check its status or try again; local and remote API configuration may need updating.</div>}
      <header className="topbar">
        <NavLink to="/" className="brand" aria-label="CivicEcho home" onClick={() => setOpen(false)}>
          <span className="brand-mark"><Building2 size={21} /></span>
          <span>CivicEcho</span>
        </NavLink>
        <nav className={open ? 'nav open' : 'nav'} aria-label="Main navigation">
          {links.map(([to, label]) => (
            <NavLink key={to} to={to} onClick={() => setOpen(false)} className={({ isActive }) => isActive ? 'active' : ''}>
              {label}
            </NavLink>
          ))}
        </nav>
        <button className="menu-button" onClick={() => setOpen(!open)} aria-label="Toggle navigation">
          {open ? <X /> : <Menu />}
        </button>
      </header>
      <main><Routes>
        <Route path="/" element={<Home />} />
        <Route path="/predict" element={<Predict />} />
        <Route path="/analytics" element={<Analytics />} />
        <Route path="/models" element={<Models />} />
        <Route path="/insights" element={<Insights />} />
        <Route path="/about" element={<About />} />
      </Routes></main>
      <footer>
        <div><div className="brand"><span className="brand-mark"><Building2 size={18} /></span>CivicEcho</div><p>Historical 311 intelligence for research and planning.</p></div>
        <div className="footer-links"><a href="https://github.com/sapnarathore0810/CivicEcho" target="_blank" rel="noreferrer">GitHub repository</a><a href="https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2020-to-Present/erm2-nwe9" target="_blank" rel="noreferrer">Official NYC dataset</a></div>
        <span>Historical 2023 demonstration • Stage 5.2</span>
      </footer>
    </div>
  )
}

function PageTitle({ eyebrow, title, text }: { eyebrow: string; title: string; text: string }) {
  return <div className="page-title"><span>{eyebrow}</span><h1>{title}</h1><p>{text}</p></div>
}

function Home() {
  const navigate = useNavigate()
  return (
    <div>
      <section className="hero">
        <motion.div initial={{ opacity: 0, y: 18 }} animate={{ opacity: 1, y: 0 }} className="hero-copy">
          <div className="eyebrow"><Sparkles size={15} /> Civic intelligence, responsibly</div>
          <h1>Understand the future of a <em>city complaint.</em></h1>
          <p>CivicEcho turns submission-time 311 information into transparent duration, delay, and recurrence estimates using frozen trained models.</p>
          <div className="hero-actions">
            <button className="primary" onClick={() => navigate('/predict')}>Explore predictions <ChevronRight size={17} /></button>
            <button className="secondary" onClick={() => navigate('/analytics')}>View city analytics</button>
          </div>
        </motion.div>
        <motion.div initial={{ opacity: 0, scale: .96 }} animate={{ opacity: 1, scale: 1 }} className="hero-visual" aria-hidden="true">
          <div className="orbit orbit-one" /><div className="orbit orbit-two" />
          <div className="city-card">
            <div className="city-card-top"><span>HISTORICAL INTELLIGENCE PREVIEW</span><span className="status-dot" /></div>
            <svg className="civic-illustration" viewBox="0 0 360 250" role="img" aria-label="Original illustration of a civic district">
              <rect x="0" y="0" width="360" height="250" rx="18" fill="#eef2ff"/>
              <path d="M0 196 Q90 170 180 196 T360 190 V250 H0Z" fill="#dbeafe"/>
              <path d="M35 78h55v118H35zM112 112h62v84h-62zM198 58h69v138h-69zM290 105h42v91h-42z" fill="#fff" stroke="#94a3b8" strokeWidth="2"/>
              <path d="M42 92h40M42 110h40M42 128h40M119 128h48M119 146h48M208 78h49M208 98h49M208 118h49" stroke="#bfdbfe" strokeWidth="5"/>
              <path d="M76 196v-54M76 142l-12 8M76 142l12 8M292 196v-73M292 123l-12 8M292 123l12 8" stroke="#334155" strokeWidth="3" fill="none"/>
              <circle cx="76" cy="139" r="7" fill="#fef3c7" stroke="#d97706"/><circle cx="292" cy="120" r="7" fill="#fef3c7" stroke="#d97706"/>
              <path d="M52 223q55-32 110 0t110 0" stroke="#c4b5fd" strokeWidth="4" fill="none" strokeDasharray="8 8"/>
              <circle cx="151" cy="53" r="12" fill="#fecaca"/><path d="M151 65v28" stroke="#64748b" strokeWidth="3"/><circle cx="151" cy="53" r="5" fill="#ef4444"/>
            </svg>
            <div className="city-card-bottom"><div><strong>3</strong><span>prediction systems</span></div><BrainCircuit /></div>
          </div>
        </motion.div>
      </section>
      <section className="trust-strip">
        <div><strong>70,333</strong><span>official records</span></div>
        <div><strong>2023</strong><span>historical snapshot</span></div>
        <div><strong>3</strong><span>frozen prediction systems</span></div>
        <div><strong>2</strong><span>supported categories</span></div>
      </section>
      <section className="section">
        <div className="section-heading"><div><span className="kicker">ONE PUBLIC SERVICE WORKSPACE</span><h2>From report to insight</h2></div><p>Explore historical patterns and generate model-backed estimates for the supported 311 complaint categories.</p></div>
        <div className="feature-grid">
          {[
            [Compass, 'Complaint Prediction', 'Submit a scenario and receive duration, delay risk, recurrence risk, intervals and explanations.', '/predict'],
            [Map, 'City Analytics', 'Explore aggregate complaint, borough, monthly and geographic patterns.', '/analytics'],
            [BarChart3, 'Model Performance', 'Inspect frozen test results and understand their limitations.', '/models'],
          ].map(([Icon, title, text, to]: any) => (
            <button className="feature-card" key={title} onClick={() => navigate(to)}>
              <span className="feature-icon"><Icon /></span><h3>{title}</h3><p>{text}</p><span className="text-link">Explore <ChevronRight size={15} /></span>
            </button>
          ))}
        </div>
      </section>
      <section className="section workflow-section"><span className="kicker">HOW CIVICECHO WORKS</span><h2>From submission details to transparent estimates</h2><div className="workflow"><div><b>1</b><strong>Describe a report</strong><p>Choose supported complaint and location fields.</p></div><ChevronRight/><div><b>2</b><strong>Process features</strong><p>Submission-time and strictly past historical features are assembled.</p></div><ChevronRight/><div><b>3</b><strong>Inspect outputs</strong><p>Duration, delay, recurrence and explanations are shown separately.</p></div></div></section>
      <section className="section bento"><div className="bento-main"><span className="kicker">HISTORICAL DATA</span><h2>70,333 official NYC 311 records</h2><p>January–September 2023, focused on Water System and Street Light Condition reports across NYC boroughs.</p></div><div><span>3</span><p>frozen prediction systems</p></div><div><span>2</span><p>supported complaint categories</p></div><div className="responsible"><h3>Responsible use</h3><p>Historical demonstration only. Recurrence is repeated-reporting proxy, not proof of unresolved physical conditions.</p></div></section>
      <section className="section final-cta"><h2>Explore CivicEcho</h2><p>Use aggregate historical patterns or generate a model-backed scenario.</p><div><button className="primary" onClick={()=>navigate('/predict')}>Start a prediction</button><button className="secondary" onClick={()=>navigate('/analytics')}>Open city analytics</button></div></section>
    </div>
  )
}

type Prediction = {
  resolution_duration_hours: number
  prediction_interval_80_hours: number[]
  prediction_interval_90_hours: number[]
  delay_probability: number
  recurrence_probability: number
  delay_classification: number
  recurrence_classification: number
  delay_threshold: number
  recurrence_threshold: number
  model_version: string
  local_feature_contributions: Record<string, any[]>
  historical_coverage: any
  limitations: string[]
}

function Predict() {
  const example = { complaint_type: 'WATER SYSTEM', borough: 'QUEENS', created_date: '2023-10-01T12:00:00Z', agency: '', descriptor: '', latitude: '40.710', longitude: '-73.926' }
  const [form, setForm] = useState(example)
  const [result, setResult] = useState<Prediction | null>(() => {
    try { return JSON.parse(sessionStorage.getItem('civicecho.latestPrediction') || 'null') } catch { return null }
  })
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  async function submit(event: FormEvent) {
    event.preventDefault(); setLoading(true); setError('')
    const payload: any = { ...form }
    if (!payload.agency) delete payload.agency
    if (!payload.descriptor) delete payload.descriptor
    if (!payload.latitude) delete payload.latitude; else payload.latitude = Number(payload.latitude)
    if (!payload.longitude) delete payload.longitude; else payload.longitude = Number(payload.longitude)
    try {
      const prediction = await getJsonObject('/predict', payload)
      setResult(prediction)
      sessionStorage.setItem('civicecho.latestPrediction', JSON.stringify(prediction))
    } catch (e: any) { setError(e.message || 'Prediction failed') }
    finally { setLoading(false) }
  }
  async function getJsonObject(path: string, body: any) {
    const response = await fetch(`${API_BASE}/api${path}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
    const data = await response.json()
    if (!response.ok) throw new Error(data.detail || 'Prediction failed')
    return data
  }
  const set = (key: string, value: string) => setForm({ ...form, [key]: value })
  return (
    <div className="page">
      <PageTitle eyebrow="COMPLAINT PREDICTOR" title="Plan from a public report" text="Enter submission-time information. Estimates come from the frozen CivicEcho inference module." />
      <div className="predict-layout">
        <form className="panel form-panel" onSubmit={submit}>
          <h2>Complaint details</h2>
          <div className="form-actions"><button type="button" className="secondary" onClick={() => setForm(example)}>Load Example</button><button type="button" className="text-button" onClick={() => { setForm({ ...example, complaint_type: 'WATER SYSTEM', borough: 'QUEENS', created_date: '2023-10-01T12:00:00Z', agency: '', descriptor: '', latitude: '', longitude: '' }); setResult(null); sessionStorage.removeItem('civicecho.latestPrediction') }}>Reset</button></div>
          <label>Complaint category<select value={form.complaint_type} onChange={e => set('complaint_type', e.target.value)}><option>WATER SYSTEM</option><option>STREET LIGHT CONDITION</option></select><small>Only the two categories supported by frozen artifacts.</small></label>
          <label>Borough<select value={form.borough} onChange={e => set('borough', e.target.value)}>{['BRONX','BROOKLYN','MANHATTAN','QUEENS','STATEN ISLAND'].map(x => <option key={x}>{x}</option>)}</select></label>
          <label>As-of date & time<input type="datetime-local" value={form.created_date.replace('Z','')} onChange={e => set('created_date', e.target.value ? `${e.target.value}:00Z` : '')} /><small>Historical coverage ends 2023-09-30. Later dates use demonstration mode.</small></label>
          <div className="location-presets"><span>Location presets</span><button type="button" onClick={() => { set('latitude','40.712'); set('longitude','-74.006') }}>Lower Manhattan</button><button type="button" onClick={() => { set('latitude','40.728'); set('longitude','-73.794') }}>Queens</button></div>
          <div className="form-grid"><label>Latitude<input type="number" step="any" value={form.latitude} onChange={e => set('latitude', e.target.value)} /></label><label>Longitude<input type="number" step="any" value={form.longitude} onChange={e => set('longitude', e.target.value)} /></label></div>
          <label>Agency (optional)<input value={form.agency} onChange={e => set('agency', e.target.value)} /></label>
          <label>Descriptor (optional)<input value={form.descriptor} onChange={e => set('descriptor', e.target.value)} /></label>
          <button className="primary full" disabled={loading}>{loading ? 'Running model…' : 'Generate prediction'}<ChevronRight size={17} /></button>
          {error && <div className="error">{error}</div>}
        </form>
        <div className="results-column">
          {!result ? <div className="panel empty-result"><BrainCircuit /><h2>Ready for a scenario</h2><p>Your model-backed estimates will appear here.</p></div> : (
            <>
              <div className="mode-banner"><span>{result.historical_coverage?.mode === 'historical_demonstration' ? 'Historical demonstration' : 'Historical context'}</span><p>Feature history ends in 2023; current NYC patterns are unvalidated.</p></div>
              <div className="metric-grid">
                <Metric title="Estimated duration" value={`${result.resolution_duration_hours.toFixed(1)}h`} tone="blue" />
                <Metric title="Delay probability" value={`${(result.delay_probability * 100).toFixed(1)}%`} tone="lavender" />
                <Metric title="Recurrence probability" value={`${(result.recurrence_probability * 100).toFixed(1)}%`} tone="mint" />
              </div>
              <div className="panel">
                <h2>Prediction intervals</h2>
                {[80,90].map(level => {
                  const interval = level === 80 ? result.prediction_interval_80_hours : result.prediction_interval_90_hours
                  const low = interval?.[0] ?? 0, high = interval?.[1] ?? 0
                  const scaleMax = Math.max(high * 1.15, result.resolution_duration_hours * 1.15, 1)
                  const point = Math.min(result.resolution_duration_hours, scaleMax)
                  return <div className="numeric-interval" key={level}><div className="interval-row"><span>{level}% nominal interval</span><strong>{low.toFixed(1)} – {high.toFixed(1)} h</strong></div><div className="interval-track"><i style={{ left: `${low / scaleMax * 100}%`, width: `${Math.max(0,(high-low)/scaleMax*100)}%` }} /><b style={{ left: `${point/scaleMax*100}%` }}>Point</b></div></div>
                })}
                <p className="microcopy">Test coverage was 61.06% for nominal 80% and 72.12% for nominal 90%; these intervals are not guarantees.</p>
              </div>
              <div className="panel model-origin"><h2>Independent model outputs</h2><p>The duration estimate and classification probabilities come from independently trained systems. A 2.8-hour estimate and an 82.5% delay risk can coexist because the duration model and calibrated delay classifier optimize different targets; the project delay rule is approximately 6.4833 hours.</p><p>Delay threshold: <strong>{result.delay_threshold ?? 0.26}</strong>. Recurrence threshold: <strong>{result.recurrence_threshold ?? 0.39}</strong>. Model version: <strong>{result.model_version || 'Unavailable'}</strong>.</p></div>
              <div className="panel">
                <h2>Model explanations</h2>
                {Object.entries(result.local_feature_contributions || {}).map(([target, items]) => (
                  <details key={target}><summary>{target.replaceAll('_',' ')}</summary><div className="contribution-list">{(items as any[]).slice(0,5).map((item, i) => <div key={i}><span>{item.feature}</span><strong>{Number(item.prediction_change_after_reference_replacement).toFixed(3)}</strong></div>)}</div></details>
                ))}
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  )
}

function Metric({ title, value, tone }: { title: string; value: string; tone: string }) {
  return <div className={`metric-card ${tone}`}><span>{title}</span><strong>{value}</strong></div>
}

function Analytics() {
  const [data, setData] = useState<any>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [selectedCategory, setSelectedCategory] = useState('')
  const [borough, setBorough] = useState('')
  const [startMonth, setStartMonth] = useState('')
  const [endMonth, setEndMonth] = useState('')
  const load = async (filters?: {category?:string;borough?:string;start?:string;end?:string}) => {
    setLoading(true); setError('')
    const params = new URLSearchParams()
    if (filters?.category) params.set('category',filters.category)
    if (filters?.borough) params.set('borough',filters.borough)
    if (filters?.start) params.set('start_month',filters.start)
    if (filters?.end) params.set('end_month',filters.end)
    try { setData(await getJson<any>('/analytics' + (params.size ? `?${params}` : ''))) }
    catch (e: any) { setError(e.message || 'Analytics could not be loaded.') }
    finally { setLoading(false) }
  }
  useEffect(() => {
    let cancelled = false
    getJson<any>('/analytics')
      .then((value) => { if (!cancelled) { setData(value); setLoading(false) } })
      .catch((e: any) => { if (!cancelled) { setError(e.message || 'Analytics could not be loaded.'); setLoading(false) } })
    return () => { cancelled = true }
  }, [])
  const boroughRows = Array.isArray(data?.borough_counts)
    ? data.borough_counts.map((x: any) => ({ name: x.borough, count: Number(x.count) || 0 })).filter((x: any) => x.name)
    : []
  const categoryRows = Array.isArray(data?.complaint_category_counts)
    ? data.complaint_category_counts.map((x: any) => ({ name: x.complaint_type, count: Number(x.count) || 0 })).filter((x: any) => x.name)
    : []
  const monthly = Array.isArray(data?.monthly_complaint_trends)
    ? data.monthly_complaint_trends.map((x: any) => ({ name: x.month, count: Number(x.count) || 0 })).filter((x: any) => x.name)
    : []
  const cells = Array.isArray(data?.approximate_geographic_counts?.cells)
    ? data.approximate_geographic_counts.cells.filter((x: any) =>
        Number.isFinite(Number(x.latitude_cell)) && Number.isFinite(Number(x.longitude_cell)))
      .slice(0, 60)
    : []
  if (loading) return <div className="page"><PageTitle eyebrow="CITY ANALYTICS" title="A view across the city" text="Loading historical aggregates…" /><div className="chart-grid"><div className="panel skeleton" /><div className="panel skeleton" /></div></div>
  if (error) return <div className="page"><PageTitle eyebrow="CITY ANALYTICS" title="A view across the city" text="Historical aggregates could not be displayed." /><div className="panel error-state"><h2>Analytics unavailable</h2><p>{error}</p><button className="primary" onClick={()=>load()}>Retry</button></div></div>
  if (!data) return <div className="page"><div className="panel empty-result"><h2>No analytics available</h2><p>The historical aggregate artifacts returned no usable data.</p></div></div>
  return (
    <div className="page">
      <PageTitle eyebrow="CITY ANALYTICS" title="A view across the city" text="Aggregate patterns from the CivicEcho 2023 historical sample." />
      <div className="analytics-filters panel">
        <label>Category<select value={selectedCategory} onChange={e=>setSelectedCategory(e.target.value)}><option value="">All supported categories</option><option>WATER SYSTEM</option><option>STREET LIGHT CONDITION</option></select></label>
        <label>Borough<select value={borough} onChange={e=>setBorough(e.target.value)}><option value="">All boroughs</option>{['BRONX','BROOKLYN','MANHATTAN','QUEENS','STATEN ISLAND','UNSPECIFIED'].map(x=><option key={x}>{x}</option>)}</select></label>
        <label>Start month<input type="month" min="2023-01" max="2023-09" value={startMonth} onChange={e=>setStartMonth(e.target.value)} /></label>
        <label>End month<input type="month" min="2023-01" max="2023-09" value={endMonth} onChange={e=>setEndMonth(e.target.value)} /></label>
        <button className="primary" onClick={()=>load({category:selectedCategory,borough,start:startMonth,end:endMonth})}>Apply filters</button><button className="text-button" onClick={()=>{setSelectedCategory('');setBorough('');setStartMonth('');setEndMonth('');load()}}>Reset</button>
      </div>
      {(selectedCategory || borough) && <div className="notice"><strong>Aggregate filter note:</strong> category and borough distributions are source aggregates; cross-filter combinations are not inferred or fabricated. Date filters apply to monthly aggregate rows.</div>}
      <Suspense fallback={<div className="chart-grid"><div className="panel skeleton" /><div className="panel skeleton" /></div>}><div className="chart-grid"><AnalyticsCharts borough={boroughRows} monthly={monthly} category={categoryRows}/></div></Suspense>
      <div className="panel map-card"><h2>Approximate geographic request density</h2><p>Cells are rounded to 0.01 degrees and include only groups with at least five requests.</p>
        <Suspense fallback={<div className="panel skeleton"/>}><AnalyticsMap cells={cells}/></Suspense>
      </div>
    </div>
  )
}

function Models() {
  const [data, setData] = useState<any>(null)
  const [tab, setTab] = useState('Regression')
  useEffect(() => {
    let cancelled=false
    getJson<any>('/models').then(v=>{if(!cancelled)setData(v)}).catch(()=>{})
    return()=>{cancelled=true}
  }, [])
  const regressionRows = data?.stage4?.['regression_optimization_comparison.json'] || data?.comparison?.regression || []
  const delayRows = data?.stage4?.['delayed_classification_optimization.json'] || []
  const recurrenceRows = data?.stage4?.['recurrence_30d_classification_optimization.json'] || []
  const multiclassRows = data?.stage3?.['multiclass_model_comparison.json'] || []
  const tabs=['Regression','Delay Classification','Recurrence Classification','Multiclass Experiment','Final Test Evaluation']
  return (
    <div className="page">
      <PageTitle eyebrow="MODEL LABORATORY" title="Performance, with context" text="One-time frozen test results from Stage 4. These metrics are not targets for re-selection." />
      <div className="model-tabs">{tabs.map(x=><button className={tab===x?'active':''} key={x} onClick={()=>setTab(x)}>{x}</button>)}</div>
      {tab==='Regression' && <div className="panel"><h2>Stage 4 development validation comparison</h2><p>Validation and CV metrics are development results, not final test results.</p><ComparisonTable rows={regressionRows} columns={[['model_name','Model'],['validation_mae','Validation MAE'],['validation_rmse','Validation RMSE'],['validation_r2','Validation R²'],['training_time_seconds','Training s']]}/><div className="notice"><strong>Test warning:</strong> frozen test MAE was 503.895 hours versus 509.726 global-median baseline MAE.</div></div>}
      {tab==='Delay Classification' && <div className="panel"><h2>Stage 4 delay development search</h2><ComparisonTable rows={delayRows} columns={[['model_name','Model'],['cv_average_precision_mean','CV AP'],['validation_average_precision','Validation AP'],['validation_roc_auc','Validation ROC-AUC'],['validation_f1','Validation F1']]}/></div>}
      {tab==='Recurrence Classification' && <div className="panel"><h2>Stage 4 recurrence development search</h2><ComparisonTable rows={recurrenceRows} columns={[['model_name','Model'],['cv_average_precision_mean','CV AP'],['validation_average_precision','Validation AP'],['validation_roc_auc','Validation ROC-AUC'],['validation_f1','Validation F1']]}/></div>}
      {tab==='Multiclass Experiment' && <div className="panel"><h2>Stage 3 multiclass comparison</h2><ComparisonTable rows={multiclassRows} columns={[['model_name','Model'],['macro_f1','Macro F1'],['balanced_accuracy','Balanced accuracy'],['accuracy','Accuracy']]}/></div>}
      {tab==='Final Test Evaluation' && <div className="final-eval">
        <div className="model-grid">
          <div className="panel model-card"><span>Resolution duration</span><h2>Final test</h2><div className="model-stat">{data?.metrics?.resolution?.mae?.toFixed(3) ?? '503.895'}<small>MAE hours</small></div><p>Global median baseline MAE: {data?.metrics?.resolution?.global_median_baseline?.mae?.toFixed(3) ?? '509.726'}</p></div>
          <div className="panel model-card"><span>Delay</span><h2>Final test</h2><div className="model-stat">{data?.metrics?.classification?.delayed?.average_precision?.toFixed(4) ?? '0.8280'}<small>average precision, not accuracy</small></div><p>F1 {data?.metrics?.classification?.delayed?.f1?.toFixed(4) ?? '0.7955'}; dummy AP {data?.metrics?.classification?.delayed?.dummy_prior_baseline?.average_precision?.toFixed(4) ?? '0.6451'}.</p></div>
          <div className="panel model-card"><span>Recurrence</span><h2>Final test</h2><div className="model-stat">{data?.metrics?.classification?.recurrence_30d?.average_precision?.toFixed(4) ?? '0.5163'}<small>average precision, not accuracy</small></div><p>F1 {data?.metrics?.classification?.recurrence_30d?.f1?.toFixed(4) ?? '0.4144'}; dummy AP {data?.metrics?.classification?.recurrence_30d?.dummy_prior_baseline?.average_precision?.toFixed(4) ?? '0.4821'}.</p></div>
        </div>
        <Confusion title="Delay" matrix={data?.metrics?.classification?.delayed?.confusion_matrix}/><Confusion title="Recurrence" matrix={data?.metrics?.classification?.recurrence_30d?.confusion_matrix}/>
        <div className="panel"><h2>Frozen interval coverage</h2><p>Nominal 80% test coverage {((data?.metrics?.resolution?.prediction_intervals?.['80']?.coverage ?? .6106168)*100).toFixed(2)}%; nominal 90% coverage {((data?.metrics?.resolution?.prediction_intervals?.['90']?.coverage ?? .7212336)*100).toFixed(2)}%.</p></div>
      </div>}
      <details className="technical-details"><summary>Technical manifest details</summary><pre className="manifest">{JSON.stringify(data?.manifest || {},null,2)}</pre></details>
    </div>
  )
}

function ComparisonTable({rows,columns}:{rows:any[];columns:[string,string][]}) {
  if (!Array.isArray(rows) || !rows.length) return <p>Saved comparison rows are unavailable in the expected artifact.</p>
  return <div className="table-scroll"><table><thead><tr>{columns.map(([,label])=><th key={label}>{label}</th>)}</tr></thead><tbody>{rows.slice(0,15).map((row,i)=><tr key={i}>{columns.map(([key])=>{const value=row[key]; return <td key={key}>{typeof value==='number'?Number(value).toFixed(4):String(value??'—')}</td>})}</tr>)}</tbody></table></div>
}

function Confusion({title,matrix}:{title:string;matrix?:number[][]}) {
  if (!Array.isArray(matrix)) return null
  return <div className="panel confusion"><h2>{title} confusion matrix</h2><div><span /><b>Predicted 0</b><b>Predicted 1</b><b>Actual 0</b><strong>{matrix[0]?.[0]}</strong><strong>{matrix[0]?.[1]}</strong><b>Actual 1</b><strong>{matrix[1]?.[0]}</strong><strong>{matrix[1]?.[1]}</strong></div></div>
}

function Insights() {
  const [data, setData] = useState<any>(null)
  const [localPrediction] = useState<any>(() => {
    try { return JSON.parse(sessionStorage.getItem('civicecho.latestPrediction') || 'null') } catch { return null }
  })
  useEffect(() => { getJson<any>('/insights').then(setData).catch(() => {}) }, [])
  const importanceRows = (value: any) => {
    const source = value?.shap_global_mean_abs || value?.top_features || value?.feature_importance || {}
    if (Array.isArray(source)) return source.slice(0, 8)
    return Object.entries(source).map(([feature, importance]) => ({ feature, importance })).sort((a: any, b: any) => Number(b.importance) - Number(a.importance)).slice(0, 8)
  }
  const sections = data ? [
    ['Resolution duration', data.duration],
    ['Delay', data.delay],
    ['Recurrence', data.recurrence],
  ] : []
  return (
    <div className="page">
      <PageTitle eyebrow="PREDICTION INSIGHTS" title="What influenced a result?" text="Aggregated importance and local reference replacements are explanatory signals, not causal effects." />
      {!localPrediction && <div className="panel empty-result"><CircleHelp /><h2>No recent prediction</h2><p>Generate a valid complaint prediction to view local reference-replacement explanations.</p><NavLink className="primary" to="/predict">Go to Complaint Prediction</NavLink></div>}
      {localPrediction && <div className="panel local-explanations"><h2>Most recent local prediction</h2><p>Method: one-feature reference replacement. Changes are model-specific sensitivity values, not additive SHAP contributions or causal effects.</p>{Object.entries(localPrediction.local_feature_contributions || {}).map(([target, items]: [string, any]) => <details key={target}><summary>{target.replaceAll('_',' ')}</summary>{(items as any[]).slice(0,8).map((item,i)=><div className="local-bar" key={i}><span>{item.feature}</span><i style={{ width: `${Math.min(100, Math.abs(Number(item.prediction_change_after_reference_replacement)||0)*20)}%` }} /><strong>{Number(item.prediction_change_after_reference_replacement).toFixed(3)}</strong></div>)}</details>)}</div>}
      <div className="insight-grid">
        {sections.map(([title, value]: any) => (
          <div className="panel" key={title}><h2>{title}</h2>
            <div className="importance-bars">{importanceRows(value).map((x: any, i: number) => (
              <div key={i}><span>{typeof x === 'string' ? x : x.feature || x.name}</span><div><i style={{ width: `${importanceRows(value)[0] ? (Number(typeof x === 'object' ? x.importance : 1) / Math.max(...importanceRows(value).map((r:any)=>Number(typeof r==='object'?r.importance:1))) * 100) : 0}%` }} /></div><strong>{typeof x === 'object' ? Number(x.importance).toFixed(3) : ''}</strong></div>
            ))}</div>
            {!importanceRows(value).length && <p>Global importance is unavailable for this artifact.</p>}
          </div>
        ))}
      </div>
      <div className="notice"><CircleHelp /><div><strong>How to interpret</strong><p>Reference replacement changes describe model-specific sensitivity. They are neither additive contributions nor proof of causality.</p></div></div>
    </div>
  )
}

function About() {
  return (
    <div className="page">
      <PageTitle eyebrow="ABOUT CIVICECHO" title="A transparent civic ML project" text="CivicEcho studies official NYC 311 records for resolution duration, project-defined delay, and reported recurrence." />
      <section className="about-grid">
        <div className="panel about-card wide"><h2>Project introduction</h2><p>CivicEcho is a supervised-learning project built from a bounded NYC Open Data extract. It separates three independently trained prediction systems and makes their limitations visible.</p></div>
        <div className="panel about-card"><h2>Dataset</h2><p>70,333 records; Jan–Sep 2023; 15-column extract; Water System and Street Light Condition; all five boroughs.</p></div>
        <div className="panel about-card"><h2>Recurrence meaning</h2><p>A repeated-report proxy only. It is not evidence that the original condition persisted or was unresolved.</p></div>
      </section>
      <div className="panel architecture"><h2>Application architecture</h2><div className="architecture-flow"><span>React frontend</span><ChevronRight/><span>FastAPI backend</span><ChevronRight/><span>Feature processing</span><ChevronRight/><span>Frozen ML models</span><ChevronRight/><span>Predictions + explanations</span></div></div>
      <div className="panel workflow-diagram"><h2>Machine Learning workflow</h2><div>{['Data collection','Cleaning','EDA','Feature engineering','Regression','Classification','Optimization','Explainability','Website'].map((x,i)=><span key={x}><b>{i+1}</b>{x}</span>)}</div></div>
      <section className="stage-timeline"><h2>Five-stage project timeline</h2>{['Foundation and data preparation','Regression','Classification','Optimization and explainability','Application and deployment preparation'].map((x,i)=><div key={x}><b>{i+1}</b><span>{x}</span></div>)}</section>
      <section className="tech-grid"><div className="panel"><h2>Technology stack</h2><p>React · Vite · TypeScript · Tailwind · Recharts · Leaflet · FastAPI · Pydantic · Python · scikit-learn · Joblib</p></div><div className="panel"><h2>Developer</h2><strong>Sapna Rathore</strong><p>Artificial Intelligence and Data Science undergraduate.</p><a className="text-link" href="https://github.com/sapnarathore0810" target="_blank" rel="noreferrer">GitHub profile</a></div></section>
      <div className="notice"><CircleHelp/><div><strong>Responsible use</strong><p>Historical patterns are not validated for current NYC service performance. Outputs should not replace official NYC channels or guide individual service decisions.</p></div></div>
      <div className="about-links"><a className="text-link" href="https://github.com/sapnarathore0810/CivicEcho" target="_blank" rel="noreferrer">CivicEcho repository <ChevronRight size={15}/></a><a className="text-link" href="https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2020-to-Present/erm2-nwe9" target="_blank" rel="noreferrer">Official NYC Open Data source <ChevronRight size={15}/></a></div>
    </div>
  )
}

export default function App() {
  return <BrowserRouter><Shell /></BrowserRouter>
}
