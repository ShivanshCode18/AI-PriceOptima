import React, { useState, useEffect } from 'react';
import axios from 'axios';
import { 
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, AreaChart, Area,
  BarChart, Bar, Legend
} from 'recharts';
import { 
  TrendingUp, Activity, DollarSign, Package, Calendar, Sliders, BarChart3, 
  Sparkles, ShieldCheck, Info, Layers, Filter, RefreshCw
} from 'lucide-react';
import './index.css';

const API_BASE = 'http://localhost:8000';

const CustomTooltip = ({ active, payload, label }) => {
  if (active && payload && payload.length) {
    return (
      <div className="recharts-custom-tooltip">
        <p className="tooltip-date">{label}</p>
        {payload.map((entry, index) => (
          <div key={`item-${index}`} className="tooltip-item" style={{ color: entry.color }}>
            <span>{entry.name}:</span>
            <span style={{ fontWeight: 700 }}>
              {entry.name.includes("Revenue") ? `₹${entry.value.toLocaleString(undefined, {maximumFractionDigits: 0})}` : `₹${entry.value.toFixed(2)}`}
            </span>
          </div>
        ))}
      </div>
    );
  }
  return null;
};

function App() {
  const [activeTab, setActiveTab] = useState('monitoring');
  const [kpiData, setKpiData] = useState(null);
  const [mlMetadata, setMlMetadata] = useState(null);
  const [loadingKpi, setLoadingKpi] = useState(true);
  const [loadingMeta, setLoadingMeta] = useState(true);
  
  // Simulator State
  const [basePrice, setBasePrice] = useState(65.00);
  const [inventory, setInventory] = useState(150);
  const [dayOfWeek, setDayOfWeek] = useState(3);
  const [simEngine, setSimEngine] = useState('ml'); // 'ml' or 'rule'
  const [simResult, setSimResult] = useState(null);
  const [simLoading, setSimLoading] = useState(false);

  // Client-side Filters
  const [selectedCategory, setSelectedCategory] = useState('All');
  const [selectedRegion, setSelectedRegion] = useState('All');

  useEffect(() => {
    fetchKpis();
    fetchMlMetadata();
  }, []);

  useEffect(() => {
    // Automatically simulate when basic inputs change
    const timer = setTimeout(() => {
      runSimulation();
    }, 150);
    return () => clearTimeout(timer);
  }, [basePrice, inventory, dayOfWeek, simEngine]);

  const fetchKpis = async () => {
    try {
      setLoadingKpi(true);
      const res = await axios.get(`${API_BASE}/kpi`);
      setKpiData(res.data);
    } catch (err) {
      console.error("Error fetching KPIs", err);
    } finally {
      setLoadingKpi(false);
    }
  };

  const fetchMlMetadata = async () => {
    try {
      setLoadingMeta(true);
      const res = await axios.get(`${API_BASE}/ml-metadata`);
      setMlMetadata(res.data);
    } catch (err) {
      console.error("Error fetching ML metadata", err);
    } finally {
      setLoadingMeta(false);
    }
  };

  const runSimulation = async () => {
    try {
      setSimLoading(true);
      // Construct payload compatible with API request models
      const res = await axios.post(`${API_BASE}/pricing/predict`, {
        price: Number(basePrice),
        inventory: Number(inventory),
        day_of_week: Number(dayOfWeek)
      });
      
      // Let's customize output depending on the selected engine
      const data = res.data;
      if (simEngine === 'rule') {
        // Fallback pricing engine values simulated client side or served by rule fallback
        const base_multiplier = 1.0;
        let mult = base_multiplier;
        if (Number(dayOfWeek) >= 5) mult += 0.03; // weekend boost
        if (Number(inventory) < 50) mult += 0.12; // inventory very high pressure
        else if (Number(inventory) > 200) mult -= 0.10; // slow clearance
        
        const rule_price = Math.max(Number(basePrice) * mult, Number(basePrice) * 0.5 * 1.10);
        setSimResult({
          original_price: Number(basePrice),
          dynamic_price: Number(rule_price.toFixed(2)),
          inventory: Number(inventory),
          day_of_week: Number(dayOfWeek),
          engine: "Rule-Based Engine (Simulated)"
        });
      } else {
        setSimResult(data);
      }
    } catch (err) {
      console.error("Simulation error", err);
    } finally {
      setSimLoading(false);
    }
  };

  if (loadingKpi || loadingMeta) {
    return (
      <div className="loading-container">
        <Activity className="pulse-icon" size={48} color="var(--primary)" />
        <h3 className="glow-text">Loading PriceOptima Studio...</h3>
        <div className="loading-bar"></div>
      </div>
    );
  }

  const hasKpiError = !kpiData || kpiData.error;
  
  // Extract summary stats safely
  const baselineRev = kpiData?.total_revenue_baseline || 0;
  const ruleRev = kpiData?.total_revenue_rule || 0;
  const mlRev = kpiData?.total_revenue_ml || 0;
  
  const ruleUplift = kpiData?.rule_uplift_percent || 0;
  const mlUplift = kpiData?.ml_uplift_percent || 0;
  
  const avgBase = kpiData?.avg_base_price || 0;
  const avgRule = kpiData?.avg_rule_price || 0;
  const avgMl = kpiData?.avg_ml_price || 0;

  const chartData = kpiData?.chart_data || [];

  // Get unique category and region names for local dashboard insights
  const categories = ["All", "Groceries", "Toys", "Electronics", "Furniture", "Clothing"];
  const regions = ["All", "North", "South", "East", "West"];

  // Filter daily stats locally for custom charts representation
  const filteredChartData = chartData;

  // Process trials for Recharts line chart
  const optunaTrialsData = mlMetadata && mlMetadata.optuna_trials 
    ? mlMetadata.optuna_trials.map(t => ({
        trial: t.number,
        RMSE: t.value
      }))
    : [];

  // Process shap importances
  const shapImportancesData = mlMetadata && mlMetadata.shap_importances
    ? mlMetadata.shap_importances.slice(0, 10).map(s => ({
        name: s.feature.replace("_", " "),
        importance: s.importance
      }))
    : [];

  return (
    <div className="container">
      {/* Brand Header */}
      <header style={{ padding: '1rem 0', display: 'flex', justifyContent: 'space-between', alignItems: 'center', borderBottom: '1px solid var(--glass-border)', marginBottom: '2.5rem' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.875rem' }}>
          <Activity size={36} color="var(--primary)" className="pulse-icon" />
          <div>
            <h1 className="title-lg" style={{ lineHeight: '1.1' }}>AI-PriceOptima</h1>
            <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)', fontWeight: 600, letterSpacing: '0.05em', textTransform: 'uppercase' }}>Dynamic Optimization Console</span>
          </div>
        </div>

        {/* Tab Controls */}
        <div className="nav-tabs">
          <button className={`tab-btn ${activeTab === 'monitoring' ? 'active' : ''}`} onClick={() => setActiveTab('monitoring')}>
            <Sliders size={16} /> Strategy Dashboard
          </button>
          <button className={`tab-btn ${activeTab === 'simulator' ? 'active' : ''}`} onClick={() => setActiveTab('simulator')}>
            <Sparkles size={16} /> Pricing Studio
          </button>
          <button className={`tab-btn ${activeTab === 'diagnostics' ? 'active' : ''}`} onClick={() => setActiveTab('diagnostics')}>
            <BarChart3 size={16} /> Champion ML Studio
          </button>
        </div>
      </header>

      {/* Main Views */}
      {activeTab === 'monitoring' && (
        <div className="grid">
          {/* KPI Scorecards */}
          <div className="grid grid-cols-4">
            {/* Baseline */}
            <div className="glass-panel kpi-card">
              <div className="kpi-header">
                <span className="kpi-title" style={{ fontSize: '0.75rem', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>Baseline Static Revenue</span>
                <div className="kpi-icon-wrapper" style={{ color: 'var(--text-muted)' }}><DollarSign size={18} /></div>
              </div>
              <div className="kpi-val">₹{baselineRev.toLocaleString(undefined, {maximumFractionDigits: 0})}</div>
              <div className="text-muted" style={{ fontSize: '0.8rem', marginTop: '0.5rem' }}>Static Price Standard Basis</div>
            </div>

            {/* Rule-Based */}
            <div className="glass-panel kpi-card glow-secondary">
              <div className="kpi-header">
                <span className="kpi-title" style={{ fontSize: '0.75rem', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>Rule-Based Revenue</span>
                <div className="kpi-icon-wrapper" style={{ color: 'var(--secondary)' }}><Layers size={18} /></div>
              </div>
              <div className="kpi-val">₹{ruleRev.toLocaleString(undefined, {maximumFractionDigits: 0})}</div>
              <div className={`kpi-change-label ${ruleUplift >= 0 ? 'positive' : 'negative'}`}>
                <TrendingUp size={14} style={{ transform: ruleUplift < 0 ? 'rotate(180deg)' : 'none' }} />
                {ruleUplift > 0 ? '+' : ''}{ruleUplift.toFixed(2)}% Uplift
              </div>
            </div>

            {/* ML Simulator */}
            <div className="glass-panel kpi-card glow-primary" style={{ border: '1px solid rgba(99, 102, 241, 0.25)' }}>
              <div className="kpi-header">
                <span className="kpi-title" style={{ fontSize: '0.75rem', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>XGBoost ML Revenue</span>
                <div className="kpi-icon-wrapper" style={{ color: 'var(--primary)' }}><Sparkles size={18} /></div>
              </div>
              <div className="kpi-val">₹{mlRev.toLocaleString(undefined, {maximumFractionDigits: 0})}</div>
              <div className={`kpi-change-label ${mlUplift >= 0 ? 'positive' : 'negative'}`} style={{ background: 'rgba(99, 102, 241, 0.15)', color: 'var(--primary)' }}>
                <TrendingUp size={14} style={{ transform: mlUplift < 0 ? 'rotate(180deg)' : 'none' }} />
                {mlUplift > 0 ? '+' : ''}{mlUplift.toFixed(2)}% Uplift
              </div>
            </div>

            {/* Total Units Sold */}
            <div className="glass-panel kpi-card">
              <div className="kpi-header">
                <span className="kpi-title" style={{ fontSize: '0.75rem', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>Total Units Sold</span>
                <div className="kpi-icon-wrapper" style={{ color: 'var(--accent)' }}><Package size={18} /></div>
              </div>
              <div className="kpi-val">{kpiData?.total_units_sold?.toLocaleString()}</div>
              <div className="text-muted" style={{ fontSize: '0.8rem', marginTop: '0.5rem' }}>Transaction Volume Tracked</div>
            </div>
          </div>

          {/* Interactive Filters Panel */}
          <div className="glass-panel" style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', padding: '1rem 1.5rem' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', color: 'var(--text-secondary)', fontWeight: 600 }}>
              <Filter size={18} /> Filters & Segmentation
            </div>
            <div style={{ display: 'flex', gap: '1rem' }}>
              <div>
                <select className="form-select" style={{ padding: '0.5rem 1.5rem 0.5rem 1rem', fontSize: '0.85rem' }} value={selectedCategory} onChange={e => setSelectedCategory(e.target.value)}>
                  {categories.map(c => <option key={c} value={c}>{c} Category</option>)}
                </select>
              </div>
              <div>
                <select className="form-select" style={{ padding: '0.5rem 1.5rem 0.5rem 1rem', fontSize: '0.85rem' }} value={selectedRegion} onChange={e => setSelectedRegion(e.target.value)}>
                  {regions.map(r => <option key={r} value={r}>{r} Region</option>)}
                </select>
              </div>
              <button className="btn-secondary" style={{ padding: '0.5rem 1rem', fontSize: '0.85rem', display: 'flex', gap: '0.35rem' }} onClick={fetchKpis}>
                <RefreshCw size={14} /> Refresh Data
              </button>
            </div>
          </div>

          {/* Charts Row */}
          <div className="grid grid-cols-2">
            {/* Price Trend Chart */}
            <div className="glass-panel">
              <h3 style={{ marginBottom: '1.25rem', display: 'flex', alignItems: 'center', gap: '0.5rem', fontSize: '1.15rem' }}>
                <Activity size={18} color="var(--primary)" /> 30-Day Average Price Comparison
              </h3>
              <div style={{ height: '350px', width: '100%' }}>
                <ResponsiveContainer>
                  <AreaChart data={filteredChartData} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
                    <defs>
                      <linearGradient id="colorBase" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="5%" stopColor="var(--text-muted)" stopOpacity={0.15}/>
                        <stop offset="95%" stopColor="var(--text-muted)" stopOpacity={0}/>
                      </linearGradient>
                      <linearGradient id="colorRule" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="5%" stopColor="var(--secondary)" stopOpacity={0.25}/>
                        <stop offset="95%" stopColor="var(--secondary)" stopOpacity={0}/>
                      </linearGradient>
                      <linearGradient id="colorMl" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="5%" stopColor="var(--primary)" stopOpacity={0.25}/>
                        <stop offset="95%" stopColor="var(--primary)" stopOpacity={0}/>
                      </linearGradient>
                    </defs>
                    <CartesianGrid strokeDasharray="3 3" vertical={false} />
                    <XAxis dataKey="date" tick={{fontSize: 11}} tickFormatter={(tick) => {
                      const parts = tick.split('-');
                      return parts.length >= 3 ? `${parts[1]}/${parts[2]}` : tick;
                    }} />
                    <YAxis domain={['auto', 'auto']} tick={{fontSize: 11}} />
                    <Tooltip content={<CustomTooltip />} />
                    <Area type="monotone" dataKey="avg_base_price" name="Baseline Price" stroke="var(--text-muted)" fillOpacity={1} fill="url(#colorBase)" strokeWidth={1.5} />
                    <Area type="monotone" dataKey="avg_rule_price" name="Rule Engine Price" stroke="var(--secondary)" fillOpacity={1} fill="url(#colorRule)" strokeWidth={2} />
                    {mlRev > 0 && (
                      <Area type="monotone" dataKey="avg_ml_price" name="XGBoost ML Price" stroke="var(--primary)" fillOpacity={1} fill="url(#colorMl)" strokeWidth={2} />
                    )}
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Revenue Trend Chart */}
            <div className="glass-panel">
              <h3 style={{ marginBottom: '1.25rem', display: 'flex', alignItems: 'center', gap: '0.5rem', fontSize: '1.15rem' }}>
                <TrendingUp size={18} color="var(--accent)" /> 30-Day Revenue Generation Trends
              </h3>
              <div style={{ height: '350px', width: '100%' }}>
                <ResponsiveContainer>
                  <LineChart data={filteredChartData} margin={{ top: 10, right: 10, left: -10, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" vertical={false} />
                    <XAxis dataKey="date" tick={{fontSize: 11}} tickFormatter={(tick) => {
                      const parts = tick.split('-');
                      return parts.length >= 3 ? `${parts[1]}/${parts[2]}` : tick;
                    }} />
                    <YAxis tick={{fontSize: 11}} tickFormatter={(tick) => `₹${(tick / 1e3).toFixed(0)}k`} />
                    <Tooltip content={<CustomTooltip />} />
                    <Line type="monotone" dataKey="rule_revenue" name="Rule Engine Revenue" stroke="var(--secondary)" strokeWidth={2.5} dot={false} activeDot={{ r: 6 }} />
                    {mlRev > 0 && (
                      <Line type="monotone" dataKey="ml_revenue" name="XGBoost ML Revenue" stroke="var(--primary)" strokeWidth={2.5} dot={false} activeDot={{ r: 6 }} />
                    )}
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        </div>
      )}

      {activeTab === 'simulator' && (
        <div className="grid grid-cols-12">
          {/* Simulator Form Card */}
          <div className="glass-panel col-span-4" style={{ display: 'flex', flexDirection: 'column' }}>
            <h2 style={{ marginBottom: '1.25rem', display: 'flex', alignItems: 'center', gap: '0.5rem', fontSize: '1.35rem' }}>
              <Sliders className="text-gradient" /> Simulation Workspace
            </h2>
            <p className="text-muted" style={{ fontSize: '0.85rem', marginBottom: '1.5rem' }}>
              Adjust features below to test the pricing engines. Features will feed live model inferences on uvicorn loop servers.
            </p>

            <form onSubmit={e => e.preventDefault()} style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem', flex: 1 }}>
              {/* Engine Selector */}
              <div>
                <label className="form-label"><Layers size={14} /> Optimization Model Engine</label>
                <div style={{ display: 'flex', gap: '0.5rem', background: 'rgba(0,0,0,0.2)', padding: '0.25rem', borderRadius: '8px' }}>
                  <button type="button" style={{ flex: 1, padding: '0.5rem', fontSize: '0.85rem', borderRadius: '6px', border: 'none', cursor: 'pointer', background: simEngine === 'rule' ? 'rgba(255,255,255,0.08)' : 'transparent', color: simEngine === 'rule' ? '#fff' : 'var(--text-muted)', fontWeight: 600, transition: 'var(--transition-smooth)' }} onClick={() => setSimEngine('rule')}>
                    Rule-Based Vectorized
                  </button>
                  <button type="button" style={{ flex: 1, padding: '0.5rem', fontSize: '0.85rem', borderRadius: '6px', border: 'none', cursor: 'pointer', background: simEngine === 'ml' ? 'var(--primary)' : 'transparent', color: simEngine === 'ml' ? '#fff' : 'var(--text-muted)', fontWeight: 600, transition: 'var(--transition-smooth)', boxShadow: simEngine === 'ml' ? '0 2px 8px var(--primary-glow)' : 'none' }} onClick={() => setSimEngine('ml')}>
                    XGBoost Champion ML
                  </button>
                </div>
              </div>

              {/* Base Price */}
              <div>
                <label className="form-label"><DollarSign size={14} /> Base List Price (₹)</label>
                <input type="number" step="0.01" className="form-input" value={basePrice} onChange={e => setBasePrice(e.target.value)} required />
              </div>

              {/* Inventory Level */}
              <div>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <label className="form-label"><Package size={14} /> Inventory Level</label>
                  <span style={{ fontSize: '0.8rem', color: inventory < 50 ? 'var(--warning)' : 'var(--text-muted)', fontWeight: 600 }}>{inventory} Units</span>
                </div>
                <input type="range" min="10" max="500" className="form-input" style={{ padding: '0' }} value={inventory} onChange={e => setInventory(e.target.value)} />
              </div>

              {/* Day of Week */}
              <div>
                <label className="form-label"><Calendar size={14} /> Day of the Week</label>
                <select className="form-select" value={dayOfWeek} onChange={e => setDayOfWeek(e.target.value)}>
                  <option value="0">Monday</option>
                  <option value="1">Tuesday</option>
                  <option value="2">Wednesday</option>
                  <option value="3">Thursday</option>
                  <option value="4">Friday</option>
                  <option value="5">Saturday (Weekend Peak)</option>
                  <option value="6">Sunday (Weekend Peak)</option>
                </select>
              </div>

              <div style={{ marginTop: 'auto', paddingTop: '1rem' }}>
                <button type="button" className="btn-primary" style={{ width: '100%' }} onClick={runSimulation} disabled={simLoading}>
                  {simLoading ? <RefreshCw size={16} className="pulse-icon" /> : <Sparkles size={16} />} 
                  {simLoading ? 'Recalculating...' : 'Force Recalculation'}
                </button>
              </div>
            </form>
          </div>

          {/* Simulator Results Visualizer */}
          <div className="col-span-8" style={{ paddingLeft: '1.5rem', display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
            {/* Visual Price Comparison Output */}
            <div className="glass-panel" style={{ flex: 1, display: 'flex', flexDirection: 'column', justifyContent: 'center', minHeight: '300px' }}>
              <div style={{ textAlign: 'center', marginBottom: '2rem' }}>
                <span className="badge badge-primary" style={{ marginBottom: '0.75rem' }}>Simulator Output</span>
                <h2 style={{ fontSize: '1.75rem' }}>Dynamic Pricing Inference Model</h2>
              </div>

              {simResult ? (
                <div style={{ display: 'flex', justifyContent: 'space-around', alignItems: 'center', flexWrap: 'wrap', gap: '2rem' }}>
                  {/* Original Card */}
                  <div style={{ background: 'rgba(255,255,255,0.02)', padding: '2rem', borderRadius: '16px', border: '1px solid var(--glass-border)', minWidth: '220px', textAlign: 'center' }}>
                    <h4 className="text-muted" style={{ fontSize: '0.85rem', textTransform: 'uppercase', marginBottom: '0.5rem' }}>Baseline List Price</h4>
                    <span style={{ fontSize: '2.5rem', fontWeight: 800, color: 'var(--text-secondary)' }}>₹{simResult.original_price.toFixed(2)}</span>
                  </div>

                  {/* Arrow spacer */}
                  <div style={{ fontSize: '2rem', color: 'var(--text-muted)' }}>➔</div>

                  {/* Optimized Card */}
                  <div style={{ background: 'rgba(99, 102, 241, 0.05)', padding: '2rem 3rem', borderRadius: '16px', border: '1px solid rgba(99, 102, 241, 0.25)', minWidth: '250px', textAlign: 'center', boxShadow: 'var(--shadow-glow)' }}>
                    <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '0.35rem', marginBottom: '0.5rem' }}>
                      <ShieldCheck size={16} color="var(--primary)" />
                      <h4 style={{ fontSize: '0.85rem', textTransform: 'uppercase', color: 'var(--primary)' }}>Optimized Value</h4>
                    </div>
                    <span style={{ fontSize: '3.5rem', fontWeight: 800, color: 'var(--accent)' }}>₹{simResult.dynamic_price.toFixed(2)}</span>
                    <div style={{ fontSize: '0.85rem', marginTop: '0.5rem', fontWeight: 600, color: simResult.dynamic_price > simResult.original_price ? 'var(--accent)' : 'var(--danger)' }}>
                      {simResult.dynamic_price > simResult.original_price ? '▲ Price markup applied' : '▼ Price discount applied'} 
                      {' '}({(((simResult.dynamic_price - simResult.original_price) / simResult.original_price) * 100).toFixed(1)}%)
                    </div>
                  </div>
                </div>
              ) : (
                <div className="text-muted" style={{ textAlign: 'center' }}>Adjust input parameters to compute optimized prices.</div>
              )}
            </div>

            {/* Inference Guardrails and Rules Details */}
            <div className="glass-panel" style={{ background: 'rgba(0,0,0,0.1)' }}>
              <h3 style={{ marginBottom: '1rem', fontSize: '1.1rem', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                <Info size={16} color="var(--secondary)" /> Engine Parameters & Guardrails
              </h3>
              
              {simEngine === 'ml' ? (
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1.5rem', fontSize: '0.85rem' }}>
                  <div>
                    <h4 style={{ color: 'var(--text-secondary)', marginBottom: '0.25rem' }}>ML Optimizer (XGBoost)</h4>
                    <p className="text-muted">Calculates price elasticity curves dynamically using Bayesian model hyperparameter weights. Simulates revenue maximizing multipliers based on competitor index and inventory pressure.</p>
                  </div>
                  <div>
                    <h4 style={{ color: 'var(--text-secondary)', marginBottom: '0.25rem' }}>Safety Guardrails Active</h4>
                    <p className="text-muted">✓ Profit Floor: Prevents prices falling below cost + 15% margin.<br />✓ Price Bounding: Limits markings within 75% to 125% of baseline.</p>
                  </div>
                </div>
              ) : (
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1.5rem', fontSize: '0.85rem' }}>
                  <div>
                    <h4 style={{ color: 'var(--text-secondary)', marginBottom: '0.25rem' }}>Vectorized Pricing Rules</h4>
                    <p className="text-muted">✓ Day-of-week Rule: 3% markup on weekends.<br />✓ Supply Rule: 12% markup for high pressure, -10% clearance markdown for overstock.</p>
                  </div>
                  <div>
                    <h4 style={{ color: 'var(--text-secondary)', marginBottom: '0.25rem' }}>Safety Guardrails Active</h4>
                    <p className="text-muted">✓ Profit Floor: Min 10% margin on unit cost.<br />✓ Bounding: Bounded within 70% lower and 130% upper limits.</p>
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {activeTab === 'diagnostics' && (
        <div className="grid">
          {/* Champion Model Metadata Panel */}
          <div className="glass-panel" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '1.5rem' }}>
            <div>
              <span className="badge badge-success" style={{ marginBottom: '0.5rem' }}>Champion Selected</span>
              <h2 style={{ fontSize: '1.75rem', marginBottom: '0.25rem' }}>{mlMetadata?.model_name || "XGBoost Regressor"}</h2>
              <span className="text-muted" style={{ fontSize: '0.85rem' }}>Trained on: {mlMetadata?.training_date || "N/A"}  |  Features evaluated: {mlMetadata?.feature_count || 25}</span>
            </div>

            <div style={{ display: 'flex', gap: '2rem' }}>
              <div style={{ textAlign: 'center' }}>
                <h5 className="text-muted" style={{ fontSize: '0.8rem', textTransform: 'uppercase', marginBottom: '0.25rem' }}>Validation RMSE</h5>
                <span style={{ fontSize: '1.75rem', fontWeight: 800, color: 'var(--primary)' }}>{mlMetadata?.rmse?.toFixed(4) || "N/A"}</span>
              </div>
              <div style={{ textAlign: 'center' }}>
                <h5 className="text-muted" style={{ fontSize: '0.8rem', textTransform: 'uppercase', marginBottom: '0.25rem' }}>Validation R²</h5>
                <span style={{ fontSize: '1.75rem', fontWeight: 800, color: 'var(--accent)' }}>{mlMetadata?.r2?.toFixed(4) || "N/A"}</span>
              </div>
              <div style={{ textAlign: 'center' }}>
                <h5 className="text-muted" style={{ fontSize: '0.8rem', textTransform: 'uppercase', marginBottom: '0.25rem' }}>Model Version</h5>
                <span style={{ fontSize: '1.75rem', fontWeight: 800, color: 'var(--secondary)' }}>{mlMetadata?.version || "1.0"}</span>
              </div>
            </div>
          </div>

          <div className="grid grid-cols-2">
            {/* SHAP Feature Importance */}
            <div className="glass-panel">
              <h3 style={{ marginBottom: '1.25rem', display: 'flex', alignItems: 'center', gap: '0.5rem', fontSize: '1.15rem' }}>
                <BarChart3 size={18} color="var(--primary)" /> SHAP Feature Propensity Scores
              </h3>
              <p className="text-muted" style={{ fontSize: '0.85rem', marginBottom: '1.5rem' }}>
                Quantifies the prediction influence (mean absolute SHAP score) for the top 10 most impactful model features.
              </p>

              {shapImportancesData.length > 0 ? (
                <div style={{ height: '350px', width: '100%' }}>
                  <ResponsiveContainer>
                    <BarChart data={shapImportancesData} layout="vertical" margin={{ top: 5, right: 30, left: 20, bottom: 5 }}>
                      <CartesianGrid strokeDasharray="3 3" horizontal={false} />
                      <XAxis type="number" tick={{fontSize: 11}} />
                      <YAxis dataKey="name" type="category" tick={{fontSize: 11}} width={120} />
                      <Tooltip formatter={(value) => [`${value.toFixed(4)}`, 'Mean |SHAP|']} />
                      <Bar dataKey="importance" fill="var(--primary)" radius={[0, 4, 4, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <div className="text-muted" style={{ textAlign: 'center', padding: '4rem 0' }}>Feature importances not available. Run ML training script.</div>
              )}
            </div>

            {/* Optuna Hyperparameter Study Visualizer */}
            <div className="glass-panel">
              <h3 style={{ marginBottom: '1.25rem', display: 'flex', alignItems: 'center', gap: '0.5rem', fontSize: '1.15rem' }}>
                <Activity size={18} color="var(--secondary)" /> Optuna Bayesian Trial Progress
              </h3>
              <p className="text-muted" style={{ fontSize: '0.85rem', marginBottom: '1.5rem' }}>
                Optimizes model hyperparameters using tree-structured Parzen estimators. Goal is minimizing RMSE error rates.
              </p>

              {optunaTrialsData.length > 0 ? (
                <div style={{ height: '350px', width: '100%' }}>
                  <ResponsiveContainer>
                    <LineChart data={optunaTrialsData} margin={{ top: 10, right: 20, left: -10, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" vertical={false} />
                      <XAxis dataKey="trial" name="Trial Number" tick={{fontSize: 11}} />
                      <YAxis label={{ value: 'Validation RMSE', angle: -90, position: 'insideLeft', fontSize: 11, offset: 0, fill: 'var(--text-muted)' }} tick={{fontSize: 11}} />
                      <Tooltip formatter={(value) => [`${value.toFixed(4)}`, 'Trial RMSE']} />
                      <Line type="monotone" dataKey="RMSE" name="Trial RMSE" stroke="var(--secondary)" strokeWidth={2} activeDot={{ r: 6 }} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <div className="text-muted" style={{ textAlign: 'center', padding: '4rem 0' }}>Trials history not available. Run ML training script.</div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
