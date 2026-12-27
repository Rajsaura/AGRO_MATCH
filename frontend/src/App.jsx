import React, { useEffect, useMemo, useState } from 'react'
import {
  AlertTriangle,
  CloudRain,
  Compass,
  FlaskConical,
  Leaf,
  MapPin,
  RotateCcw,
  Search,
  Sprout,
  TrendingUp,
  X,
} from 'lucide-react'
import { API_BASE, SEASONS, TN_DISTRICTS, formatINR } from './constants'
import ResearchTab from './components/ResearchTab'

function badgeClass(label) {
  if (label === 'High') return 'bg-emerald-100 text-emerald-800 border-emerald-200'
  if (label === 'Moderate') return 'bg-amber-100 text-amber-800 border-amber-200'
  return 'bg-rose-100 text-rose-800 border-rose-200'
}

function SoilBar({ label, value, color = 'bg-emerald-600' }) {
  const pct = Math.max(0, Math.min(100, Number(value) || 0))
  return (
    <div>
      <div className="mb-1 flex justify-between text-xs">
        <span className="font-medium text-slate-700">{label}</span>
        <span className="text-slate-600">{pct.toFixed(1)}%</span>
      </div>
      <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-100">
        <div className={`h-full rounded-full ${color}`} style={{ width: `${pct}%` }} />
      </div>
    </div>
  )
}

export default function App() {
  const [activeTab, setActiveTab] = useState('farmer')
  const [district, setDistrict] = useState('Thanjavur')
  const [season, setSeason] = useState('Rabi')
  const [sortBy, setSortBy] = useState('profit')
  const [includeSunflower, setIncludeSunflower] = useState(false)

  // Location search state
  const [query, setQuery] = useState('')
  const [locInfo, setLocInfo] = useState(null)
  const [locError, setLocError] = useState('')
  const [locLoading, setLocLoading] = useState(false)

  // Weather simulator sliders
  const [rainDelta, setRainDelta] = useState(0)
  const [tempDelta, setTempDelta] = useState(0)
  const [moistureDelta, setMoistureDelta] = useState(0)
  const [humidityDelta, setHumidityDelta] = useState(0)

  // API data
  const [reco, setReco] = useState(null)
  const [soil, setSoil] = useState(null)
  const [loading, setLoading] = useState(false)
  const [apiError, setApiError] = useState('')
  const [selectedCrop, setSelectedCrop] = useState(null)

  const hasOverrides = rainDelta !== 0 || tempDelta !== 0 || moistureDelta !== 0 || humidityDelta !== 0

  // Fetch recommendations whenever inputs or weather sliders change (debounced)
  useEffect(() => {
    const timer = setTimeout(() => {
      setLoading(true)
      setApiError('')
      fetch(`${API_BASE}/api/recommend`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          district,
          season,
          use_gw_model: false,
          include_sunflower: includeSunflower,
          weather_overrides: {
            rainfall_delta_pct: rainDelta,
            temp_delta_c: tempDelta,
            soil_moisture_delta_pct: moistureDelta,
            humidity_delta_pct: humidityDelta,
          },
        }),
      })
        .then((r) => {
          if (!r.ok) throw new Error(`API returned ${r.status}`)
          return r.json()
        })
        .then(setReco)
        .catch((e) => setApiError(`Backend unavailable (${e.message}). Start FastAPI on port 8000.`))
        .finally(() => setLoading(false))
    }, 180)
    return () => clearTimeout(timer)
  }, [district, season, includeSunflower, rainDelta, tempDelta, moistureDelta, humidityDelta])

  // Fetch soil health profile when district changes
  useEffect(() => {
    fetch(`${API_BASE}/api/soil/${encodeURIComponent(district)}`)
      .then((r) => (r.ok ? r.json() : null))
      .then(setSoil)
      .catch(() => setSoil(null))
  }, [district])

  const sortedCrops = useMemo(() => {
    if (!reco?.recommendations) return []
    const list = [...reco.recommendations]
    if (sortBy === 'suitability') {
      list.sort((a, b) => (b.suitability_score ?? -1) - (a.suitability_score ?? -1))
    } else if (sortBy === 'revenue') {
      list.sort((a, b) => (b.revenue_per_ha ?? -1) - (a.revenue_per_ha ?? -1))
    } else {
      list.sort((a, b) => {
        const ap = a.profit_per_ha ?? -Infinity
        const bp = b.profit_per_ha ?? -Infinity
        if (ap === bp) return (b.revenue_per_ha ?? -1) - (a.revenue_per_ha ?? -1)
        return bp - ap
      })
    }
    return list
  }, [reco, sortBy])

  async function handleLocateQuery(e) {
    e.preventDefault()
    if (!query.trim()) return
    setLocLoading(true)
    setLocError('')
    try {
      const r = await fetch(`${API_BASE}/api/locate?q=${encodeURIComponent(query.trim())}`)
      const d = await r.json()
      if (!r.ok) throw new Error(d.detail || 'Location lookup failed')
      setLocInfo(d)
      if (d.nearest_district) setDistrict(d.nearest_district)
    } catch (err) {
      setLocError(err.message)
    } finally {
      setLocLoading(false)
    }
  }

  function handleUseGPS() {
    if (!navigator.geolocation) {
      setLocError('GPS is not supported in this browser. Please select your district manually.')
      return
    }
    setLocLoading(true)
    setLocError('')
    navigator.geolocation.getCurrentPosition(
      async (pos) => {
        try {
          const { latitude, longitude } = pos.coords
          const r = await fetch(`${API_BASE}/api/locate?lat=${latitude}&lon=${longitude}`)
          const d = await r.json()
          if (!r.ok) throw new Error(d.detail || 'GPS lookup failed')
          setLocInfo(d)
          if (d.nearest_district) setDistrict(d.nearest_district)
        } catch (err) {
          setLocError(err.message)
        } finally {
          setLocLoading(false)
        }
      },
      () => {
        setLocError('Location permission denied. Please search or select your district.')
        setLocLoading(false)
      },
      { timeout: 8000 }
    )
  }

  function resetSliders() {
    setRainDelta(0)
    setTempDelta(0)
    setMoistureDelta(0)
    setHumidityDelta(0)
  }

  return (
    <div className="min-h-screen bg-gradient-to-b from-emerald-50 to-slate-50">
      {/* Header */}
      <header className="border-b border-emerald-200/80 bg-white/95 backdrop-blur">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-4">
          <div className="flex items-center gap-2.5">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-emerald-700 text-white shadow-sm">
              <Sprout className="h-6 w-6" />
            </div>
            <div>
              <h1 className="text-xl font-bold tracking-tight text-slate-900">AgroMatch</h1>
              <p className="text-xs text-slate-500">Tamil Nadu Smart Crop & Profit Advisor</p>
            </div>
          </div>

          <nav className="flex rounded-xl bg-slate-100 p-1 text-sm font-medium">
            <button
              onClick={() => setActiveTab('farmer')}
              className={`flex items-center gap-1.5 rounded-lg px-4 py-1.5 transition ${
                activeTab === 'farmer' ? 'bg-white text-emerald-800 shadow-sm' : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              <Leaf className="h-4 w-4" />
              Farmer View
            </button>
            <button
              onClick={() => setActiveTab('research')}
              className={`flex items-center gap-1.5 rounded-lg px-4 py-1.5 transition ${
                activeTab === 'research' ? 'bg-white text-emerald-800 shadow-sm' : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              <FlaskConical className="h-4 w-4" />
              Research & Validation
            </button>
          </nav>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-4 py-6">
        {activeTab === 'research' ? (
          <ResearchTab />
        ) : (
          <div className="space-y-6">
            {/* Top Location Bar */}
            <section className="rounded-2xl border border-emerald-200 bg-white p-4 shadow-sm sm:p-5">
              <div className="grid gap-3 md:grid-cols-12 md:items-end">
                <form onSubmit={handleLocateQuery} className="md:col-span-5">
                  <label className="mb-1 block text-xs font-medium text-slate-600">Find your village, town, or district</label>
                  <div className="flex gap-2">
                    <div className="relative flex-1">
                      <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
                      <input
                        type="text"
                        value={query}
                        onChange={(e) => setQuery(e.target.value)}
                        placeholder="e.g., Kumbakonam, Pollachi, Salem"
                        className="w-full rounded-xl border border-slate-300 py-2 pl-9 pr-3 text-sm focus:border-emerald-500 focus:outline-none focus:ring-2 focus:ring-emerald-100"
                      />
                    </div>
                    <button
                      type="submit"
                      disabled={locLoading}
                      className="rounded-xl bg-emerald-700 px-3.5 py-2 text-sm font-medium text-white hover:bg-emerald-800 disabled:opacity-50"
                    >
                      Find
                    </button>
                  </div>
                </form>

                <div className="md:col-span-2">
                  <button
                    type="button"
                    onClick={handleUseGPS}
                    disabled={locLoading}
                    className="flex w-full items-center justify-center gap-1.5 rounded-xl border border-emerald-300 bg-emerald-50 px-3 py-2 text-sm font-medium text-emerald-800 hover:bg-emerald-100 disabled:opacity-50"
                  >
                    <Compass className="h-4 w-4" />
                    Use My Location
                  </button>
                </div>

                <div className="md:col-span-3">
                  <label className="mb-1 block text-xs font-medium text-slate-600">District (Fallback)</label>
                  <select
                    value={district}
                    onChange={(e) => setDistrict(e.target.value)}
                    className="w-full rounded-xl border border-slate-300 bg-white px-3 py-2 text-sm focus:border-emerald-500 focus:outline-none"
                  >
                    {TN_DISTRICTS.map((d) => (
                      <option key={d} value={d}>{d}</option>
                    ))}
                  </select>
                </div>

                <div className="md:col-span-2">
                  <label className="mb-1 block text-xs font-medium text-slate-600">Season</label>
                  <select
                    value={season}
                    onChange={(e) => setSeason(e.target.value)}
                    className="w-full rounded-xl border border-slate-300 bg-white px-3 py-2 text-sm focus:border-emerald-500 focus:outline-none"
                  >
                    {SEASONS.map((s) => (
                      <option key={s} value={s}>{s}</option>
                    ))}
                  </select>
                </div>
              </div>

              {locError && <p className="mt-2 text-xs text-red-600">{locError}</p>}
              {locInfo && (
                <div className="mt-3 flex flex-wrap items-center gap-2 text-xs text-slate-600">
                  <MapPin className="h-4 w-4 text-emerald-700" />
                  <span>
                    Nearest Tamil Nadu district: <strong className="text-slate-900">{locInfo.nearest_district}</strong> ({locInfo.distance_km} km away)
                  </span>
                </div>
              )}
              {locInfo?.warning && (
                <div className="mt-2 flex items-start gap-2 rounded-xl border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900">
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
                  <span>{locInfo.warning}</span>
                </div>
              )}
            </section>

            {apiError && (
              <div className="rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-red-800">{apiError}</div>
            )}

            {/* Main Recommendations */}
            <section>
              <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h2 className="text-lg font-bold text-slate-900">
                    Recommended Crops — {district} ({season})
                  </h2>
                  <p className="text-xs text-slate-500">Click any crop card for yield range, confidence details, and limiting factors.</p>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <label className="flex cursor-pointer items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-600">
                    <input
                      type="checkbox"
                      checked={includeSunflower}
                      onChange={(e) => setIncludeSunflower(e.target.checked)}
                      className="rounded border-slate-300 text-emerald-600"
                    />
                    Show missing-cost example
                  </label>
                  <div className="flex rounded-xl bg-slate-200/70 p-0.5 text-xs font-medium">
                    {[
                      ['profit', 'Profit'],
                      ['suitability', 'Suitability'],
                      ['revenue', 'Revenue'],
                    ].map(([k, label]) => (
                      <button
                        key={k}
                        onClick={() => setSortBy(k)}
                        className={`rounded-lg px-3 py-1.5 transition ${
                          sortBy === k ? 'bg-white text-emerald-800 shadow-sm' : 'text-slate-600'
                        }`}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                </div>
              </div>

              {loading && !reco ? (
                <div className="rounded-2xl border border-slate-200 bg-white p-10 text-center text-sm text-slate-500">
                  Loading recommendations…
                </div>
              ) : (
                <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
                  {sortedCrops.map((c) => {
                    const lowRel = c.reliability_lambda !== null && c.reliability_lambda < 0.25
                    return (
                      <button
                        key={c.crop}
                        onClick={() => setSelectedCrop(c)}
                        className="group flex flex-col justify-between rounded-2xl border border-slate-200 bg-white p-4 text-left shadow-sm transition hover:border-emerald-400 hover:shadow-md"
                      >
                        <div>
                          <div className="flex items-start justify-between gap-2">
                            <div>
                              <h3 className="text-lg font-bold text-slate-900 group-hover:text-emerald-800">{c.crop}</h3>
                              <p className="text-xs text-slate-500">{c.season} season · Ref {c.ref_year}</p>
                            </div>
                            <span className={`rounded-full border px-2.5 py-0.5 text-xs font-semibold ${badgeClass(c.confidence === 'Illustrative' ? 'Moderate' : c.confidence)}`}>
                              {c.confidence} confidence
                            </span>
                          </div>

                          <div className="mt-4 grid grid-cols-2 gap-3 rounded-xl bg-slate-50 p-3">
                            <div>
                              <div className="text-[11px] uppercase tracking-wide text-slate-500">Expected Yield</div>
                              <div className="text-lg font-bold text-slate-900">{c.final_yield_t_ha.toFixed(2)} t/ha</div>
                              {c.yield_low_t_ha !== null && c.yield_high_t_ha !== null && (
                                <div className="text-[11px] text-slate-500">
                                  Range: {c.yield_low_t_ha.toFixed(1)}–{c.yield_high_t_ha.toFixed(1)} t/ha
                                </div>
                              )}
                            </div>
                            <div>
                              <div className="text-[11px] uppercase tracking-wide text-slate-500">Est. Profit</div>
                              <div className={`text-lg font-bold ${c.profit_per_ha !== null && c.profit_per_ha < 0 ? 'text-rose-700' : 'text-emerald-700'}`}>
                                {c.profit_per_ha !== null ? formatINR(c.profit_per_ha) : 'Revenue only'}
                              </div>
                              <div className="text-[11px] text-slate-500">
                                {c.roi_pct !== null ? `${c.roi_pct.toFixed(0)}% ROI` : `Rev ${formatINR(c.revenue_per_ha)}`}
                              </div>
                            </div>
                          </div>

                          {lowRel && (
                            <div className="mt-3 flex items-center gap-1.5 rounded-lg bg-amber-50 px-2.5 py-1.5 text-xs font-medium text-amber-800">
                              <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                              Low confidence — click for details
                            </div>
                          )}
                        </div>

                        <div className="mt-3 flex items-center justify-between border-t border-slate-100 pt-2.5 text-xs text-slate-500">
                          <span>Suitability: <strong className="text-slate-800">{c.suitability_label}</strong></span>
                          <span className="font-medium text-emerald-700 group-hover:underline">View analysis →</span>
                        </div>
                      </button>
                    )
                  })}
                </div>
              )}

              {reco?.adoption_caveat && (
                <p className="mt-3 text-xs text-slate-500">
                  <strong>Note:</strong> {reco.adoption_caveat}
                </p>
              )}
            </section>

            {/* Weather Scenario Simulator */}
            <section className="rounded-2xl border border-sky-200 bg-white p-5 shadow-sm">
              <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2 text-sky-900">
                  <CloudRain className="h-5 w-5 text-sky-600" />
                  <div>
                    <h2 className="text-base font-bold">Weather Scenario Simulator</h2>
                    <p className="text-xs text-slate-500">Test how drought, heat, or extra rain changes expected yield, confidence, and profit.</p>
                  </div>
                </div>
                {hasOverrides && (
                  <button
                    onClick={resetSliders}
                    className="flex items-center gap-1 rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
                  >
                    <RotateCcw className="h-3.5 w-3.5" />
                    Reset to Normal
                  </button>
                )}
              </div>

              <div className="grid gap-5 sm:grid-cols-2 lg:grid-cols-4">
                <div>
                  <div className="mb-1 flex justify-between text-xs font-medium">
                    <span>Rainfall change</span>
                    <span className="text-sky-700">{rainDelta > 0 ? `+${rainDelta}` : rainDelta}%</span>
                  </div>
                  <input type="range" min={-70} max={100} step={5} value={rainDelta} onChange={(e) => setRainDelta(Number(e.target.value))} className="w-full accent-sky-600" />
                </div>
                <div>
                  <div className="mb-1 flex justify-between text-xs font-medium">
                    <span>Temperature shift</span>
                    <span className="text-rose-700">{tempDelta > 0 ? `+${tempDelta}` : tempDelta}°C</span>
                  </div>
                  <input type="range" min={-3} max={6} step={0.5} value={tempDelta} onChange={(e) => setTempDelta(Number(e.target.value))} className="w-full accent-rose-600" />
                </div>
                <div>
                  <div className="mb-1 flex justify-between text-xs font-medium">
                    <span>Soil moisture change</span>
                    <span className="text-emerald-700">{moistureDelta > 0 ? `+${moistureDelta}` : moistureDelta}%</span>
                  </div>
                  <input type="range" min={-60} max={60} step={5} value={moistureDelta} onChange={(e) => setMoistureDelta(Number(e.target.value))} className="w-full accent-emerald-600" />
                </div>
                <div>
                  <div className="mb-1 flex justify-between text-xs font-medium">
                    <span>Humidity change</span>
                    <span className="text-indigo-700">{humidityDelta > 0 ? `+${humidityDelta}` : humidityDelta}%</span>
                  </div>
                  <input type="range" min={-40} max={40} step={5} value={humidityDelta} onChange={(e) => setHumidityDelta(Number(e.target.value))} className="w-full accent-indigo-600" />
                </div>
              </div>
            </section>

            {/* Profitability & Break-Even Comparison Table */}
            <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
              <div className="mb-3 flex items-center gap-2">
                <TrendingUp className="h-5 w-5 text-emerald-700" />
                <h2 className="text-base font-bold">Profitability & Break-Even Comparison</h2>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-sm">
                  <thead className="border-b border-slate-200 text-xs uppercase text-slate-500">
                    <tr>
                      <th className="py-2 pr-4">Crop</th>
                      <th className="py-2 pr-4">Expected Yield</th>
                      <th className="py-2 pr-4">Expected Revenue (₹/ha)</th>
                      <th className="py-2 pr-4">Cultivation Cost (₹/ha)</th>
                      <th className="py-2 pr-4">Expected Profit (₹/ha)</th>
                      <th className="py-2 pr-4">ROI</th>
                      <th className="py-2 pr-4">Break-Even Price (₹/t)</th>
                      <th className="py-2">Basis</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {sortedCrops.map((c) => (
                      <tr key={c.crop} className="hover:bg-slate-50">
                        <td className="py-2.5 pr-4 font-semibold text-slate-900">{c.crop}</td>
                        <td className="py-2.5 pr-4">{c.final_yield_t_ha.toFixed(2)} t/ha</td>
                        <td className="py-2.5 pr-4">{formatINR(c.revenue_per_ha)}</td>
                        <td className="py-2.5 pr-4">{c.cost_per_ha !== null ? formatINR(c.cost_per_ha) : '—'}</td>
                        <td className={`py-2.5 pr-4 font-semibold ${c.profit_per_ha !== null && c.profit_per_ha < 0 ? 'text-rose-700' : 'text-emerald-700'}`}>
                          {c.profit_per_ha !== null ? formatINR(c.profit_per_ha) : '—'}
                        </td>
                        <td className="py-2.5 pr-4">{c.roi_pct !== null ? `${c.roi_pct.toFixed(1)}%` : '—'}</td>
                        <td className="py-2.5 pr-4">{c.break_even_price_rs_per_t !== null ? formatINR(c.break_even_price_rs_per_t) : '—'}</td>
                        <td className="py-2.5">
                          <span className={`rounded-full px-2 py-0.5 text-[11px] font-medium ${c.economic_ranking_mode === 'revenue_only_fallback' ? 'bg-amber-100 text-amber-800' : 'bg-emerald-100 text-emerald-800'}`}>
                            {c.economic_ranking_mode === 'revenue_only_fallback' ? 'Revenue-only fallback' : 'Profit ranked'}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="mt-2 text-xs text-slate-500">
                Prices use lagged 2023–24 official MSP (paddy adjusted to milled-rice equivalent; cotton adjusted to lint equivalent; sugarcane uses Tamil Nadu realized price). Costs use state-level A2+FL estimates.
              </p>
            </section>

            {/* Soil Health Profile Panel */}
            {soil && (
              <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
                <div className="mb-4 flex flex-wrap items-start justify-between gap-2">
                  <div>
                    <h2 className="text-base font-bold text-slate-900">Soil Health Profile — {soil.district}</h2>
                    <p className="mt-1 inline-block rounded-lg border border-amber-200 bg-amber-50 px-2.5 py-1 text-xs font-medium text-amber-900">
                      Aggregated district soil test profile (SHC 2023–25, N = {soil.shc_sample_count.toLocaleString('en-IN')} samples) — not an individual farm lab report.
                    </p>
                  </div>
                  <div className="text-right text-xs text-slate-500">
                    <div>{soil.n_blocks} blocks · {soil.n_villages.toLocaleString('en-IN')} villages</div>
                  </div>
                </div>

                <div className="grid gap-6 md:grid-cols-3">
                  <div className="space-y-3">
                    <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">Major Nutrients (Share Tested Low)</h3>
                    <SoilBar label="Nitrogen (Low)" value={soil.macronutrients.nitrogen.low_pct} color="bg-rose-500" />
                    <SoilBar label="Phosphorus (Low)" value={soil.macronutrients.phosphorus.low_pct} color="bg-amber-500" />
                    <SoilBar label="Potassium (Low)" value={soil.macronutrients.potassium.low_pct} color="bg-sky-500" />
                    <SoilBar label="Organic Carbon (Low)" value={soil.macronutrients.organic_carbon.low_pct} color="bg-orange-500" />
                  </div>

                  <div className="space-y-3">
                    <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">Soil pH & Salinity (EC)</h3>
                    <SoilBar label="pH Acidic" value={soil.ph_and_ec.acidic_pct} color="bg-rose-500" />
                    <SoilBar label="pH Neutral (Ideal)" value={soil.ph_and_ec.neutral_pct} color="bg-emerald-600" />
                    <SoilBar label="pH Alkaline" value={soil.ph_and_ec.alkaline_pct} color="bg-indigo-500" />
                    <SoilBar label="Saline EC" value={soil.ph_and_ec.saline_ec_pct} color="bg-amber-600" />
                  </div>

                  <div className="space-y-3">
                    <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">Micronutrients (Share Deficient)</h3>
                    <SoilBar label="Zinc (Zn)" value={soil.micronutrients_deficient_pct.zinc_zn} color="bg-teal-600" />
                    <SoilBar label="Iron (Fe)" value={soil.micronutrients_deficient_pct.iron_fe} color="bg-teal-500" />
                    <SoilBar label="Boron (B)" value={soil.micronutrients_deficient_pct.boron_b} color="bg-cyan-600" />
                    <SoilBar label="Manganese (Mn)" value={soil.micronutrients_deficient_pct.manganese_mn} color="bg-cyan-500" />
                    <SoilBar label="Sulphur (S)" value={soil.micronutrients_deficient_pct.sulphur_s} color="bg-slate-600" />
                    <SoilBar label="Copper (Cu)" value={soil.micronutrients_deficient_pct.copper_cu} color="bg-slate-400" />
                  </div>
                </div>
              </section>
            )}
          </div>
        )}
      </main>

      {/* Crop Detail Modal */}
      {selectedCrop && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4"
          onClick={() => setSelectedCrop(null)}
        >
          <div
            className="max-h-[90vh] w-full max-w-lg overflow-y-auto rounded-2xl bg-white p-6 shadow-xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-start justify-between gap-3">
              <div>
                <h3 className="text-xl font-bold text-slate-900">{selectedCrop.crop}</h3>
                <p className="text-xs text-slate-500">{district} · {selectedCrop.season} · Reference year {selectedCrop.ref_year}</p>
              </div>
              <button onClick={() => setSelectedCrop(null)} className="rounded-lg p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-700">
                <X className="h-5 w-5" />
              </button>
            </div>

            {selectedCrop.reliability_lambda !== null && selectedCrop.reliability_lambda < 0.25 && (
              <div className="mt-4 rounded-xl border border-amber-300 bg-amber-50 p-3 text-xs text-amber-950">
                <div className="flex items-center gap-1.5 font-semibold">
                  <AlertTriangle className="h-4 w-4 shrink-0 text-amber-700" />
                  Low-Reliability Warning
                </div>
                <p className="mt-1 leading-relaxed">{selectedCrop.reliability_reason}</p>
              </div>
            )}

            <div className="mt-4 rounded-xl bg-emerald-50 p-4">
              <div className="text-xs font-medium uppercase tracking-wide text-emerald-800">Expected Yield (~80% Empirical Range)</div>
              <div className="mt-1 text-2xl font-bold text-emerald-950">
                {selectedCrop.final_yield_t_ha.toFixed(2)} t/ha
                {selectedCrop.yield_low_t_ha !== null && selectedCrop.yield_high_t_ha !== null && (
                  <span className="ml-2 text-sm font-normal text-emerald-800">
                    ({selectedCrop.yield_low_t_ha.toFixed(2)} – {selectedCrop.yield_high_t_ha.toFixed(2)} t/ha)
                  </span>
                )}
              </div>
              <p className="mt-1 text-[11px] text-emerald-800/80">{selectedCrop.interval_label}</p>
            </div>

            {/* Plain-language yield breakdown */}
            <div className="mt-4 space-y-2 rounded-xl border border-slate-200 p-4 text-sm">
              <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-500">How this yield estimate was calculated</h4>
              <div className="flex justify-between">
                <span className="text-slate-600">Normal regional yield</span>
                <span className="font-semibold">{selectedCrop.baseline_yield_t_ha.toFixed(2)} t/ha</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-600">Weather adjustment</span>
                <span className={`font-semibold ${selectedCrop.raw_env_correction_t_ha >= 0 ? 'text-emerald-700' : 'text-rose-700'}`}>
                  {selectedCrop.raw_env_correction_t_ha >= 0 ? '+' : ''}{selectedCrop.raw_env_correction_t_ha.toFixed(2)} t/ha
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-600">Confidence factor</span>
                <span className="font-semibold">
                  {selectedCrop.reliability_lambda !== null ? `${Math.round(selectedCrop.reliability_lambda * 100)}% (${selectedCrop.confidence})` : 'Illustrative'}
                </span>
              </div>
              <div className="flex justify-between border-t border-slate-100 pt-2 font-bold">
                <span>Final expected yield</span>
                <span className="text-emerald-800">{selectedCrop.final_yield_t_ha.toFixed(2)} t/ha</span>
              </div>
            </div>

            <div className="mt-4 flex flex-wrap gap-2">
              <span className={`rounded-full border px-3 py-1 text-xs font-medium ${badgeClass(selectedCrop.suitability_label)}`}>
                Soil & Crop Fit: {selectedCrop.suitability_label}
              </span>
              <span className={`rounded-full border px-3 py-1 text-xs font-medium ${badgeClass(selectedCrop.confidence === 'Illustrative' ? 'Moderate' : selectedCrop.confidence)}`}>
                Weather Confidence: {selectedCrop.confidence}
              </span>
            </div>

            <div className="mt-4">
              <h4 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">Main Limiting Factors</h4>
              <ul className="space-y-1.5 text-sm text-slate-700">
                {selectedCrop.limiting_factors.map((f, i) => (
                  <li key={i} className="flex items-start gap-2">
                    <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-amber-500" />
                    <span>{f}</span>
                  </li>
                ))}
              </ul>
            </div>

            {selectedCrop.break_even_price_rs_per_t !== null && (
              <div className="mt-4 rounded-xl bg-slate-50 p-3 text-xs text-slate-700">
                <strong>Break-even price:</strong> {formatINR(selectedCrop.break_even_price_rs_per_t)}/tonne (to cover est. cost of {formatINR(selectedCrop.cost_per_ha)}/ha).
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  )
}
