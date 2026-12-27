import React, { useEffect, useState } from 'react'
import { BarChart3, ChevronDown, ChevronUp, FlaskConical, ShieldCheck } from 'lucide-react'
import { API_BASE } from '../constants'

const FIGURES = [
  { file: 'fig1_e1_e6_rmse.png', title: 'E1–E6 Benchmark Comparison (Temporal Test 2022–25)' },
  { file: 'fig2_missing_data_degradation.png', title: 'Stress Test A — Missing Data Degradation (0% → 40%)' },
  { file: 'fig3_lambda_vs_ood.png', title: 'Stress Test B — Hinged Reliability Gate λ vs OOD Weather Distance' },
  { file: 'shap_aayc_residual_no_gw.png', title: 'SHAP — Stage 2 Environmental Residual (Clean no-gw Model)' },
  { file: 'shap_aayc_residual.png', title: 'SHAP — Stage 2 Environmental Residual (With CGWB gw_*)' },
  { file: 'shap_aayc_baseline.png', title: 'SHAP — Stage 1 Regional Baseline' },
  { file: 'shap_crop_reco.png', title: 'SHAP — Model 1 Crop Suitability' },
]

export default function ResearchTab() {
  const [data, setData] = useState(null)
  const [error, setError] = useState('')
  const [galleryOpen, setGalleryOpen] = useState(true)

  useEffect(() => {
    fetch(`${API_BASE}/api/research-summary`)
      .then((r) => {
        if (!r.ok) throw new Error('Failed to load research summary')
        return r.json()
      })
      .then(setData)
      .catch((e) => setError(e.message))
  }, [])

  if (error) {
    return (
      <div className="rounded-xl border border-red-200 bg-red-50 p-5 text-sm text-red-800">
        Could not load research summary from FastAPI ({error}). Ensure the backend is running on <code>http://localhost:8000</code>.
      </div>
    )
  }

  if (!data) {
    return <div className="p-8 text-center text-slate-500">Loading validation metrics…</div>
  }

  return (
    <div className="space-y-6">
      <div className="rounded-2xl border border-emerald-200 bg-white p-5 shadow-sm">
        <div className="flex flex-wrap items-center gap-2 text-emerald-800">
          <FlaskConical className="h-5 w-5" />
          <h2 className="text-lg font-semibold">{data.model_version}</h2>
        </div>
        <p className="mt-1 text-sm text-slate-600">{data.geography}</p>
        <div className="mt-4 grid gap-3 sm:grid-cols-2">
          <div className="rounded-xl bg-slate-50 p-3 text-sm">
            <div className="text-xs font-medium uppercase tracking-wide text-slate-500">Training & Rolling Validation</div>
            <div className="mt-1 font-medium text-slate-900">{data.training_period}</div>
          </div>
          <div className="rounded-xl bg-slate-50 p-3 text-sm">
            <div className="text-xs font-medium uppercase tracking-wide text-slate-500">Untouched Temporal Test</div>
            <div className="mt-1 font-medium text-slate-900">{data.test_period}</div>
          </div>
        </div>
      </div>

      {/* E1-E6 Benchmarks */}
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="mb-3 flex items-center gap-2">
          <BarChart3 className="h-5 w-5 text-emerald-700" />
          <h3 className="text-base font-semibold">Temporal Yield Benchmarks (2022-23 to 2024-25)</h3>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="border-b border-slate-200 text-xs uppercase text-slate-500">
              <tr>
                <th className="py-2 pr-4">Model</th>
                <th className="py-2 pr-4">MAE (t/ha)</th>
                <th className="py-2 pr-4">RMSE (t/ha)</th>
                <th className="py-2 pr-4">R²</th>
                <th className="py-2 pr-4">Non-Cane RMSE</th>
                <th className="py-2">Macro nRMSE (%)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {data.yield_benchmarks_temporal.map((m) => (
                <tr key={m.model} className={m.model.startsWith('E6_') ? 'bg-emerald-50/70 font-medium' : ''}>
                  <td className="py-2 pr-4">{m.model}</td>
                  <td className="py-2 pr-4">{m.MAE?.toFixed(3) ?? '—'}</td>
                  <td className="py-2 pr-4">{m.RMSE?.toFixed(3) ?? '—'}</td>
                  <td className="py-2 pr-4">{m.R2 !== null && m.R2 !== undefined ? m.R2.toFixed(3) : '—'}</td>
                  <td className="py-2 pr-4">{m.non_cane_RMSE?.toFixed(3) ?? '—'}</td>
                  <td className="py-2">{m.macro_nRMSE_pct?.toFixed(2) ?? '—'}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Ablations */}
      <div className="grid gap-5 lg:grid-cols-2">
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <h3 className="mb-3 text-base font-semibold">AAYC v2 Gate Ablations</h3>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-slate-200 text-xs uppercase text-slate-500">
                <tr>
                  <th className="py-2 pr-3">Variant</th>
                  <th className="py-2 pr-3">Mean λ</th>
                  <th className="py-2 pr-3">RMSE</th>
                  <th className="py-2">Macro nRMSE</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {data.aayc_gate_ablations.map((a) => (
                  <tr key={a.mode}>
                    <td className="py-2 pr-3 font-medium">{a.mode}</td>
                    <td className="py-2 pr-3">{a.mean_lambda !== null ? a.mean_lambda.toFixed(3) : '—'}</td>
                    <td className="py-2 pr-3">{a.RMSE.toFixed(3)}</td>
                    <td className="py-2">{a.macro_nRMSE_pct.toFixed(2)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <h3 className="mb-3 text-base font-semibold">Stress Test A — Missing Environmental Data (Macro nRMSE %)</h3>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-slate-200 text-xs uppercase text-slate-500">
                <tr>
                  <th className="py-2 pr-3">Masked</th>
                  <th className="py-2 pr-3">XGB</th>
                  <th className="py-2 pr-3">CatBoost</th>
                  <th className="py-2 pr-3">λ=1</th>
                  <th className="py-2">AAYC v2</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {data.stress_test_a_missingness_macro_nrmse_pct.map((s) => (
                  <tr key={s.mask_pct}>
                    <td className="py-2 pr-3 font-medium">{s.mask_pct}%</td>
                    <td className="py-2 pr-3">{s.E3_XGB.toFixed(2)}%</td>
                    <td className="py-2 pr-3">{s.E4_CatBoost.toFixed(2)}%</td>
                    <td className="py-2 pr-3">{s.AAYC_lam1.toFixed(2)}%</td>
                    <td className="py-2 font-semibold text-emerald-700">{s.E6_AAYC_v2.toFixed(2)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Stress Test B + Crop Suitability Popularity Check */}
      <div className="grid gap-5 lg:grid-cols-2">
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <h3 className="mb-1 text-base font-semibold">Stress Test B — Top-20% Extreme Weather</h3>
          <p className="mb-3 text-xs text-slate-500">
            n = {data.stress_test_b_top20_ood.n_ood} rows · mean λ in-dist = {data.stress_test_b_top20_ood.mean_lambda_indist} vs extreme = {data.stress_test_b_top20_ood.mean_lambda_ood}
          </p>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-slate-200 text-xs uppercase text-slate-500">
                <tr>
                  <th className="py-2 pr-3">Model</th>
                  <th className="py-2 pr-3">OOD RMSE</th>
                  <th className="py-2">OOD Macro nRMSE</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {data.stress_test_b_top20_ood.models.map((m) => (
                  <tr key={m.model} className={m.model.startsWith('E6_') ? 'bg-emerald-50/70 font-medium' : ''}>
                    <td className="py-2 pr-3">{m.model}</td>
                    <td className="py-2 pr-3">{m.ood_RMSE.toFixed(3)}</td>
                    <td className="py-2">{m.ood_macro_nRMSE_pct !== null ? `${m.ood_macro_nRMSE_pct.toFixed(2)}%` : '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="rounded-2xl border border-amber-200 bg-amber-50/60 p-5 shadow-sm">
          <div className="mb-1 flex items-center gap-2 text-amber-900">
            <ShieldCheck className="h-5 w-5" />
            <h3 className="text-base font-semibold">Crop Suitability vs. Popularity Baseline</h3>
          </div>
          <p className="mb-3 text-xs text-amber-900/90">{data.crop_suitability_vs_popularity_baseline.note}</p>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-amber-200 text-xs uppercase text-amber-900/70">
                <tr>
                  <th className="py-2 pr-3">Model</th>
                  <th className="py-2 pr-3">NDCG@3</th>
                  <th className="py-2 pr-3">NDCG@5</th>
                  <th className="py-2">PR-AUC</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-amber-100">
                {data.crop_suitability_vs_popularity_baseline.models.map((m) => (
                  <tr key={m.model} className={m.model === 'Global_Popularity_Baseline' ? 'font-semibold text-amber-950' : ''}>
                    <td className="py-2 pr-3">{m.model}</td>
                    <td className="py-2 pr-3">{m['NDCG@3'].toFixed(3)}</td>
                    <td className="py-2 pr-3">{m['NDCG@5'].toFixed(3)}</td>
                    <td className="py-2">{m.PR_AUC.toFixed(3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Expandable SHAP & Validation Gallery */}
      <div className="rounded-2xl border border-slate-200 bg-white shadow-sm">
        <button
          onClick={() => setGalleryOpen((o) => !o)}
          className="flex w-full items-center justify-between px-5 py-4 text-left font-semibold text-slate-800 hover:bg-slate-50"
        >
          <span>SHAP & Validation Figure Gallery ({FIGURES.length} charts)</span>
          {galleryOpen ? <ChevronUp className="h-5 w-5" /> : <ChevronDown className="h-5 w-5" />}
        </button>
        {galleryOpen && (
          <div className="grid gap-5 border-t border-slate-100 p-5 md:grid-cols-2">
            {FIGURES.map((fig) => (
              <figure key={fig.file} className="overflow-hidden rounded-xl border border-slate-200 bg-slate-50">
                <img
                  src={`${API_BASE}/figures/${fig.file}`}
                  alt={fig.title}
                  className="w-full bg-white object-contain"
                  loading="lazy"
                />
                <figcaption className="px-3 py-2 text-xs font-medium text-slate-700">{fig.title}</figcaption>
              </figure>
            ))}
          </div>
        )}
      </div>
    </div>
  )
}
