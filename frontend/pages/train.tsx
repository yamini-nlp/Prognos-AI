import { useState } from 'react';
import { useRouter } from 'next/router';
import Head from 'next/head';
import { Loader2, CheckCircle2, ArrowRight, AlertTriangle } from 'lucide-react';
import { api } from '../utils/api';
import { Navbar } from '../components/Navbar';

const API_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

const MODELS = [
  {
    name: 'TF-IDF Baseline',
    tag: 'Needs training',
    detail: 'Text only. TF-IDF features (up to 20k, 1–3-grams) into class-balanced logistic regression, one model per task.',
  },
  {
    name: 'Hybrid',
    tag: 'Needs training',
    detail: 'Text plus vitals. TF-IDF features (up to 15k) concatenated with 18 engineered vitals and demographic features into class-balanced logistic regression, one model per task.',
  },
  {
    name: 'Groq LLM',
    tag: 'No training',
    detail: 'Hosted GPT-OSS 120B through the Groq API. It works as soon as the server has a Groq API key; there is nothing to train.',
  },
];

const STEPS = [
  'Choose how many synthetic notes to generate. 1,200 is the default and the size used for the reported results.',
  'Click Train All Models. Training starts in the background on the server and builds 6 models: baseline and hybrid for each of the 3 tasks.',
  'Wait about 1 minute. It takes a few seconds on a laptop, but the hosted server can be slower. This page does not update on its own.',
  'Open Predict, choose TF-IDF Baseline or Hybrid, and run a prediction. If it says the model is still training, wait 30 more seconds and try again.',
];

export default function TrainPage() {
  const router = useRouter();
  const [training, setTraining] = useState(false);
  const [nSamples, setNSamples] = useState(1200);
  const [forceRegenerate, setForceRegenerate] = useState(false);
  const [started, setStarted] = useState(false);
  const [trainError, setTrainError] = useState('');

  const handleTrain = async () => {
    setTraining(true);
    setStarted(false);
    setTrainError('');
    try {
      await api.train({ n_samples: nSamples, force_regenerate: forceRegenerate });
      setStarted(true);
    } catch (e) {
      setTrainError(e instanceof Error ? e.message : 'Could not start training.');
    } finally {
      setTraining(false);
    }
  };

  return (
    <>
      <Head><title>Train Models · Prognos AI</title></Head>
      <div className="bg-surface min-h-screen">
        <Navbar />

        <div className="page-container py-6">
          <div className="mb-6">
            <h1 className="page-title">
              Model Training
            </h1>
            <p className="page-subtitle">
              Train the TF-IDF baseline and hybrid models on synthetic clinical data
            </p>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
            <div className="lg:col-span-2 space-y-5">

              <div className="card p-5">
                <p className="section-label mb-1">Instructions</p>
                <p className="card-heading mb-4">How to train</p>
                <ol className="space-y-3">
                  {STEPS.map((step, i) => (
                    <li key={step} className="flex items-start gap-3">
                      <span className="w-6 h-6 rounded-full bg-brand-pale text-brand text-xs font-bold flex items-center justify-center flex-shrink-0">
                        {i + 1}
                      </span>
                      <p className="text-gray-700 text-[13px] leading-relaxed">{step}</p>
                    </li>
                  ))}
                </ol>
                <p className="text-muted text-xs leading-relaxed mt-4">
                  Storage on the hosted server is cleared whenever it redeploys, so if Predict says a model is not trained, come back here and train again.
                </p>
              </div>

              <div className="card p-5">
                <p className="section-label mb-1">Training Configuration</p>
                <p className="card-heading mb-4">Train All Models</p>

                <div className="mb-5">
                  <div className="flex items-center justify-between mb-2">
                    <label htmlFor="n-samples-slider" className="text-gray-700 text-[13px] font-semibold">
                      Synthetic samples to generate
                    </label>
                    <span className="tag tag-blue text-xs">{nSamples.toLocaleString()} notes</span>
                  </div>
                  <input
                    id="n-samples-slider"
                    type="range"
                    min={200}
                    max={5000}
                    step={100}
                    value={nSamples}
                    onChange={e => setNSamples(Number(e.target.value))}
                    className="w-full accent-brand focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-brand focus-visible:ring-offset-2 rounded-lg"
                  />
                  <div className="flex justify-between mt-1.5">
                    <span className="text-clinical-400 text-[11px]">200 — smallest dataset</span>
                    <span className="text-clinical-400 text-[11px]">5,000 — largest dataset, slower training</span>
                  </div>
                </div>

                <div className="mb-5 flex items-center gap-2">
                  <input
                    id="force-regenerate"
                    type="checkbox"
                    checked={forceRegenerate}
                    onChange={e => setForceRegenerate(e.target.checked)}
                    className="accent-brand focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-brand focus-visible:ring-offset-2 rounded"
                  />
                  <label htmlFor="force-regenerate" className="text-gray-700 text-[13px]">
                    Regenerate dataset even if a cached one exists
                  </label>
                </div>

                <p className="text-muted text-[13px] leading-relaxed mb-4">
                  Generates template-based synthetic clinical notes across 5 specialties, then trains baseline (TF-IDF + Logistic Regression) and hybrid (text + vitals) models for all 3 prediction tasks. If a dataset already exists with a different sample count, it will be regenerated automatically. Use the checkbox to force regeneration even when the count matches.
                </p>

                <button
                  onClick={handleTrain}
                  disabled={training}
                  className="btn-primary px-6 py-2.5 disabled:opacity-50 disabled:cursor-not-allowed"
                >
                  {training ? (
                    <><Loader2 className="w-4 h-4 animate-spin" />Starting training...</>
                  ) : (
                    <>Train All Models (6 total)</>
                  )}
                </button>

                {started && (
                  <div className="mt-4 rounded-xl px-4 py-3.5 flex items-center justify-between gap-3 bg-success-pale border border-emerald-200" role="status">
                    <div className="flex items-start gap-3">
                      <CheckCircle2 className="w-4 h-4 flex-shrink-0 mt-0.5 text-success" />
                      <p className="text-emerald-800 text-[13px]">
                        Training started. Wait about 1 minute, then open Predict.
                      </p>
                    </div>
                    <button onClick={() => router.push('/predict')} className="btn-primary text-xs px-3.5 py-1.5 flex-shrink-0">
                      Go to Predict <ArrowRight className="w-3.5 h-3.5" />
                    </button>
                  </div>
                )}

                {trainError && (
                  <div className="mt-4 rounded-xl px-4 py-3.5 flex items-start gap-3 bg-danger-pale border border-rose-200" role="alert">
                    <AlertTriangle className="w-4 h-4 flex-shrink-0 mt-0.5 text-danger" />
                    <div>
                      <p className="text-rose-800 text-[13px] font-semibold">Could not start training</p>
                      <p className="text-rose-800 text-[12.5px] mt-1">{trainError}</p>
                      <p className="text-rose-800 text-[12px] mt-2 font-mono break-all">Calling {API_URL}/train</p>
                    </div>
                  </div>
                )}
              </div>
            </div>

            <div className="space-y-4">
              <div className="card p-5">
                <p className="section-label mb-4">Models</p>
                <div className="space-y-4">
                  {MODELS.map(m => (
                    <div key={m.name} className="pb-4 border-b border-clinical-100">
                      <div className="flex items-center justify-between mb-1.5">
                        <p className="text-ink font-semibold text-[13px]">{m.name}</p>
                        <span className="tag tag-gray text-[11px]">{m.tag}</span>
                      </div>
                      <p className="text-muted text-xs leading-relaxed">{m.detail}</p>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </>
  );
}