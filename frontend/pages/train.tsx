import { useState, useEffect, useCallback, useRef } from 'react';
import { useRouter } from 'next/router';
import Head from 'next/head';
import { Loader2, CheckCircle2, Circle, RefreshCw, ArrowRight, AlertTriangle } from 'lucide-react';
import { api, ModelStatus } from '../utils/api';
import { Navbar } from '../components/Navbar';

const API_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';

const TASK_LABELS: Record<string, string> = {
  readmission: 'Readmission Risk',
  los_band: 'Length of Stay',
  specialty: 'Medical Specialty',
};

const MODEL_DESCRIPTIONS = [
  {
    name: 'Baseline (×3 tasks)',
    detail: 'TF-IDF (up to 20k features, 1–3-grams) + class-balanced Logistic Regression',
    time: 'Seconds',
  },
  {
    name: 'Hybrid (×3 tasks)',
    detail: 'TF-IDF (up to 15k features) concatenated with 18 engineered vitals/demographic features',
    time: 'Seconds',
  },
  {
    name: 'Groq LLM',
    detail: 'Hosted GPT-OSS 120B via the Groq API; there is no training step',
    time: 'No training',
  },
];

type StatusState = 'loading' | 'ready' | 'error';

const MAX_STATUS_ATTEMPTS = 30;
const STATUS_RETRY_MS = 6000;
const MAX_POLLS = 60;

const sleep = (ms: number) => new Promise<void>(resolve => setTimeout(resolve, ms));

export default function TrainPage() {
  const router = useRouter();
  const [status, setStatus] = useState<ModelStatus | null>(null);
  const [statusState, setStatusState] = useState<StatusState>('loading');
  const [statusError, setStatusError] = useState('');
  const [attempt, setAttempt] = useState(0);
  const [reloadKey, setReloadKey] = useState(0);
  const [training, setTraining] = useState(false);
  const [nSamples, setNSamples] = useState(1200);
  const [forceRegenerate, setForceRegenerate] = useState(false);
  const [message, setMessage] = useState('');
  const [trainError, setTrainError] = useState('');
  const [pollSession, setPollSession] = useState(0);
  const [origin, setOrigin] = useState('');
  const hasStatus = useRef(false);

  useEffect(() => {
    setOrigin(window.location.origin);
  }, []);

  const fetchStatus = useCallback(async (): Promise<boolean> => {
    try {
      const data = await api.health();
      hasStatus.current = true;
      setStatus(data.model_status);
      setStatusState('ready');
      setStatusError('');
      return true;
    } catch (e) {
      setStatusError(e instanceof Error ? e.message : 'Request failed');
      return false;
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    const run = async () => {
      if (hasStatus.current) {
        await fetchStatus();
        return;
      }
      setStatusState('loading');
      for (let i = 1; i <= MAX_STATUS_ATTEMPTS; i++) {
        if (cancelled) return;
        setAttempt(i);
        if (await fetchStatus()) return;
        if (i < MAX_STATUS_ATTEMPTS) await sleep(STATUS_RETRY_MS);
      }
      if (!cancelled) setStatusState('error');
    };
    run();
    return () => { cancelled = true; };
  }, [fetchStatus, reloadKey]);

  useEffect(() => {
    if (pollSession === 0) return;
    let polls = 0;
    const interval = setInterval(() => {
      polls += 1;
      if (polls > MAX_POLLS) {
        clearInterval(interval);
        return;
      }
      fetchStatus();
    }, 3000);
    return () => clearInterval(interval);
  }, [pollSession, fetchStatus]);

  const handleRefresh = () => {
    if (!hasStatus.current) setStatusState('loading');
    setReloadKey(k => k + 1);
  };

  const handleTrain = async () => {
    setTraining(true);
    setMessage('');
    setTrainError('');
    try {
      await api.train({ n_samples: nSamples, force_regenerate: forceRegenerate });
      setMessage('Training started in the background. This page checks status every 3 seconds for up to 3 minutes; use Refresh afterwards.');
      setPollSession(n => n + 1);
    } catch (e) {
      setTrainError(e instanceof Error ? e.message : 'Could not start training.');
    } finally {
      setTraining(false);
    }
  };

  const allTrained = status && Object.values(status).every(s => s.baseline && s.hybrid);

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

              {message && (
                <div className="rounded-xl px-4 py-3.5 flex items-start gap-3 bg-success-pale border border-emerald-200" role="status">
                  <CheckCircle2 className="w-4 h-4 flex-shrink-0 mt-0.5 text-success" />
                  <p className="text-emerald-800 text-[13px]">{message}</p>
                </div>
              )}

              {trainError && (
                <div className="rounded-xl px-4 py-3.5 flex items-start gap-3 bg-danger-pale border border-rose-200" role="alert">
                  <AlertTriangle className="w-4 h-4 flex-shrink-0 mt-0.5 text-danger" />
                  <p className="text-rose-800 text-[13px]">{trainError}</p>
                </div>
              )}

              <div className="card p-5">
                <div className="flex items-center justify-between mb-5">
                  <div>
                    <p className="section-label mb-1">Current Status</p>
                    <p className="card-heading">Model Availability</p>
                  </div>
                  <button onClick={handleRefresh} className="btn-secondary flex items-center gap-1.5 text-xs px-3 py-1.5">
                    <RefreshCw className="w-3.5 h-3.5" />
                    Refresh
                  </button>
                </div>

                {status ? (
                  <>
                    <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                      {Object.entries(status).map(([task, s]) => (
                        <div key={task} className="rounded-xl p-4 bg-surface border border-border">
                          <p className="text-gray-700 font-semibold text-[13px] mb-2.5 capitalize">
                            {TASK_LABELS[task] || task}
                          </p>
                          <div className="space-y-2">
                            {Object.entries(s).map(([model, ready]) => (
                              <div key={model} className="flex items-center justify-between">
                                <span className="text-muted text-[12.5px] capitalize">{model}</span>
                                <div className="status-badge" role="status" aria-label={ready ? `${model} model is ready` : `${model} model is untrained`}>
                                  {ready
                                    ? <CheckCircle2 className="w-3.5 h-3.5 text-success" aria-hidden="true" />
                                    : <Circle className="w-3.5 h-3.5 text-gray-300" aria-hidden="true" />}
                                  <span className={ready ? 'status-text-ready' : 'status-text-pending'}>
                                    {ready ? 'Ready' : 'Untrained'}
                                  </span>
                                </div>
                              </div>
                            ))}
                          </div>
                        </div>
                      ))}
                    </div>
                    {statusError && (
                      <p className="text-muted text-[12px] mt-3">Last refresh failed: {statusError}</p>
                    )}
                  </>
                ) : statusState === 'error' ? (
                  <div className="rounded-xl p-4 bg-danger-pale border border-rose-200 flex items-start gap-3" role="alert">
                    <AlertTriangle className="w-4 h-4 flex-shrink-0 mt-0.5 text-danger" />
                    <div>
                      <p className="text-rose-800 text-[13px] font-semibold">Could not load model status</p>
                      <p className="text-rose-800 text-[12.5px] mt-1">{statusError || 'Request failed'}</p>
                      <p className="text-rose-800 text-[12px] mt-2 font-mono break-all">
                        Calling {API_URL}/health
                      </p>
                      {origin && (
                        <p className="text-rose-800 text-[12px] mt-1 font-mono break-all">
                          This page's origin: {origin}
                        </p>
                      )}
                      <p className="text-rose-800 text-[12.5px] mt-3">
                        <a
                          href={`${API_URL}/health`}
                          target="_blank"
                          rel="noreferrer"
                          className="underline font-semibold"
                        >
                          Open the health URL in a new tab
                        </a>
                      </p>
                      <p className="text-rose-800 text-[12.5px] mt-2 leading-relaxed">
                        If that tab shows JSON containing "healthy", the backend is running and the browser is blocking the request: add this page's origin to ALLOWED_ORIGINS on the backend. If it shows an error or a loading page, the backend is asleep or has crashed. If the address cannot be found, NEXT_PUBLIC_API_URL points to the wrong place.
                      </p>
                      <button onClick={handleRefresh} className="btn-secondary text-xs px-3 py-1.5 mt-3">
                        Try again
                      </button>
                    </div>
                  </div>
                ) : (
                  <div className="flex items-center gap-2 py-4 text-clinical-400">
                    <Loader2 className="w-4 h-4 animate-spin" />
                    <span className="text-[13px]">
                      Checking status... attempt {attempt} of {MAX_STATUS_ATTEMPTS}. If the backend was idle, waking it can take a few minutes.
                    </span>
                  </div>
                )}

                {allTrained && (
                  <div className="mt-4 flex items-center justify-between p-4 rounded-xl bg-success-pale border border-emerald-200">
                    <div className="flex items-center gap-2">
                      <CheckCircle2 className="w-4 h-4 text-success" />
                      <span className="text-emerald-800 text-[13px] font-semibold">All models trained and ready</span>
                    </div>
                    <button onClick={() => router.push('/predict')} className="btn-primary text-xs px-3.5 py-1.5">
                      Go to Predict <ArrowRight className="w-3.5 h-3.5" />
                    </button>
                  </div>
                )}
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
              </div>
            </div>

            <div className="space-y-4">
              <div className="card p-5">
                <p className="section-label mb-4">What Gets Trained</p>
                <div className="space-y-4">
                  {MODEL_DESCRIPTIONS.map(m => (
                    <div key={m.name} className="pb-4 border-b border-clinical-100">
                      <div className="flex items-center justify-between mb-1.5">
                        <p className="text-ink font-semibold text-[13px]">{m.name}</p>
                        <span className="tag tag-gray text-[11px]">{m.time}</span>
                      </div>
                      <p className="text-muted text-xs leading-relaxed">{m.detail}</p>
                    </div>
                  ))}
                </div>
              </div>

              <div className="card p-5 bg-brand-pale border border-brand-border">
                <p className="text-brand font-bold text-[13px] mb-1.5">
                  <span aria-hidden="true">💡</span> Quick Start Tip
                </p>
                <p className="text-brand-light text-[12.5px] leading-relaxed">
                  The Groq model needs no training. Train the Baseline and Hybrid models to compare them against it.
                </p>
              </div>
            </div>
          </div>
        </div>
      </div>
    </>
  );
}
