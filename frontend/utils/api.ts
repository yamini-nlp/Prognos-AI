const API_BASE = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000';
const DEFAULT_TIMEOUT_MS = 60000;
const HEALTH_TIMEOUT_MS = 30000;

export type Task = 'readmission' | 'los_band' | 'specialty';
export type ModelType = 'baseline' | 'groq' | 'hybrid';
export type ExplainMethod = 'tfidf' | 'shap';

export interface TabularFeatures {
  age?: number; gender?: number; hr?: number; sbp?: number; dbp?: number;
  rr?: number; spo2?: number; temp?: number; n_comorbidities?: number;
  n_meds?: number; prior_admissions?: number;
}

export interface PredictRequest {
  note: string; task: Task; model_type: ModelType; tabular?: TabularFeatures;
  explain_method?: ExplainMethod;
}

export interface TokenSpan {
  token: string; score: number; highlighted: boolean; direction?: string;
}

export interface KeyPhrase {
  phrase: string; score: number; explanation: string;
}

export interface Explanation {
  token_spans: TokenSpan[]; key_phrases: KeyPhrase[];
  summary: string; risk_factors: string[]; protective_factors: string[];
}

export interface PredictionResponse {
  task: string; model_type: string; prediction_index: number;
  prediction_label: string; confidence: number; probabilities: number[];
  class_labels: string[]; explanation: Explanation | null;
  metadata: { reasoning: string; risk_factors: string[]; protective_factors: string[]; raw_confidence: number; } | null;
}

export interface ModelStatus {
  [task: string]: { baseline: boolean; groq: boolean; hybrid: boolean; };
}

async function request<T>(path: string, options?: RequestInit, timeoutMs: number = DEFAULT_TIMEOUT_MS): Promise<T> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, {
      headers: { 'Content-Type': 'application/json' },
      ...options,
      signal: controller.signal,
    });
  } catch (e) {
    if (e instanceof Error && e.name === 'AbortError') {
      throw new Error('Request timed out while waiting for the API');
    }
    throw new Error('Could not reach the API (server asleep, offline, or blocked by CORS)');
  } finally {
    clearTimeout(timer);
  }
  if (!res.ok) {
    const error = await res.json().catch(() => ({ detail: res.statusText }));
    const detail = error?.detail;
    if (Array.isArray(detail)) {
      const messages = detail
        .map((d: { loc?: unknown[]; msg?: string }) => {
          const field = Array.isArray(d?.loc) ? d.loc.filter(p => p !== 'body').join('.') : '';
          return field ? `${field}: ${d?.msg ?? 'invalid value'}` : d?.msg ?? 'invalid value';
        })
        .join('; ');
      throw new Error(messages || `Request failed: ${res.status}`);
    }
    throw new Error(typeof detail === 'string' && detail ? detail : `Request failed: ${res.status}`);
  }
  return res.json();
}

export const api = {
  predict: (body: PredictRequest) =>
    request<PredictionResponse>('/predict', { method: 'POST', body: JSON.stringify(body) }),
  explain: (body: { note: string; task: Task; model_type: ModelType; tabular?: TabularFeatures; explain_method?: ExplainMethod }) =>
    request('/explain', { method: 'POST', body: JSON.stringify(body) }),
  train: (body: { tasks?: string[]; n_samples?: number; force_regenerate?: boolean }) =>
    request('/train', { method: 'POST', body: JSON.stringify(body) }),
  health: () =>
    request<{ status: string; model_status: ModelStatus }>('/health', undefined, HEALTH_TIMEOUT_MS),
  sampleNote: (specialty?: string) =>
    request<{ note: string; specialty: string }>(`/sample-note${specialty ? `?specialty=${encodeURIComponent(specialty)}` : ''}`),
  modelStatus: () => request<ModelStatus>('/models/status', undefined, HEALTH_TIMEOUT_MS),
};
