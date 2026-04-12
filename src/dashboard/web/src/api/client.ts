// Typed API client for the PRISM dashboard backend

import type {
  PortfolioSummary,
  PortfolioHistoryPoint,
  Position,
  BenchmarkPoint,
  RegimeCurrent,
  RegimeHistoryPoint,
  SignalLatest,
  RiskStatus,
  DataFreshnessItem,
  Alert,
  HealthCheck,
  AppConfig,
} from '../types/api';

const BASE = '/api';

async function fetchJSON<T>(path: string): Promise<T> {
  const res = await fetch(`${BASE}${path}`);
  if (!res.ok) throw new Error(`API ${res.status}: ${path}`);
  return res.json();
}

// Portfolio
export const fetchPortfolioSummary = () => fetchJSON<PortfolioSummary>('/portfolio/summary');
export const fetchPortfolioHistory = () => fetchJSON<PortfolioHistoryPoint[]>('/portfolio/history');
export const fetchPositions = () => fetchJSON<Position[]>('/portfolio/positions');
export const fetchBenchmark = () => fetchJSON<BenchmarkPoint[]>('/portfolio/benchmark');

// Regime
export const fetchRegimeCurrent = () => fetchJSON<RegimeCurrent>('/regime/current');
export const fetchRegimeHistory = () => fetchJSON<RegimeHistoryPoint[]>('/regime/history');

// Signals
export const fetchSignalsLatest = () => fetchJSON<SignalLatest[]>('/signals/latest');
export const fetchSignalHistory = (symbol: string) =>
  fetchJSON<Array<{ date: string; forecast: number; weight: number; regime_state: string }>>(
    `/signals/history?symbol=${symbol}`
  );

// Risk
export const fetchRiskStatus = () => fetchJSON<RiskStatus>('/risk/status');
export const fetchRiskHistory = () =>
  fetchJSON<Array<{ timestamp: string; overall_status: string; nav: number; drawdown: number }>>(
    '/risk/history'
  );
export const fetchDataFreshness = () => fetchJSON<DataFreshnessItem[]>('/risk/data-freshness');
export const fetchAlerts = () => fetchJSON<Alert[]>('/risk/alerts');

// Meta
export const fetchHealth = () => fetchJSON<HealthCheck>('/health');
export const fetchConfig = () => fetchJSON<AppConfig>('/config');
