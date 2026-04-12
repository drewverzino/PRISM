// TypeScript interfaces matching the FastAPI Pydantic models

export interface Position {
  symbol: string;
  weight: number;
  forecast: number;
  direction: 'LONG' | 'SHORT' | 'FLAT';
  trade: number;
}

export interface PortfolioSummary {
  rebalance_date: string | null;
  nav: number | null;
  drawdown: number | null;
  cumulative_return: number | null;
  rolling_13w_sharpe: number | null;
  weekly_return: number | null;
  gross_exposure: number | null;
  net_exposure: number | null;
  regime_state: string | null;
  positions: Position[];
}

export interface PortfolioHistoryPoint {
  date: string;
  nav: number | null;
  drawdown: number | null;
  weekly_return: number | null;
  sharpe: number | null;
  gross_exposure: number | null;
}

export interface BenchmarkPoint {
  date: string;
  nav: number;
}

export interface RegimeCurrent {
  dominant_regime: string | null;
  exposure_scalar: number | null;
  p_trending: number | null;
  p_choppy: number | null;
  p_stress: number | null;
  tf_phi: number | null;
  ct_phi: number | null;
  fc_phi: number | null;
  bocpd_pi_t: number | null;
}

export interface RegimeHistoryPoint {
  date: string;
  dominant_regime: string | null;
  p_trending: number | null;
  p_choppy: number | null;
  p_stress: number | null;
  tf_phi: number | null;
  ct_phi: number | null;
  fc_phi: number | null;
  exposure_scalar: number | null;
  bocpd_pi_t: number | null;
}

export interface SignalLatest {
  symbol: string;
  net_forecast: number | null;
  tf_ic: number | null;
  ct_ic: number | null;
  fc_ic: number | null;
}

export interface MonitorFlag {
  name: string;
  status: 'GREEN' | 'YELLOW' | 'RED';
  value: string;
  message: string;
}

export interface RiskStatus {
  timestamp: string | null;
  overall_status: 'GREEN' | 'YELLOW' | 'RED';
  nav: number | null;
  drawdown: number | null;
  rolling_sharpe: number | null;
  regime_state: string | null;
  kill_switch_active: boolean;
  weeks_logged: number;
  flags: MonitorFlag[];
}

export interface DataFreshnessItem {
  source: string;
  symbol: string | null;
  last_date: string;
  days_stale: number;
  status: 'GREEN' | 'YELLOW' | 'RED';
}

export interface Alert {
  timestamp: string;
  alert_type: string;
  payload: Record<string, unknown>;
}

export interface HealthCheck {
  status: string;
  paper_trade_db: boolean;
  monitor_db: boolean;
  prism_db: boolean;
}

export interface AppConfig {
  symbols: string[];
  starting_nav: number;
  vol_target: number;
  rebalance_day: string;
}
