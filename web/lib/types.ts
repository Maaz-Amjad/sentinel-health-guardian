export type Anomaly = {
  server_id: string;
  hostname: string;
  kind: string;
  value: number;
  limit: number;
  score: number;
};

export type Attempt = {
  attempt: number;
  command: string;
  server_id: string;
  status: string;
  outcome: string;
};

export type Incident = {
  incident_id: string;
  status: string; // running | awaiting_approval | resolved | escalated | no_anomaly | interrupted
  reason: string | null;
  server_id: string | null;
  attempt: number | null;
  llm_calls: number | null;
  failure: string | null;
  summary: string | null;
  anomalies: Anomaly[];
  investigation: {
    question: string | null;
    status: string | null;
    sql: string | null;
    answer: string | null;
    rows: unknown[][];
  } | null;
  diagnosis: {
    category: string;
    root_cause: string;
    source: string;
    actionable: boolean;
    cited_passages: string[];
  } | null;
  proposal: { command: string; server_id: string; runbook_id: string; reason: string; risk: string } | null;
  execution: { status: string; rule: string | null; message: string | null; output: string | null } | null;
  verification: { passed: boolean; remaining: string[]; cleared: string[]; new: string[] } | null;
  attempts: Attempt[];
  events: string[];
  queries: { step: string; sql: string; question?: string }[];
  pending_approval: { command: string; server_id: string; risk: string; reason: string } | null;
};

export type Scenario = { scenario_id: string; server_id: string; label: string };

export type ChatEvent = { event: string; [key: string]: unknown };

export type Recording = {
  name: string;
  title: string;
  note: string;
  incident: Incident;
};

export type Connection = { baseUrl: string; apiKey: string; approverKey: string };

export const FINISHED = ["resolved", "escalated", "no_anomaly"];
