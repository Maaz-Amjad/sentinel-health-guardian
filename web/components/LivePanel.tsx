"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { describe, request } from "@/lib/api";
import { FINISHED, type Connection, type Incident, type Scenario } from "@/lib/types";
import { IncidentDetail } from "./IncidentDetail";
import { Button, Card, Notice } from "./ui";

const POLL_MS = 1500;

export function LivePanel({ conn, connected }: { conn: Connection; connected: boolean }) {
  const [incident, setIncident] = useState<Incident | null>(null);
  const [incidentId, setIncidentId] = useState<string | null>(null);
  const [scenarios, setScenarios] = useState<Scenario[]>([]);
  const [scenario, setScenario] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [note, setNote] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);

  const refresh = useCallback(
    async (id: string) => {
      try {
        const body = await request<Incident>(conn, `/incidents/${id}`);
        setIncident(body);
        setError(null);
        if (!FINISHED.includes(body.status) && body.status !== "interrupted" && body.status !== "awaiting_approval") {
          timer.current = setTimeout(() => void refresh(id), POLL_MS);
        } else if (body.status === "awaiting_approval") {
          timer.current = setTimeout(() => void refresh(id), POLL_MS * 2);
        }
      } catch (problem) {
        setError(describe(problem));
      }
    },
    [conn],
  );

  useEffect(() => () => {
    if (timer.current) clearTimeout(timer.current);
  }, []);

  useEffect(() => {
    if (!connected || !conn.approverKey) {
      setScenarios([]);
      return;
    }
    request<Scenario[]>(conn, "/admin/scenarios")
      .then((list) => {
        setScenarios(list);
        setScenario((current) => current || list[0]?.scenario_id || "");
      })
      .catch(() => setScenarios([])); // admin is off or the key is not an approver key
  }, [conn, connected]);

  async function act(work: () => Promise<void>) {
    setBusy(true);
    setError(null);
    setNote(null);
    try {
      await work();
    } catch (problem) {
      setError(describe(problem));
    } finally {
      setBusy(false);
    }
  }

  const start = () =>
    act(async () => {
      if (timer.current) clearTimeout(timer.current);
      if (scenario) {
        await request(conn, `/admin/scenarios/${scenario}`, { method: "POST" });
        setNote(`Scenario ${scenario} is set up.`);
      }
      const started = await request<{ incident_id: string }>(conn, "/incidents", { method: "POST" });
      setIncidentId(started.incident_id);
      setIncident(null);
      await refresh(started.incident_id);
    });

  const decide = (decision: "approve" | "reject") =>
    act(async () => {
      if (!incidentId) return;
      await request(conn, `/incidents/${incidentId}/approval`, { method: "POST", body: { decision } });
      await refresh(incidentId);
    });

  const resume = () =>
    act(async () => {
      if (!incidentId) return;
      await request(conn, `/incidents/${incidentId}/resume`, { method: "POST" });
      await refresh(incidentId);
    });

  const waiting = incident?.status === "awaiting_approval" ? incident.pending_approval : null;
  const keyProblem = error?.startsWith("401");

  return (
    <div className="space-y-4">
      <Card title="Run an incident">
        <div className="flex flex-wrap items-end gap-3">
          {scenarios.length > 0 ? (
            <label className="text-sm">
              <span className="mb-1 block text-slate-600 dark:text-slate-400">Simulated outage</span>
              <select
                value={scenario}
                onChange={(event) => setScenario(event.target.value)}
                className="rounded-lg border border-slate-300 bg-white px-2 py-1.5 text-sm dark:border-slate-700 dark:bg-slate-900"
              >
                {scenarios.map((s) => (
                  <option key={s.scenario_id} value={s.scenario_id}>
                    {s.scenario_id}: {s.label}
                  </option>
                ))}
              </select>
            </label>
          ) : null}
          <Button onClick={start} disabled={!connected || busy}>
            {scenarios.length > 0 ? "Set up scenario and start" : "Start incident"}
          </Button>
          {incident?.status === "interrupted" ? (
            <Button tone="quiet" onClick={resume} disabled={busy}>
              Resume
            </Button>
          ) : null}
        </div>
        {!connected ? <p className="mt-2 text-sm text-slate-500">Connect first (top of the page).</p> : null}
        {scenarios.length === 0 && connected ? (
          <p className="mt-2 text-xs text-slate-500">
            Scenario setup needs the approver key and the API option api.enable_admin. Without it, the incident runs
            on the data the server was started with.
          </p>
        ) : null}
        {note ? <div className="mt-3"><Notice tone="info">{note}</Notice></div> : null}
        {error ? (
          <div className="mt-3">
            <Notice tone="error">{keyProblem ? "The API key was not accepted." : error}</Notice>
          </div>
        ) : null}
      </Card>

      {waiting ? (
        <Card title="A human must decide">
          <p className="text-sm">
            The agents want to run <code className="font-mono">{waiting.command}</code> on {waiting.server_id} (
            {waiting.risk} risk). {waiting.reason}
          </p>
          {conn.approverKey ? (
            <div className="mt-3 flex gap-2">
              <Button onClick={() => decide("approve")} disabled={busy}>
                Approve
              </Button>
              <Button tone="danger" onClick={() => decide("reject")} disabled={busy}>
                Reject
              </Button>
            </div>
          ) : (
            <p className="mt-2 text-sm text-amber-800 dark:text-amber-300">
              Enter the approver key at the top of the page to approve or reject.
            </p>
          )}
        </Card>
      ) : null}

      {incident ? <IncidentDetail incident={incident} /> : null}
    </div>
  );
}
