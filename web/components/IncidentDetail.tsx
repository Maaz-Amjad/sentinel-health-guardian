import type { Incident } from "@/lib/types";
import { Badge, Card, Code, statusTone } from "./ui";

const MAX_CALLS = 8;

function anomalyText(a: Incident["anomalies"][number]): string {
  return a.kind === "error_rate"
    ? `${a.value} errors in the newest window (typically ${a.limit})`
    : `${a.kind} at ${a.value} (threshold ${a.limit})`;
}

/** One incident, as returned by the API or as recorded. Read-only. */
export function IncidentDetail({ incident, visibleEvents }: { incident: Incident; visibleEvents?: number }) {
  const events = visibleEvents === undefined ? incident.events : incident.events.slice(0, visibleEvents);
  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <Card
        title="Incident"
        aside={<Badge tone={statusTone(incident.status)}>{incident.status.replace("_", " ")}</Badge>}
      >
        <dl className="grid grid-cols-[8rem_1fr] gap-y-1 text-sm">
          <dt className="text-slate-500">ID</dt>
          <dd className="break-all font-mono text-xs">{incident.incident_id}</dd>
          <dt className="text-slate-500">Server</dt>
          <dd>{incident.server_id ?? "none"}</dd>
          <dt className="text-slate-500">Attempt</dt>
          <dd>{incident.attempt ?? "-"}</dd>
          <dt className="text-slate-500">Model calls</dt>
          <dd>
            {incident.llm_calls ?? 0} of {MAX_CALLS}
          </dd>
          {incident.reason ? (
            <>
              <dt className="text-slate-500">Outcome</dt>
              <dd>{incident.reason}</dd>
            </>
          ) : null}
          {incident.failure ? (
            <>
              <dt className="text-slate-500">Failure</dt>
              <dd className="text-red-700 dark:text-red-300">{incident.failure} (it can be resumed)</dd>
            </>
          ) : null}
        </dl>
      </Card>

      <Card title="Timeline">
        {events.length === 0 ? (
          <p className="text-sm text-slate-500">Nothing yet.</p>
        ) : (
          <ol className="space-y-1 text-sm" aria-live="polite">
            {events.map((event, index) => (
              <li key={`${index}-${event}`} className="flex gap-2">
                <span className="w-5 shrink-0 text-right text-slate-400">{index + 1}</span>
                <span>{event}</span>
              </li>
            ))}
          </ol>
        )}
      </Card>

      <Card title="What the monitor saw">
        {incident.summary ? <p className="mb-2 text-sm">{incident.summary}</p> : null}
        {incident.anomalies.length === 0 ? (
          <p className="text-sm text-slate-500">No anomalies.</p>
        ) : (
          <ul className="space-y-1 text-sm">
            {incident.anomalies.map((a) => (
              <li key={`${a.server_id}-${a.kind}`}>
                <span className="font-medium">
                  {a.server_id} ({a.hostname})
                </span>
                : {anomalyText(a)}
              </li>
            ))}
          </ul>
        )}
      </Card>

      <Card title="Diagnosis">
        {incident.diagnosis ? (
          <div className="space-y-2 text-sm">
            <div className="flex flex-wrap gap-2">
              <Badge tone={incident.diagnosis.actionable ? "good" : "warn"}>
                {incident.diagnosis.category.replaceAll("_", " ")}
              </Badge>
              <Badge tone={incident.diagnosis.source === "model" ? "info" : "neutral"}>
                {incident.diagnosis.source === "model" ? "model" : "rule-based (never acted on)"}
              </Badge>
            </div>
            <p>{incident.diagnosis.root_cause}</p>
            {incident.diagnosis.cited_passages.length > 0 ? (
              <p className="text-xs text-slate-500">Cites {incident.diagnosis.cited_passages.join(", ")}</p>
            ) : null}
          </div>
        ) : (
          <p className="text-sm text-slate-500">Not diagnosed yet.</p>
        )}
      </Card>

      <Card title="Fix attempts">
        {incident.proposal ? (
          <p className="mb-2 text-sm">
            Proposed <code className="font-mono">{incident.proposal.command}</code> on {incident.proposal.server_id}{" "}
            <Badge tone={incident.proposal.risk === "low" ? "good" : incident.proposal.risk === "high" ? "bad" : "warn"}>
              {incident.proposal.risk} risk
            </Badge>
          </p>
        ) : null}
        {incident.attempts.length === 0 ? (
          <p className="text-sm text-slate-500">No command has been run.</p>
        ) : (
          <ul className="space-y-1 text-sm">
            {incident.attempts.map((a) => (
              <li key={a.attempt}>
                <span className="font-medium">#{a.attempt}</span> <code className="font-mono">{a.command}</code> on{" "}
                {a.server_id}: {a.outcome}
              </li>
            ))}
          </ul>
        )}
        {incident.execution && incident.execution.status !== "executed" ? (
          <p className="mt-2 text-sm text-amber-800 dark:text-amber-300">
            Last request: {incident.execution.status}
            {incident.execution.rule ? ` (${incident.execution.rule})` : ""}: {incident.execution.message}
          </p>
        ) : null}
        {incident.verification ? (
          <p className="mt-2 text-sm">
            Verification {incident.verification.passed ? "passed" : "failed"}
            {incident.verification.remaining.length ? `: still anomalous: ${incident.verification.remaining.join(", ")}` : ""}
          </p>
        ) : null}
      </Card>

      <Card title="Database investigation">
        {incident.investigation?.question ? (
          <div className="space-y-2 text-sm">
            <p>{incident.investigation.question}</p>
            {incident.investigation.sql ? <Code>{incident.investigation.sql}</Code> : null}
            {incident.investigation.answer ? <p className="text-slate-600 dark:text-slate-400">{incident.investigation.answer}</p> : null}
          </div>
        ) : (
          <p className="text-sm text-slate-500">Not run yet.</p>
        )}
      </Card>

      {incident.queries.length > 0 ? (
        <div className="lg:col-span-2">
          <Card title={`All SQL used (${incident.queries.length})`}>
            <details>
              <summary className="cursor-pointer text-sm text-sky-800 dark:text-sky-300">Show statements</summary>
              <div className="mt-2 space-y-2">
                {incident.queries.map((q, index) => (
                  <div key={index}>
                    <p className="mb-1 text-xs uppercase tracking-wide text-slate-500">{q.step}</p>
                    <Code>{q.sql}</Code>
                  </div>
                ))}
              </div>
            </details>
          </Card>
        </div>
      ) : null}
    </div>
  );
}
