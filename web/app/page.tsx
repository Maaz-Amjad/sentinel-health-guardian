"use client";

import { useEffect, useState } from "react";
import { ChatPanel } from "@/components/ChatPanel";
import { LivePanel } from "@/components/LivePanel";
import { ReplayPanel } from "@/components/ReplayPanel";
import { Badge, Button, Card, Notice } from "@/components/ui";
import { describe } from "@/lib/api";
import type { Connection } from "@/lib/types";

type Tab = "incidents" | "chat" | "replay";
const TABS: { id: Tab; label: string }[] = [
  { id: "incidents", label: "Live incidents" },
  { id: "chat", label: "Chat" },
  { id: "replay", label: "Recorded replays" },
];
const STORAGE = "sentinel-connection";

type Health = { alive: boolean; ready: boolean | null; approvals: boolean | null };

export default function Page() {
  const [tab, setTab] = useState<Tab>("replay");
  const [conn, setConn] = useState<Connection>({ baseUrl: "", apiKey: "", approverKey: "" });
  const [health, setHealth] = useState<Health | null>(null);
  const [problem, setProblem] = useState<string | null>(null);

  useEffect(() => {
    // Keys live in this tab's session storage only: they are gone when the tab closes.
    const saved = sessionStorage.getItem(STORAGE);
    if (saved) setConn(JSON.parse(saved) as Connection);
  }, []);

  async function connect() {
    setProblem(null);
    const baseUrl = conn.baseUrl.trim().replace(/\/+$/, "");   // "host:8000/" would make "//incidents"
    const clean = { ...conn, baseUrl };
    setConn(clean);
    sessionStorage.setItem(STORAGE, JSON.stringify(clean));
    try {
      const alive = await fetch(`${baseUrl}/health`);
      const ready = await fetch(`${baseUrl}/ready`);
      const body = ready.ok || ready.status === 503 ? await ready.json() : null;
      setHealth({ alive: alive.ok, ready: body ? Boolean(body.ready) : null, approvals: body ? Boolean(body.approvals_enabled) : null });
      if (tab === "replay") setTab("incidents");
    } catch (error) {
      setHealth(null);
      setProblem(`Could not reach the API: ${describe(error)}`);
    }
  }

  const connected = Boolean(health?.alive && conn.apiKey);

  return (
    <main className="mx-auto max-w-6xl space-y-5 px-4 py-6">
      <header>
        <h1 className="text-2xl font-semibold">Sentinel Health Guardian</h1>
        <p className="text-sm text-slate-600 dark:text-slate-400">
          Watches the servers, diagnoses from runbooks, proposes fixes under strict rules, and asks a human before
          anything risky. Everything here is simulated.
        </p>
      </header>

      <Card
        title="Connection"
        aside={
          health ? (
            <div className="flex gap-2">
              <Badge tone={health.alive ? "good" : "bad"}>{health.alive ? "alive" : "down"}</Badge>
              <Badge tone={health.ready ? "good" : "warn"}>{health.ready ? "ready" : "not ready"}</Badge>
              <Badge tone={health.approvals ? "good" : "neutral"}>
                {health.approvals ? "approvals on" : "approvals off"}
              </Badge>
            </div>
          ) : null
        }
      >
        <form
          className="grid gap-3 sm:grid-cols-[1.4fr_1fr_1fr_auto] sm:items-end"
          onSubmit={(event) => {
            event.preventDefault();
            void connect();
          }}
        >
          {(
            [
              ["baseUrl", "API address", "text", "http://localhost:8000 (empty: this site)"],
              ["apiKey", "API key", "password", "required for live use"],
              ["approverKey", "Approver key", "password", "optional: to approve fixes"],
            ] as const
          ).map(([field, label, type, placeholder]) => (
            <label key={field} className="text-sm">
              <span className="mb-1 block text-slate-600 dark:text-slate-400">{label}</span>
              <input
                type={type}
                value={conn[field]}
                onChange={(event) => setConn({ ...conn, [field]: event.target.value })}
                placeholder={placeholder}
                autoComplete="off"
                className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-900"
              />
            </label>
          ))}
          <Button type="submit">Connect</Button>
        </form>
        {problem ? <div className="mt-3"><Notice tone="error">{problem}</Notice></div> : null}
        {health && !health.ready ? (
          <div className="mt-3">
            <Notice tone="info">The API is running but not ready yet. It takes about half a minute to start.</Notice>
          </div>
        ) : null}
        <p className="mt-2 text-xs text-slate-500">
          The replay tab works without any connection. Keys stay in this browser tab only.
        </p>
      </Card>

      <nav aria-label="Sections" className="flex gap-1 border-b border-slate-200 dark:border-slate-800">
        {TABS.map((item) => (
          <button
            key={item.id}
            onClick={() => setTab(item.id)}
            aria-current={tab === item.id ? "page" : undefined}
            className={`-mb-px border-b-2 px-4 py-2 text-sm font-medium ${
              tab === item.id
                ? "border-sky-700 text-sky-800 dark:border-sky-400 dark:text-sky-300"
                : "border-transparent text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-100"
            }`}
          >
            {item.label}
          </button>
        ))}
      </nav>

      {tab === "incidents" ? <LivePanel conn={conn} connected={connected} /> : null}
      {tab === "chat" ? <ChatPanel conn={conn} connected={connected} /> : null}
      {tab === "replay" ? <ReplayPanel /> : null}
    </main>
  );
}
