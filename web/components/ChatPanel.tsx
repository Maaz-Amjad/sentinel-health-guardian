"use client";

import { useRef, useState } from "react";
import { describe, streamChat } from "@/lib/api";
import type { ChatEvent, Connection } from "@/lib/types";
import { Badge, Button, Card, Code, Notice } from "./ui";

type Turn = { question: string; events: ChatEvent[]; done: boolean };

function text(event: ChatEvent, key: string): string {
  const value = event[key];
  return typeof value === "string" ? value : "";
}

function TurnView({ turn }: { turn: Turn }) {
  const route = turn.events.find((e) => e.event === "route");
  const result = turn.events.find((e) => e.event === "tool_result");
  const answer = turn.events.find((e) => e.event === "answer");
  const data = (result?.data ?? {}) as Record<string, unknown>;
  const sql = typeof data.sql === "string" ? data.sql : null;
  return (
    <div className="space-y-2">
      <p className="text-sm font-medium">{turn.question}</p>
      <div className="flex flex-wrap gap-2 text-xs">
        {route ? (
          <>
            <Badge tone="info">{text(route, "tool")}</Badge>
            <Badge>{text(route, "how") === "model" ? "chosen by the model" : "chosen by similarity (no model)"}</Badge>
          </>
        ) : null}
        {result ? <Badge tone={text(result, "status") === "ok" ? "good" : "warn"}>{text(result, "status")}</Badge> : null}
        {!turn.done ? <Badge tone="neutral">working…</Badge> : null}
      </div>
      {sql ? <Code>{sql}</Code> : null}
      {answer ? (
        <p className="rounded-lg bg-slate-100 p-3 text-sm dark:bg-slate-800" aria-live="polite">
          {text(answer, "text")}
        </p>
      ) : null}
    </div>
  );
}

export function ChatPanel({ conn, connected }: { conn: Connection; connected: boolean }) {
  const [message, setMessage] = useState("");
  const [turns, setTurns] = useState<Turn[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const abort = useRef<AbortController | null>(null);

  async function send() {
    const question = message.trim();
    if (!question || busy) return;
    setMessage("");
    setBusy(true);
    setError(null);
    setTurns((all) => [...all, { question, events: [], done: false }]);
    abort.current = new AbortController();
    try {
      for await (const event of streamChat(conn, question, abort.current.signal)) {
        setTurns((all) => {
          const copy = [...all];
          const last = copy[copy.length - 1];
          copy[copy.length - 1] = { ...last, events: [...last.events, event], done: event.event === "done" };
          return copy;
        });
      }
    } catch (problem) {
      setError(describe(problem));
    } finally {
      setTurns((all) => all.map((t) => ({ ...t, done: true })));
      setBusy(false);
    }
  }

  return (
    <div className="space-y-4">
      <Card title="Ask Sentinel">
        <form
          className="flex gap-2"
          onSubmit={(event) => {
            event.preventDefault();
            void send();
          }}
        >
          <label className="sr-only" htmlFor="chat-message">
            Message
          </label>
          <input
            id="chat-message"
            value={message}
            onChange={(event) => setMessage(event.target.value)}
            maxLength={1000}
            placeholder="e.g. Which server has the highest memory usage?"
            className="flex-1 rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-900"
          />
          <Button type="submit" disabled={!connected || busy || !message.trim()}>
            Send
          </Button>
        </form>
        <p className="mt-2 text-xs text-slate-500">
          Chat can read logs, search runbooks, answer database questions and request a simulated fix. It cannot approve
          anything.
        </p>
        {error ? <div className="mt-3"><Notice tone="error">{error}</Notice></div> : null}
      </Card>
      <div className="space-y-4">
        {[...turns].reverse().map((turn, index) => (
          <Card key={`${turns.length - index}-${turn.question}`} title={`Message ${turns.length - index}`}>
            <TurnView turn={turn} />
          </Card>
        ))}
      </div>
    </div>
  );
}
