"use client";

import { useEffect, useRef, useState } from "react";
import type { Recording } from "@/lib/types";
import { IncidentDetail } from "./IncidentDetail";
import { Button, Card, Notice } from "./ui";

type Index = { recordings: { name: string; title: string }[] };

/** Plays back an incident that was recorded earlier. Needs no server and no keys. */
export function ReplayPanel() {
  const [index, setIndex] = useState<Index | null>(null);
  const [recording, setRecording] = useState<Recording | null>(null);
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const timer = useRef<ReturnType<typeof setInterval> | null>(null);

  useEffect(() => {
    fetch("replays/index.json")
      .then((response) => (response.ok ? response.json() : Promise.reject(new Error("no index"))))
      .then((body: Index) => setIndex(body))
      .catch(() => setIndex({ recordings: [] }));
  }, []);

  useEffect(() => {
    if (!playing || !recording) return;
    timer.current = setInterval(() => {
      setStep((current) => {
        if (current >= recording.incident.events.length) {
          setPlaying(false);
          return current;
        }
        return current + 1;
      });
    }, 900);
    return () => {
      if (timer.current) clearInterval(timer.current);
    };
  }, [playing, recording]);

  async function open(name: string) {
    setProblem(null);
    try {
      const response = await fetch(`replays/${name}.json`);
      if (!response.ok) throw new Error("recording not found");
      setRecording((await response.json()) as Recording);
      setStep(0);
      setPlaying(false);
    } catch {
      setProblem("That recording could not be loaded.");
    }
  }

  const total = recording?.incident.events.length ?? 0;
  const complete = step >= total;

  return (
    <div className="space-y-4">
      <Card title="Recorded incidents">
        {index === null ? (
          <p className="text-sm text-slate-500">Loading…</p>
        ) : index.recordings.length === 0 ? (
          <p className="text-sm text-slate-500">
            No recordings are included yet. They are added when the project is packaged for the public demo.
          </p>
        ) : (
          <ul className="flex flex-wrap gap-2">
            {index.recordings.map((item) => (
              <li key={item.name}>
                <Button tone="quiet" onClick={() => void open(item.name)}>
                  {item.title}
                </Button>
              </li>
            ))}
          </ul>
        )}
        {problem ? <div className="mt-3"><Notice tone="error">{problem}</Notice></div> : null}
      </Card>

      {recording ? (
        <>
          <Card title={recording.title}>
            <p className="mb-3 text-sm text-slate-600 dark:text-slate-400">{recording.note}</p>
            <div className="flex flex-wrap items-center gap-2">
              <Button onClick={() => setPlaying((value) => !value)} disabled={complete && !playing}>
                {playing ? "Pause" : "Play"}
              </Button>
              <Button
                tone="quiet"
                onClick={() => {
                  setStep(0);
                  setPlaying(false);
                }}
              >
                Restart
              </Button>
              <Button tone="quiet" onClick={() => setStep(total)} disabled={complete}>
                Show everything
              </Button>
              <span className="text-sm text-slate-500">
                Step {Math.min(step, total)} of {total}
              </span>
            </div>
          </Card>
          <IncidentDetail incident={recording.incident} visibleEvents={step} />
        </>
      ) : null}
    </div>
  );
}
