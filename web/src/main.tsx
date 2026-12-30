import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Layers,
  Plus,
  SlidersHorizontal,
  Download,
  Activity,
  GitFork,
  Terminal,
  Radio,
  FlaskConical,
  ChevronRight,
  X,
  Orbit,
} from "lucide-react";
import "./style.css";

type Model = {
  kind: string;
  model: string;
  base_url: string | null;
  key_env: string | null;
  input_per_million: number;
  output_per_million: number;
};
type Catalog = {
  defaults: { providers: Model[]; name: string; limits: { worker: string } };
  profiles: Record<string, Model>;
  ledger: { used: number; cap: number };
};
type Summary = { id: string; status: string; name: string };
type Candidate = {
  cumulative_tokens: number;
  id: string;
  source: string;
  island: number;
  generation: number;
  metrics: Record<string, number>;
  tokens: number;
  parents: string[];
};
type Run = Summary & {
  config: {
    name: string;
    benchmark: string;
    mode: string;
    generations: number;
    budget: Record<string, number>;
    objectives: Record<string, string>;
  };
  candidates: Record<string, Candidate>;
  ranking: string[];
  logs: string[];
  pareto: string[];
  usage: Record<string, number>;
  generation: number;
  reason: string;
  elapsed: number;
  islands: {
    id: number;
    status: string;
    worker: string | null;
    generation: number;
    population: string[];
    tokens: number;
    history: unknown[];
  }[];
};

async function api(url: string, method = "GET", data?: unknown) {
  const res = await fetch("/api/" + url, {
    method,
    headers: { "Content-Type": "application/json", "X-HV": "local" },
    body: JSON.stringify(data),
  });
  const value = await res.json();
  if (!res.ok)
    throw Error(
      typeof value.detail === "string"
        ? value.detail
        : JSON.stringify(value.detail),
    );
  return value;
}

function Chart({ run }: { run: Run }) {
  const [metric, set] = useState("");
  const candidates = Object.values(run.candidates);
  const options = Object.keys(candidates[0]?.metrics ?? run.config.objectives);
  const name = options.includes(metric) ? metric : options[0];
  const tokens = candidates.at(-1)?.cumulative_tokens ?? 0;
  const points = candidates.map((c) => ({
    x: c.cumulative_tokens,
    y: c.metrics[name],
    id: c.id,
  }));
  const ys = points.map((p) => p.y);
  const low = Math.min(...ys),
    high = Math.max(...ys);
  const x = (v: number) => 48 + (v / Math.max(1, tokens)) * 512;
  const y = (v: number) =>
    high === low ? 94 : 162 - ((v - low) / (high - low)) * 136;
  return (
    <section>
      <header>
        <h3>
          <Activity />
          Metric by token usage
        </h3>
        <select
          aria-label="Metric"
          value={name}
          onChange={(e) => set(e.target.value)}
        >
          {options.map((o) => (
            <option key={o}>{o}</option>
          ))}
        </select>
      </header>
      {points.length ? (
        <svg viewBox="0 0 585 202" className="chart">
          {[0, 0.25, 0.5, 0.75, 1].map((t) => (
            <g key={t}>
              <path
                d={"M48 " + (26 + t * 136) + "h512"}
                stroke="#e3e5eb"
                strokeDasharray="4 4"
              />
              <text x="0" y={30 + t * 136}>
                {(high - t * (high - low)).toPrecision(3)}
              </text>
              <text x={x(t * tokens)} y="190" textAnchor="middle">
                {Math.round(t * tokens)}
              </text>
            </g>
          ))}
          <polyline
            points={points.map((p) => x(p.x) + "," + y(p.y)).join(" ")}
            stroke="#7054df"
            strokeWidth="2"
            fill="none"
          />
          {points.map((p) => (
            <circle
              key={p.id}
              cx={x(p.x)}
              cy={y(p.y)}
              r={4}
              stroke="white"
              fill="#7054df"
            >
              <title>
                {p.id} · {p.y} at {p.x} tokens
              </title>
            </circle>
          ))}
        </svg>
      ) : (
        <p>Waiting for the first evaluation.</p>
      )}
    </section>
  );
}

function Results({ run: r, fail }: { run: Run; fail: (e: Error) => void }) {
  const [tab, setTab] = useState("Ranking");
  const [chosen, choose] = useState("");
  const [diff, setDiff] = useState("");
  const [base, setBase] = useState("");
  const c = r.candidates[chosen];
  const path = "runs/" + r.id;
  useEffect(() => {
    let active = true;
    setDiff("");
    if (c && base)
      api(path + "/diff?a=" + base + "&b=" + c.id)
        .then((v) => {
          if (active) setDiff(v);
        })
        .catch(fail);
    return () => {
      active = false;
    };
  }, [base, chosen]);
  const ids =
    tab === "Pareto front"
      ? r.pareto
      : tab === "Lineage"
        ? Object.keys(r.candidates)
        : r.ranking;
  return (
    <section>
      <header className="tabs">
        {["Ranking", "Pareto front", "Lineage", "Logs"].map((t) => (
          <button
            key={t}
            className={tab === t ? "selected" : ""}
            onClick={() => setTab(t)}
          >
            {t === "Lineage" ? <GitFork /> : t === "Logs" ? <Terminal /> : null}
            {t}
          </button>
        ))}
      </header>
      {tab === "Logs" ? (
        <pre>{r.logs.join("\n")}</pre>
      ) : (
        <>
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>Candidate</th>
                  <th>Island</th>
                  <th>Gen</th>
                  {tab === "Lineage" ? (
                    <th>Parents</th>
                  ) : (
                    Object.keys(r.config.objectives).map((k) => (
                      <th key={k}>{k}</th>
                    ))
                  )}
                  <th>Tokens</th>
                </tr>
              </thead>
              <tbody>
                {ids.map((id) => {
                  const item = r.candidates[id];
                  return (
                    <tr key={id}>
                      <td>
                        <button
                          className="link"
                          onClick={() => {
                            choose(id);
                            setBase("");
                          }}
                        >
                          {id}
                        </button>
                      </td>
                      <td>{item.island}</td>
                      <td>{item.generation}</td>
                      {tab === "Lineage" ? (
                        <td>
                          {item.parents.map((p) => (
                            <button
                              className="link"
                              key={p}
                              onClick={() => {
                                choose(p);
                                setBase("");
                              }}
                            >
                              {p}
                            </button>
                          ))}
                        </td>
                      ) : (
                        Object.keys(r.config.objectives).map((k) => (
                          <td key={k}>{+item.metrics[k].toPrecision(5)}</td>
                        ))
                      )}
                      <td>{item.tokens}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          {!ids.length && <p>No candidates registered.</p>}
          {c && (
            <>
              <header>
                <h3>{c.id}</h3>
                <select
                  aria-label="Compare source"
                  value={base}
                  onChange={(e) => setBase(e.target.value)}
                >
                  <option value="">Source</option>
                  {r.ranking
                    .filter((i) => i !== c.id)
                    .map((i) => (
                      <option value={i} key={i}>
                        Diff from {i}
                      </option>
                    ))}
                </select>
                <a href={"/api/" + path + "/export?cid=" + c.id}>Artifact</a>
              </header>
              <pre>{base ? diff || "No changes" : c.source}</pre>
            </>
          )}
        </>
      )}
    </section>
  );
}

function App() {
  const [list, records] = useState<Summary[]>([]);
  const [catalog, update] = useState<Catalog>();
  const [id, select] = useState("");
  const [run, display] = useState<Run>();
  const [error, alert] = useState("");
  const [modal, open] = useState("");
  const [draft, edit] = useState("");
  const [name, label] = useState("");
  const fail = (e: Error) => alert(e.message);
  useEffect(() => {
    let active = true;
    async function poll() {
      try {
        const [rows, info, detail] = await Promise.all([
          api("runs"),
          api("catalog"),
          id ? api("runs/" + id) : null,
        ]);
        if (!active) return;
        records(rows);
        update(info);
        display(detail);
        if (!id && rows.length) select(rows[0].id);
      } catch (e) {
        if (active) fail(e as Error);
      }
    }
    poll();
    const timer = setInterval(poll, 1000);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, [id]);
  function dialog(kind: string) {
    if (!catalog) return;
    alert("");
    label("");
    open(kind);
    edit(
      JSON.stringify(
        kind === "New experiment"
          ? catalog.defaults
          : {
              kind: "responses",
              base_url: "",
              model: "",
              key_env: null,
              input_per_million: 0,
              output_per_million: 0,
              parameters: {},
            },
        null,
        2,
      ),
    );
  }
  async function save() {
    try {
      const data = JSON.parse(draft);
      if (modal === "New experiment") {
        const checks = await api("preflight", "POST", data);
        if (!checks.ready)
          throw Error(checks.problems.join("; ") || "Local preflight failed");
        const result = await api("runs", "POST", data);
        select(result.id);
      } else {
        if (!name.trim()) throw Error("Enter a profile name");
        await api("profiles/" + encodeURIComponent(name), "PUT", data);
      }
      open("");
      alert("");
    } catch (e) {
      fail(e as Error);
    }
  }
  async function action(a: string) {
    alert("");
    try {
      await api("runs/" + id + "/" + a, "POST");
      display(await api("runs/" + id));
    } catch (e) {
      fail(e as Error);
    }
  }
  const r = run?.id === id ? run : undefined;
  return (
    <>
      <aside>
        <h2>
          <Orbit />
          HeuriVision
        </h2>
        <button
          className="primary"
          disabled={!catalog}
          onClick={() => dialog("New experiment")}
        >
          <Plus />
          New experiment
        </button>
        <h4>Experiments</h4>
        <nav>
          {list.map((s) => (
            <button
              key={s.id}
              className={id === s.id ? "current" : ""}
              onClick={() => {
                select(s.id);
                alert("");
              }}
            >
              <i className={s.status} />
              {s.name}
            </button>
          ))}
        </nav>
        <footer>
          <button onClick={() => dialog("Model connections")}>
            <SlidersHorizontal />
            Model connections
          </button>
          <p>
            Global tokens · {catalog?.ledger.used.toLocaleString()} /{" "}
            {catalog?.ledger.cap.toLocaleString()}
          </p>
        </footer>
      </aside>
      <main>
        <header className="crumb">
          <Layers />
          Experiments <ChevronRight />
          {r?.config.name}
          <span />
          <Radio /> Local
        </header>
        {error && !modal && <p role="alert">{error}</p>}
        {r ? (
          <article>
            <header>
              <h1>{r.config.name}</h1>
              <b className={r.status}>{r.status}</b>
              <span />
              {r.status === "created" && (
                <button className="primary" onClick={() => action("start")}>
                  Start
                </button>
              )}
              {["paused", "failed"].includes(r.status) && (
                <button className="primary" onClick={() => action("resume")}>
                  Resume
                </button>
              )}
              {["running", "queued"].includes(r.status) && (
                <button onClick={() => action("pause")}>Pause</button>
              )}
              {["running", "queued", "created", "paused", "failed"].includes(
                r.status,
              ) && <button onClick={() => action("cancel")}>Cancel</button>}
              <a href={"/api/runs/" + id + "/export"}>
                <Download />
                Export
              </a>
            </header>
            <p>
              {r.config.benchmark} · {r.config.mode} · {r.elapsed.toFixed(1)}s ·{" "}
              {r.id} {r.reason && "· " + r.reason}
            </p>
            <div className="stats">
              {["generation", "candidates", "tokens", "cost"].map((k) => (
                <section key={k}>
                  <small>{k}</small>
                  <strong>
                    {k === "generation"
                      ? r.generation
                      : k === "cost"
                        ? "$" + r.usage.cost.toFixed(5)
                        : r.usage[k].toLocaleString()}
                  </strong>{" "}
                  /{" "}
                  {k === "generation"
                    ? r.config.generations
                    : r.config.budget[k]}
                </section>
              ))}
            </div>
            <div className="panels">
              <Chart run={r} />
              <section>
                <h3>
                  <Layers />
                  Island agents
                </h3>
                <div className="scroll">
                  <table>
                    <thead>
                      <tr>
                        <th>Island</th>
                        <th>Gen</th>
                        <th>Tokens</th>
                        <th>Worker</th>
                      </tr>
                    </thead>
                    <tbody>
                      {r.islands.map((s) => (
                        <tr key={s.id}>
                          <td>#{s.id}</td>
                          <td>{s.generation}</td>
                          <td>{s.tokens}</td>
                          <td>{s.worker?.slice(0, 6) ?? s.status}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>
            </div>
            <p>
              Input {r.usage.input} · Output {r.usage.output} · Cached{" "}
              {r.usage.cached} · Reasoning {r.usage.reasoning} · Evaluations{" "}
              {r.usage.evaluations} / {r.config.budget.evaluations}
            </p>
            <Results key={id} run={r} fail={fail} />
          </article>
        ) : (
          <article className="empty">
            <FlaskConical />
            <h1>{list.length ? "Loading experiment" : "No experiments yet"}</h1>
            <button
              className="primary"
              disabled={!catalog}
              onClick={() => dialog("New experiment")}
            >
              New experiment
            </button>
          </article>
        )}
      </main>
      {modal && catalog && (
        <div className="shade">
          <section role="dialog">
            <header>
              <h2>{modal}</h2>
              <span />
              <button aria-label="Close" onClick={() => open("")}>
                <X />
              </button>
            </header>
            <select
              aria-label="Connection"
              value=""
              onChange={(e) => {
                const key = e.target.value;
                if (!key) return;
                try {
                  const profile = catalog.profiles[key];
                  if (modal === "New experiment") {
                    const config = JSON.parse(draft);
                    config.providers = [profile];
                    config.limits.worker =
                      profile.kind === "mock" ? "subprocess" : "docker";
                    edit(JSON.stringify(config, null, 2));
                  } else {
                    label(key);
                    edit(JSON.stringify(profile, null, 2));
                  }
                } catch (e) {
                  fail(e as Error);
                }
              }}
            >
              <option value="">Load saved connection</option>
              {Object.keys(catalog.profiles).map((k) => (
                <option key={k}>{k}</option>
              ))}
            </select>
            {modal === "Model connections" && (
              <input
                placeholder="Profile name"
                value={name}
                onChange={(e) => label(e.target.value)}
              />
            )}
            <textarea
              aria-label="JSON configuration"
              value={draft}
              spellCheck={false}
              onChange={(e) => edit(e.target.value)}
            />
            {error && <p role="alert">{error}</p>}
            <header>
              {modal === "Model connections" && catalog.profiles[name] && (
                <button
                  onClick={() =>
                    api("profiles/" + encodeURIComponent(name), "DELETE")
                      .then(() => open(""))
                      .catch(fail)
                  }
                >
                  Delete
                </button>
              )}
              <span />
              <button className="primary" onClick={save}>
                {modal === "New experiment"
                  ? "Create experiment"
                  : "Save connection"}
              </button>
            </header>
          </section>
        </div>
      )}
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
