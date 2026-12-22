/**
 * The workspace shell: three panels, a dock, and the state that binds them.
 *
 * All workspace state lives here, and there is exactly one copy of it. Every mutating
 * call returns the whole workspace and we replace it wholesale, so the toggles, the
 * editor and the health panel are always rendering the same object. They cannot drift
 * apart, because there is nothing for them to drift between.
 *
 * Layout adapts rather than collapsing: three columns on a desktop, two with the
 * insights folded into a drawer on a tablet, and a single column with a tab bar on a
 * phone. The bottom dock is resizable by dragging its edge, since how much of it you
 * want depends entirely on whether you are reading code or reading rows.
 */

import { Suspense, lazy, useCallback, useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  Check,
  ChevronDown,
  Code2,
  Database,
  Download,
  FileCode2,
  PanelRightClose,
  PanelRightOpen,
  Play,
  Shield,
  Sparkles,
} from "lucide-react";
import {
  api,
  type Compilation,
  type ImpactReport,
  type PipelineConfig,
  type StepId,
  type Workspace as WorkspaceState,
} from "../api";
import { Badge, Button, Dialog, ScoreRing, Spinner } from "../components/ui";
import { resolveViewMode, type ViewMode } from "../explain/viewMode";
import { PipelinePanel } from "./PipelinePanel";
import { InsightsPanel } from "./InsightsPanel";
import { BottomDock } from "./BottomDock";
import { useWorkspaceSession } from "./useWorkspaceSession";
import { openCodeWindow } from "./codeWindow";

/**
 * The editor, loaded the first time a reader asks for it.
 *
 * Shares its chunk with the `#/code/{id}` route in `App.tsx`, so a reader who opens the
 * window and a reader who gets the dialog fetch the same thing, once.
 */
const CodeDialog = lazy(() =>
  import("./CodeSurface").then((module) => ({ default: module.CodeDialog })),
);

const DOWNLOADS: { key: string; label: string; note: string; needsCompile: boolean }[] = [
  { key: "processed", label: "Processed dataset", note: "CSV", needsCompile: true },
  { key: "original", label: "Original dataset", note: "CSV", needsCompile: false },
  { key: "code", label: "Python pipeline", note: "pipeline.py", needsCompile: false },
  { key: "config", label: "Pipeline configuration", note: "JSON", needsCompile: false },
  { key: "report", label: "Health report", note: "Markdown", needsCompile: true },
  { key: "project", label: "Complete project", note: "ZIP", needsCompile: true },
];

function DownloadMenu({ workspace }: { workspace: WorkspaceState }) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  const compiled = workspace.latest_compilation?.status === "success";

  useEffect(() => {
    if (!open) return;
    const close = (event: MouseEvent) => {
      if (!ref.current?.contains(event.target as Node)) setOpen(false);
    };
    document.addEventListener("mousedown", close);
    return () => document.removeEventListener("mousedown", close);
  }, [open]);

  return (
    <div ref={ref} className="relative">
      <Button size="sm" variant="secondary" onClick={() => setOpen((was) => !was)}>
        <Download size={13} /> Download
        <ChevronDown size={12} className={open ? "rotate-180" : ""} />
      </Button>
      {open && (
        <div className="rise absolute right-0 z-40 mt-1.5 w-64 overflow-hidden rounded-lg border border-line-strong bg-surface shadow-2xl">
          {DOWNLOADS.map((item) => {
            const blocked = item.needsCompile && !compiled;
            return blocked ? (
              <div
                key={item.key}
                className="flex items-center gap-2 px-3 py-2.5 opacity-45"
                title="Compile the pipeline first"
              >
                <span className="flex-1 text-[13px] text-text">{item.label}</span>
                <span className="font-mono text-[10.5px] text-faint">compile first</span>
              </div>
            ) : (
              <a
                key={item.key}
                href={api.downloadUrl(workspace.id, item.key)}
                onClick={() => setOpen(false)}
                className="flex items-center gap-2 px-3 py-2.5 transition-colors hover:bg-raised"
              >
                <span className="flex-1 text-[13px] text-text">{item.label}</span>
                <span className="font-mono text-[10.5px] text-faint">{item.note}</span>
              </a>
            );
          })}
        </div>
      )}
    </div>
  );
}

/**
 * The one control that opens the editor, and the only place the code's state is shown.
 *
 * The editor used to hold a column, so "you have changes that have not been run" and
 * "your code is now the source of truth" could sit in the header as plain badges and a
 * reader could look across and see what they meant. Behind a control, a badge on its own
 * would be a notice about something invisible.
 *
 * So both states are drawn *on the control that acts on them*: the button takes a
 * warning edge and a dot, and the words stay beside it. That is louder than before, not
 * quieter — the state is now attached to the thing you press to deal with it.
 */
function CodeControl({
  workspace,
  windowOpen,
  onOpen,
}: {
  workspace: WorkspaceState;
  /** True while the editor has a window of its own, so the button focuses rather than opens. */
  windowOpen: boolean;
  onOpen: () => void;
}) {
  const uncompiled = workspace.has_uncompiled_changes;
  const diverged = workspace.code_is_authoritative;

  return (
    <div className="flex shrink-0 items-center gap-1.5">
      <Button
        size="sm"
        variant="ghost"
        onClick={onOpen}
        aria-haspopup="dialog"
        title={
          windowOpen
            ? "Bring the editor's window to the front"
            : "Open pipeline.py in its own window"
        }
        className={
          uncompiled || diverged
            ? "border border-[color-mix(in_oklab,var(--color-warn)_45%,transparent)] text-warn hover:text-warn"
            : ""
        }
      >
        <Code2 size={12} />
        <span className="hidden sm:inline">Modify code</span>
        {uncompiled && <span className="ml-0.5 h-1.5 w-1.5 rounded-full bg-warn" aria-hidden />}
      </Button>

      {/* The words, from xl only.

          Not a demotion: the button beside them carries the same state at every width —
          a warning edge for either condition and a dot for an uncompiled change — and
          the pipeline panel states the hand-edited case in a full sentence in the
          reader's way. These are the elaboration, and they are the first thing to give
          up when the room runs out.

          xl rather than lg, and that is a measurement. At 1024 this header already
          filled its width exactly before the editor's control existed (audit F1), and it
          clips rather than scrolls, so anything added there pushes the Compile button off
          the end where nothing can reach it. Measured at 1024 with both states showing:
          208px over and "Compile pipeline" unreachable, against 0px over and its right
          edge at 1012 with the badges held back to xl.

          Wrapped in a span rather than given `hidden` directly, because `hidden` on a
          `Badge` does nothing: the component's own base class carries `inline-flex`, and
          Tailwind emits `inline-flex` after `hidden`, so the badge wins and stays
          visible. The header's previous `hidden ... lg:inline-flex` on the authoritative
          badge had the same defect and never hid anything. */}
      {uncompiled && (
        <span className="hidden shrink-0 xl:inline-flex">
          <Badge tone="warn">uncompiled changes</Badge>
        </span>
      )}
      {diverged && (
        <span className="hidden shrink-0 xl:inline-flex">
          <Badge tone="warn">
            <FileCode2 size={9} /> code is authoritative
          </Badge>
        </span>
      )}
      {windowOpen && (
        <span className="hidden font-mono text-[10.5px] text-faint xl:inline">
          open in a window
        </span>
      )}
    </div>
  );
}

/**
 * Shown while the sandbox runs the pipeline.
 *
 * This used to narrate five phases — "Preparing the sandbox", "Validating the code" and
 * so on — advanced by a timer every 420ms. None of them was real. The server reports
 * nothing during a compile and cannot: this path runs the user's own Python in a
 * subprocess and collects its output when the process exits, so there is no per-step
 * fact to report and no honest way to invent one. A tool whose argument is that it shows
 * you what it is doing cannot afford a progress list that is pretending.
 *
 * What is left is what is true: it is running, and this is how long it has been running.
 * The elapsed count is the one number nobody has to take on trust. The run step on the
 * plan screen is the surface that genuinely streams; see `RunTheatre`.
 */
function CompileOverlay() {
  const [elapsed, setElapsed] = useState(0);
  useEffect(() => {
    const start = Date.now();
    const timer = setInterval(() => setElapsed(Date.now() - start), 100);
    return () => clearInterval(timer);
  }, []);

  return (
    <div className="fade absolute inset-0 z-40 flex items-center justify-center bg-void/75 backdrop-blur-sm">
      <div className="panel w-[320px] p-5">
        <div className="flex items-center gap-2.5">
          <Spinner size={15} />
          <span className="font-display text-[15px] text-text">Compiling pipeline</span>
        </div>
        {/* Indeterminate, and shaped like it: a sweep carries no claim about how far
            along this is, where a filling bar would. */}
        <div className="sweep relative mt-4 h-1 overflow-hidden rounded-full bg-sunken" />
        <p className="mt-3.5 text-[12.5px] text-muted">
          Running your pipeline in the sandbox ·{" "}
          <span className="tabular-nums text-text">{(elapsed / 1000).toFixed(1)}s</span>
        </p>
        <p className="mt-1.5 text-[11px] text-faint">
          The sandbox reports its output when the run ends, so there is nothing to show
          step by step here.
        </p>
      </div>
    </div>
  );
}

/** The banner shown for a few seconds after a run finishes. */
function CompileResult({
  compilation,
  onDismiss,
}: {
  compilation: Compilation;
  onDismiss: () => void;
}) {
  const ok = compilation.status === "success";
  const comparison = compilation.result?.comparison;

  return (
    <div
      role="status"
      className={`rise fixed right-4 bottom-4 z-40 w-[330px] rounded-xl border p-4 shadow-2xl ${
        ok
          ? "border-[color-mix(in_oklab,var(--color-good)_40%,transparent)] bg-surface"
          : "border-[color-mix(in_oklab,var(--color-danger)_45%,transparent)] bg-surface"
      }`}
    >
      <div className="flex items-center gap-2">
        {ok ? (
          <Check size={15} className="text-good" />
        ) : (
          <AlertTriangle size={15} className="text-danger" />
        )}
        <span className="flex-1 font-display text-[14px] font-medium text-text">
          {ok ? "Compilation successful" : "Compilation failed"}
        </span>
        <button
          onClick={onDismiss}
          aria-label="Dismiss"
          className="text-faint transition-colors hover:text-text"
        >
          ×
        </button>
      </div>

      {ok && comparison ? (
        <div className="mt-3 grid grid-cols-3 gap-2">
          {[
            ["Health", comparison.score.before, comparison.score.after],
            ["Rows", comparison.rows.before, comparison.rows.after],
            ["Columns", comparison.columns.before, comparison.columns.after],
          ].map(([label, before, after]) => (
            <div key={String(label)} className="rounded-lg bg-raised px-2 py-1.5">
              <p className="text-[10px] text-faint">{label as string}</p>
              <p className="tnum mt-0.5 font-mono text-[12.5px] text-text">
                {(before as number).toLocaleString()}
                <span className="mx-0.5 text-faint">→</span>
                {(after as number).toLocaleString()}
              </p>
            </div>
          ))}
        </div>
      ) : (
        <p className="mt-2 font-mono text-[12px] leading-relaxed text-danger">
          {compilation.error?.type}: {compilation.error?.message}
        </p>
      )}

      <p className="mt-2.5 font-mono text-[11px] text-faint">
        {compilation.duration_ms} ms · from the {compilation.source}
      </p>
    </div>
  );
}

// ---------------------------------------------------------------------------------

export function Workspace({
  datasetId,
  view,
  onViewChange,
  onExit,
  onReviewPlan,
  onDeleted,
}: {
  datasetId: string;
  /** The layout named in the URL, or null when it has not resolved one yet. */
  view: ViewMode | null;
  /** `remember` is false for the automatic first resolution, true for a real choice. */
  onViewChange: (next: ViewMode, remember: boolean) => void;
  onExit: () => void;
  /** Open the propose -> review -> execute screen for this dataset. */
  onReviewPlan: () => void;
  /** Called once the dataset and everything derived from it has been removed. */
  onDeleted: () => void;
}) {
  // The workspace, and every action that changes it, live in the session hook — which
  // is also what the editor's own window uses, so the two cannot drift apart.
  const {
    workspace,
    loadError,
    compiling,
    banner,
    dismissBanner,
    compile,
    saveCode,
    resetCode,
    changeConfig,
    restore,
    jumpToLine,
    marker,
    requestJump,
  } = useWorkspaceSession(datasetId);

  const [insightsOpen, setInsightsOpen] = useState(true);
  const [mobileTab, setMobileTab] = useState<"pipeline" | "code" | "insights" | "data">("pipeline");
  const [dockHeight, setDockHeight] = useState(240);
  const [sandboxOpen, setSandboxOpen] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [deleteError, setDeleteError] = useState<string | null>(null);

  const [pendingToggle, setPendingToggle] = useState<{ step: StepId; enabled: boolean } | null>(null);
  const [impact, setImpact] = useState<ImpactReport | null>(null);
  const [impactLoading, setImpactLoading] = useState(false);

  // Where the editor is, if it is anywhere. A window the reader opened is remembered so
  // that asking again focuses it rather than opening a second one; the dialog is only
  // reached when the browser refused that window.
  const codeWindowRef = useRef<Window | null>(null);
  const [codeDialogOpen, setCodeDialogOpen] = useState(false);
  const [codeWindowOpen, setCodeWindowOpen] = useState(false);

  // Put the resolved layout in the URL once, so a reload or a shared link lands in the
  // same one. `remember: false` — this is the default being written down, not a choice
  // the reader made, and recording it as a preference would overwrite a real one.
  useEffect(() => {
    if (view !== null || !workspace) return;
    onViewChange(resolveViewMode(null, workspace.code_is_authoritative), false);
  }, [view, workspace, onViewChange]);

  // ------------------------------------------------------------------- actions
  const requestToggle = useCallback(
    async (step: StepId, enabled: boolean) => {
      if (!workspace) return;
      setPendingToggle({ step, enabled });
      setImpactLoading(true);
      setImpact(null);
      try {
        setImpact(await api.previewImpact(workspace.id, step, enabled));
      } catch {
        // If the preview cannot be produced, apply the change rather than blocking the
        // user behind a warning we failed to compute.
        setPendingToggle(null);
        void changeConfig({
          ...workspace.config,
          [step]: { ...workspace.config[step], enabled },
        } as PipelineConfig);
      } finally {
        setImpactLoading(false);
      }
    },
    [workspace, changeConfig],
  );

  const confirmToggle = useCallback(() => {
    if (!workspace || !pendingToggle) return;
    const { step, enabled } = pendingToggle;
    setPendingToggle(null);
    setImpact(null);
    void changeConfig({
      ...workspace.config,
      [step]: { ...workspace.config[step], enabled },
    } as PipelineConfig);
  }, [workspace, pendingToggle, changeConfig]);

  /**
   * Open the editor: its own window if the browser allows one, the dialog if not.
   *
   * The choice is made here and not offered to the reader, because they asked to edit
   * their code and not to choose a presentation. A refused pop-up is silent — nothing
   * is thrown and nothing is reported — so the refusal is read off what `window.open`
   * returned, and the dialog takes over with no message.
   */
  const openCode = useCallback(() => {
    const existing = codeWindowRef.current;
    if (existing && !existing.closed) {
      existing.focus();
      return;
    }
    const opened = openCodeWindow(datasetId);
    if (opened) {
      codeWindowRef.current = opened;
      setCodeWindowOpen(true);
      setCodeDialogOpen(false);
    } else {
      codeWindowRef.current = null;
      setCodeWindowOpen(false);
      setCodeDialogOpen(true);
    }
    onViewChange("code", true);
  }, [datasetId, onViewChange]);

  const closeCode = useCallback(() => {
    setCodeDialogOpen(false);
    onViewChange("explain", true);
  }, [onViewChange]);

  // A window the reader closed should stop being the thing "Modify code" focuses. There
  // is no event for another window closing, so this watches — cheaply, and only while a
  // window is actually open.
  useEffect(() => {
    if (!codeWindowOpen) return;
    const timer = setInterval(() => {
      if (codeWindowRef.current?.closed) {
        codeWindowRef.current = null;
        setCodeWindowOpen(false);
      }
    }, 1000);
    return () => clearInterval(timer);
  }, [codeWindowOpen]);

  // `#/workspace/{id}?view=code` opens with the editor already up, which is what that
  // URL has always meant. Once only: re-opening it every time `view` changed would
  // fight the reader who just closed it.
  const autoOpened = useRef(false);
  useEffect(() => {
    if (autoOpened.current || !workspace || view !== "code") return;
    autoOpened.current = true;
    openCode();
  }, [workspace, view, openCode]);

  /**
   * Send the editor to a line, opening it first if it is not up yet.
   *
   * When the editor is already up this is one message and it arrives. When it is not,
   * the surface has to mount and Monaco has to load first, and a line sent before that
   * lands nowhere — the panel reacts to the value changing, and at that moment there is
   * no editor to move. So the request is repeated a few times over the next couple of
   * seconds and the first one that finds a mounted editor wins. Repeating is cheap;
   * a handshake for this would be a protocol for a scroll position.
   */
  const jumpTo = useCallback(
    (line: number) => {
      const alreadyOpen =
        codeDialogOpen || Boolean(codeWindowRef.current && !codeWindowRef.current.closed);
      if (!alreadyOpen) openCode();
      requestJump(line);
      if (alreadyOpen) return;
      const retries = [300, 900, 1800].map((delay) =>
        setTimeout(() => requestJump(line), delay),
      );
      return () => retries.forEach(clearTimeout);
    },
    [codeDialogOpen, openCode, requestJump],
  );

  // Drag the dock's top edge to resize it.
  const startResize = useCallback((event: React.PointerEvent) => {
    event.preventDefault();
    const startY = event.clientY;
    const startHeight = dockHeight;
    const move = (moveEvent: PointerEvent) => {
      const next = startHeight - (moveEvent.clientY - startY);
      setDockHeight(Math.max(120, Math.min(window.innerHeight - 260, next)));
    };
    const stop = () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", stop);
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", stop);
  }, [dockHeight]);

  // ------------------------------------------------------------------ rendering
  if (loadError && !workspace) {
    return (
      <div className="flex min-h-screen flex-col items-center justify-center gap-4 bg-void px-6 text-center">
        <AlertTriangle size={22} className="text-danger" />
        <p className="max-w-[46ch] text-[15px] text-text">{loadError}</p>
        <Button onClick={onExit}>Back to upload</Button>
      </div>
    );
  }

  if (!workspace) {
    return (
      <div className="flex min-h-screen items-center justify-center gap-2.5 bg-void">
        <Spinner size={16} />
        <span className="text-[14px] text-muted">Opening the workspace…</span>
      </div>
    );
  }

  const health =
    workspace.latest_compilation?.status === "success"
      ? (workspace.latest_compilation.health_after as { score: number }).score
      : workspace.baseline_health.score;

  return (
    <div className="flex h-screen flex-col overflow-hidden bg-void">
      {/* ----------------------------------------------------------------- top bar */}
      {/* `overflow-x-auto` is for 375px, where this row's content is about 665px wide.
          Without it the overflow is `visible`, the document does not scroll (an
          ancestor clips it), and the right-hand end of the header is simply
          unreachable — which at that width meant the health score and the sandbox
          indicator could not be seen at all. The latter is a stated product guarantee:
          "the product must keep reporting which layer is actually active — the top bar
          shows it" (docs/PRODUCT.md). A guarantee that holds only above some width is
          not one. At desktop widths scrollWidth equals clientWidth and this changes
          nothing. `overscroll-x-contain` so a sideways flick on a trackpad does not
          escape into browser back-navigation. */}
      <header className="flex h-12 shrink-0 items-center gap-3 overflow-x-auto
        overscroll-x-contain border-b border-line px-3">
        <button
          onClick={onExit}
          className="font-display text-[14px] font-semibold tracking-tight text-text transition-colors hover:text-accent"
        >
          ML<span className="text-accent">·</span>BenchX
        </button>

        <div className="mx-1 hidden h-4 w-px bg-line sm:block" />

        <div className="hidden min-w-0 items-center gap-2 sm:flex">
          <Database size={12} className="shrink-0 text-faint" />
          <span className="truncate font-mono text-[12.5px] text-text">
            {workspace.dataset.filename}
          </span>
          {/* `lg:inline`, not `md:inline`. This span is `shrink-0`, so between 768 and
              about 820px it kept its 53px while the filename beside it was squeezed to
              zero — and painted straight over the "Review the plan" button, 52px of
              overprint at 768. Revealed at exactly the width with no room for it, which
              is the same mistake the Compile label makes at `sm` (audit F1). */}
          <span className="tnum hidden shrink-0 font-mono text-[11px] text-faint lg:inline">
            {workspace.dataset.rows.toLocaleString()} × {workspace.dataset.columns}
          </span>
        </div>

        <Button size="sm" variant="ghost" onClick={onReviewPlan} className="shrink-0">
          Review the plan
        </Button>

        <Button
          size="sm"
          variant="ghost"
          onClick={() => setConfirmDelete(true)}
          className="shrink-0 text-muted hover:text-danger"
        >
          Delete dataset
        </Button>

        <CodeControl
          workspace={workspace}
          windowOpen={codeWindowOpen}
          onOpen={openCode}
        />

        <div className="ml-auto flex items-center gap-2">
          <button
            onClick={() => setSandboxOpen(true)}
            title="How your code is isolated"
            /* Sans, not mono: "OS sandbox" is the application describing itself, not a
               value out of the user's file, so the monospace boundary puts it in IBM
               Plex Sans. In Plex Mono at this size the capital O was indistinguishable
               from a zero, and the label reporting how the user's code is isolated read
               as "05 sandbox". */
            className="hidden items-center gap-1.5 rounded-md px-2 py-1 text-micro
              text-muted transition-colors hover:bg-raised hover:text-text lg:flex"
          >
            <Shield size={11} />
            {workspace.sandbox.label}
          </button>

          <div className="flex items-center gap-2 rounded-lg border border-line bg-surface py-1 pr-2.5 pl-1">
            <ScoreRing score={health} size={26} label="Dataset health" />
            <div className="leading-none">
              <p className="text-[9.5px] text-faint">health</p>
              <p className="tnum font-mono text-[12px] text-text">{health}</p>
            </div>
          </div>

          <DownloadMenu workspace={workspace} />

          <Button variant="primary" size="sm" onClick={compile} disabled={compiling}>
            {compiling ? <Spinner size={12} /> : <Play size={12} />}
            <span className="hidden sm:inline">
              {compiling ? "Compiling…" : "Compile pipeline"}
            </span>
          </Button>

          <button
            onClick={() => setInsightsOpen((was) => !was)}
            aria-label={insightsOpen ? "Hide insights" : "Show insights"}
            className="hidden rounded-md p-1.5 text-muted transition-colors hover:bg-raised hover:text-text xl:block"
          >
            {insightsOpen ? <PanelRightClose size={15} /> : <PanelRightOpen size={15} />}
          </button>
        </div>
      </header>

      {/* ------------------------------------------------------- mobile tab bar */}
      <div className="flex shrink-0 border-b border-line lg:hidden">
        {(
          [
            ["pipeline", "Pipeline"],
            ["code", "Code"],
            ["insights", "Health"],
            ["data", "Data"],
          ] as const
        ).map(([key, label]) => (
          <button
            key={key}
            /* "Code" is no longer a pane to switch to — it opens the editor, like the
               header control does. It stays in the row because on a phone this bar is
               the whole navigation, and taking the editor out of it would hide it. */
            onClick={() => (key === "code" ? openCode() : setMobileTab(key))}
            aria-current={key !== "code" && mobileTab === key}
            className={`relative flex-1 py-2.5 text-[12.5px] font-medium transition-colors ${
              key !== "code" && mobileTab === key ? "text-text" : "text-muted"
            }`}
          >
            <span className="inline-flex items-center gap-1">
              {label}
              {key === "code" && workspace.has_uncompiled_changes && (
                <span className="h-1.5 w-1.5 rounded-full bg-warn" aria-hidden />
              )}
            </span>
            {key !== "code" && mobileTab === key && (
              <span className="absolute inset-x-4 bottom-0 h-px bg-accent" aria-hidden />
            )}
          </button>
        ))}
      </div>

      {/* ------------------------------------------------------------- main area */}
      <div className="relative flex min-h-0 flex-1 flex-col">
        {compiling && <CompileOverlay />}

        <div className="flex min-h-0 flex-1">
          {/* pipeline — now the centre of the workspace.

              The editor used to sit between this and the insights panel at every width.
              With it behind a control, the panel that explains what is being done to the
              data is the widest thing on screen, which is the arrangement the product's
              claim asks for. Phase 3 puts the live preprocessing view in this space
              above the steps. */}
          <main
            className={`min-w-0 flex-1 overflow-hidden border-line lg:border-r ${
              mobileTab === "pipeline" ? "block" : "hidden lg:block"
            }`}
          >
            <PipelinePanel
              workspace={workspace}
              roomy
              onJumpToLine={jumpTo}
              onConfigChange={changeConfig}
              onRequestImpact={requestToggle}
              impact={pendingToggle ? impact : null}
              impactLoading={impactLoading}
              onConfirmImpact={confirmToggle}
              onCancelImpact={() => {
                setPendingToggle(null);
                setImpact(null);
              }}
            />
          </main>

          {/* insights */}
          <aside
            className={`w-full shrink-0 overflow-hidden border-line lg:w-[290px] lg:border-l ${
              mobileTab === "insights"
                ? "block"
                : insightsOpen
                  ? "hidden lg:block"
                  : "hidden"
            }`}
          >
            <InsightsPanel workspace={workspace} />
          </aside>
        </div>

        {/* dock */}
        <div
          className={`shrink-0 border-t border-line ${
            mobileTab === "data" ? "flex-1" : "hidden lg:block"
          }`}
          style={{ height: mobileTab === "data" ? undefined : dockHeight }}
        >
          <div
            onPointerDown={startResize}
            role="separator"
            aria-label="Resize the bottom panel"
            className="hidden h-1 cursor-row-resize bg-transparent transition-colors hover:bg-accent/40 lg:block"
          />
          <div className="h-[calc(100%-4px)]">
            <BottomDock
              workspace={workspace}
              onJumpToLine={jumpTo}
              onRestore={restore}
            />
          </div>
        </div>
      </div>

      {banner && <CompileResult compilation={banner} onDismiss={dismissBanner} />}

      {/* The fallback surface. Only ever mounted when the browser refused the window,
          so the editor's chunk is still not fetched for a reader who never opens it. */}
      {codeDialogOpen && (
        <Suspense fallback={null}>
          <CodeDialog
            workspace={workspace}
            compiling={compiling}
            jumpToLine={jumpToLine}
            error={marker}
            onCodeChange={saveCode}
            onReset={resetCode}
            onCompile={compile}
            onClose={closeCode}
            onPopOut={() => {
              setCodeDialogOpen(false);
              openCode();
            }}
          />
        </Suspense>
      )}

      <Dialog
        open={confirmDelete}
        title="Delete this dataset?"
        tone="danger"
        onClose={() => {
          setConfirmDelete(false);
          setDeleteError(null);
        }}
        footer={
          <>
            <Button
              variant="ghost"
              disabled={deleting}
              onClick={() => {
                setConfirmDelete(false);
                setDeleteError(null);
              }}
            >
              Keep it
            </Button>
            <Button
              variant="danger"
              disabled={deleting}
              onClick={async () => {
                setDeleting(true);
                setDeleteError(null);
                try {
                  await api.deleteDataset(datasetId);
                  onDeleted();
                } catch (exc) {
                  setDeleteError(
                    exc instanceof Error
                      ? exc.message
                      : "The dataset could not be deleted.",
                  );
                } finally {
                  setDeleting(false);
                }
              }}
            >
              {deleting ? <Spinner /> : null}
              Delete permanently
            </Button>
          </>
        }
      >
        <p className="text-[13px] text-text">
          This removes <span className="font-mono">{workspace?.dataset.filename}</span>{" "}
          and everything made from it — the profile, this workspace and its history,
          every plan and every run, and the stored copy of the file.
        </p>
        <p className="mt-2 text-[12px] text-muted">
          It cannot be undone, and nothing is kept to restore from. Other datasets are
          not affected.
        </p>
        {deleteError ? (
          <p className="mt-3 rounded border border-danger/40 bg-danger/5 px-2 py-1 text-[12px] text-danger">
            {deleteError}
          </p>
        ) : null}
      </Dialog>

      <Dialog
        open={sandboxOpen}
        onClose={() => setSandboxOpen(false)}
        title={
          <span className="flex items-center gap-2">
            <Shield size={15} className="text-accent" /> How your code runs
          </span>
        }
        footer={<Button onClick={() => setSandboxOpen(false)}>Close</Button>}
      >
        <p className="text-[14px] leading-relaxed text-text">{workspace.sandbox.detail}</p>
        <ul className="mt-4 space-y-2">
          {[
            ["Network access", workspace.sandbox.network_blocked],
            ["Filesystem isolation", workspace.sandbox.filesystem_isolated],
          ].map(([label, enforced]) => (
            <li key={String(label)} className="flex items-center gap-2 text-[13.5px]">
              {enforced ? (
                <Check size={13} className="text-good" />
              ) : (
                <AlertTriangle size={13} className="text-warn" />
              )}
              <span className="text-muted">{label as string}</span>
              <span className={`ml-auto font-mono text-[12px] ${enforced ? "text-good" : "text-warn"}`}>
                {enforced ? "blocked" : "not enforced"}
              </span>
            </li>
          ))}
        </ul>
        <p className="mt-4 flex gap-2 text-[12.5px] leading-relaxed text-faint">
          <Sparkles size={12} className="mt-0.5 shrink-0" />
          Memory, CPU time and wall-clock limits apply on every platform. A run that
          exceeds them is stopped and reported rather than left to exhaust the machine.
        </p>
      </Dialog>
    </div>
  );
}
