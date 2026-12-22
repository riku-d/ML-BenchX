/**
 * The editor, on demand, in a window of its own or in a dialog.
 *
 * The editor used to hold a column of the workspace at every width, which meant the
 * largest thing on screen was Python even for a reader who had not asked for it — and it
 * left no room for the pipeline to show its work. It is now behind one control.
 *
 * Behind that control are two surfaces, and the choice between them is not a preference:
 *
 * A **real second window** is the one worth having. The point of hiding the editor is to
 * give the centre of the workspace to the glass box; a reader who wants both can put the
 * editor on a second monitor and watch the pipeline explain itself beside it. A dialog
 * cannot do that, because it is drawn over the thing you wanted to keep looking at.
 *
 * A **dialog** is the fallback, for when the browser refuses the window. Pop-up blockers
 * refuse silently and give no error to catch, so the refusal is detected by looking at
 * what `window.open` returned and the dialog opens instead — with no message, because
 * the reader asked to edit their code and that is what happens either way.
 *
 * Both surfaces render the same `CodePanel`. It is unchanged.
 */

import { useCallback, useEffect, useState } from "react";
import { Database, ExternalLink, X } from "lucide-react";
import type { CompileError, Workspace as WorkspaceState } from "../api";
import { Badge, Button, Dialog, Spinner } from "../components/ui";
import { CodePanel } from "./CodePanel";
import { useWorkspaceSession } from "./useWorkspaceSession";

// ---------------------------------------------------------------------------------
// The fallback: a dialog over the workspace
// ---------------------------------------------------------------------------------

export function CodeDialog({
  workspace,
  compiling,
  jumpToLine,
  error,
  onCodeChange,
  onReset,
  onCompile,
  onClose,
  onPopOut,
}: {
  workspace: WorkspaceState;
  compiling: boolean;
  jumpToLine: number | null;
  error: CompileError | null;
  onCodeChange: (code: string) => void;
  onReset: () => void;
  onCompile: () => void;
  onClose: () => void;
  /** Offered even here: the dialog is the fallback, not the intended home. */
  onPopOut: () => void;
}) {
  return (
    <Dialog
      open
      flush
      onClose={onClose}
      width="max-w-[min(1180px,94vw)]"
      title={
        <span className="flex items-center gap-2">
          <span>Modify the pipeline code</span>
          <span className="font-mono text-[12px] font-normal text-faint">
            {workspace.dataset.filename}
          </span>
        </span>
      }
    >
      <div className="flex h-full min-h-0 flex-col">
        <div className="flex shrink-0 items-center gap-2 border-b border-line px-3 py-1.5">
          <button
            onClick={onPopOut}
            className="flex items-center gap-1.5 rounded-md px-2 py-1 text-[11.5px] text-muted
              transition-colors hover:bg-raised hover:text-text"
          >
            <ExternalLink size={11} /> Open in its own window
          </button>
          <span className="ml-auto font-mono text-[11px] text-faint">
            changes here reach the workspace as you make them
          </span>
        </div>
        <div className="min-h-0 flex-1">
          <CodePanel
            workspace={workspace}
            compiling={compiling}
            error={error}
            jumpToLine={jumpToLine}
            onCodeChange={onCodeChange}
            onReset={onReset}
            onCompile={onCompile}
          />
        </div>
      </div>
    </Dialog>
  );
}

// ---------------------------------------------------------------------------------
// The intended home: a window of its own, at #/code/{datasetId}
// ---------------------------------------------------------------------------------

export function CodeWindow({ datasetId }: { datasetId: string }) {
  const session = useWorkspaceSession(datasetId);
  const { workspace, loadError, compiling, compile, saveCode, resetCode, jumpToLine, marker } =
    session;

  // A window opened for one dataset should say so in its title bar, which is the only
  // chrome it has to identify itself with when it is sitting on a second monitor.
  useEffect(() => {
    if (!workspace) return;
    const previous = document.title;
    document.title = `${workspace.dataset.filename} — pipeline.py`;
    return () => {
      document.title = previous;
    };
  }, [workspace]);

  const [opener, setOpener] = useState(false);
  useEffect(() => {
    // `window.opener` is the workspace that launched this one. Knowing whether there is
    // one decides whether "Close" can hand the reader back or has to say nothing.
    setOpener(Boolean(window.opener) && !window.opener?.closed);
  }, []);

  const close = useCallback(() => window.close(), []);

  if (loadError && !workspace) {
    return (
      <div className="flex h-screen flex-col items-center justify-center gap-3 bg-void px-6 text-center">
        <p className="max-w-[46ch] text-[15px] text-text">{loadError}</p>
      </div>
    );
  }

  if (!workspace) {
    return (
      <div className="flex h-screen items-center justify-center gap-2.5 bg-void">
        <Spinner size={16} />
        <span className="text-[14px] text-muted">Opening the code…</span>
      </div>
    );
  }

  return (
    <div className="flex h-screen flex-col overflow-hidden bg-void">
      <header className="flex h-11 shrink-0 items-center gap-3 border-b border-line px-3">
        <span className="font-display text-[13px] font-semibold tracking-tight text-text">
          ML<span className="text-accent">·</span>BenchX
        </span>
        <div className="mx-0.5 h-4 w-px bg-line" />
        <Database size={12} className="shrink-0 text-faint" />
        <span className="truncate font-mono text-[12.5px] text-text">
          {workspace.dataset.filename}
        </span>

        {workspace.has_uncompiled_changes && (
          <Badge tone="warn" className="shrink-0">
            <span className="h-1 w-1 rounded-full bg-warn" /> uncompiled changes
          </Badge>
        )}

        <span className="ml-auto hidden font-mono text-[11px] text-faint sm:inline">
          synced with the workspace
        </span>

        {opener && (
          <Button size="sm" variant="ghost" onClick={close} className="shrink-0">
            <X size={12} /> Close
          </Button>
        )}
      </header>

      <main className="min-h-0 flex-1">
        <CodePanel
          workspace={workspace}
          compiling={compiling}
          error={marker}
          jumpToLine={jumpToLine}
          onCodeChange={saveCode}
          onReset={resetCode}
          onCompile={compile}
        />
      </main>
    </div>
  );
}
