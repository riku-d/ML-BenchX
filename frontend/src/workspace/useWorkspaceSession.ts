/**
 * The workspace's state and the actions that mutate it, in one place, shared by every
 * window showing the same dataset.
 *
 * Until now this lived inside `Workspace.tsx`, which was correct while the workspace was
 * the only screen that held it. The editor now opens in a window of its own, and that
 * window needs the same workspace, the same save, the same compile. Duplicating them
 * would mean two copies of the rule that a mutating call returns the whole workspace and
 * replaces it wholesale — and two copies of a rule is how two windows start disagreeing.
 *
 * Why a channel rather than polling
 * ---------------------------------
 * Every mutating API call already answers with the complete workspace. That answer *is*
 * the truth, so the window that received it broadcasts it and the other window adopts it
 * directly. The alternative — telling the other window "something changed, go and ask" —
 * costs a second round trip and opens a race where the two windows read different
 * versions. `BroadcastChannel` does not deliver a message to the context that sent it,
 * so there is no echo to guard against.
 *
 * The channel carries one dataset's traffic among all of them, so every message names
 * its dataset and anything else is ignored. Two datasets open in two windows is an
 * ordinary thing to do and must not cross the streams.
 *
 * A browser without `BroadcastChannel` loses the synchronisation and nothing else: each
 * window still talks to the server, and the next mutating call in either one reconciles
 * them.
 */

import { useCallback, useEffect, useRef, useState } from "react";
import {
  ApiError,
  api,
  type Compilation,
  type CompileError,
  type PipelineConfig,
  type Workspace as WorkspaceState,
} from "../api";

const CHANNEL = "mlbenchx-workspace";

/** What one window tells the others. Every variant names the dataset it concerns. */
type SyncMessage =
  | { kind: "workspace"; datasetId: string; workspace: WorkspaceState }
  | { kind: "compiling"; datasetId: string; value: boolean }
  | { kind: "compiled"; datasetId: string; compilation: Compilation }
  | { kind: "jump"; datasetId: string; line: number };

export type WorkspaceSession = {
  workspace: WorkspaceState | null;
  loadError: string | null;
  /** True while *either* window is compiling: the pipeline is one resource. */
  compiling: boolean;
  banner: Compilation | null;
  dismissBanner: () => void;
  /**
   * The line the editor should reveal, for one render, then null again.
   *
   * Transient on purpose: `CodePanel` reacts to the value changing, so it has to fall
   * back to null or asking for the same line twice would do nothing the second time.
   */
  jumpToLine: number | null;
  /** Send the editor — in this window or another one — to a line. */
  requestJump: (line: number) => void;
  /**
   * The compile error whose line the editor should mark, or null.
   *
   * Null once the code has changed since the run that failed: that line is no longer
   * the line that failed, so the marker would send the reader to an innocent statement.
   * The log keeps the failure as history; only the in-editor marker is retracted.
   */
  marker: CompileError | null;
  compile: () => Promise<void>;
  saveCode: (code: string) => Promise<void>;
  resetCode: () => Promise<void>;
  changeConfig: (next: PipelineConfig, summary?: string) => Promise<void>;
  restore: (entryId: number) => Promise<void>;
};

export function useWorkspaceSession(datasetId: string): WorkspaceSession {
  const [workspace, setWorkspace] = useState<WorkspaceState | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [compiling, setCompiling] = useState(false);
  const [banner, setBanner] = useState<Compilation | null>(null);
  const [jumpToLine, setJumpToLine] = useState<number | null>(null);

  const channelRef = useRef<BroadcastChannel | null>(null);

  /** Name a line for one render, then stop naming it. See `jumpToLine` above. */
  const showLine = useCallback((line: number) => {
    setJumpToLine(line);
    setTimeout(() => setJumpToLine(null), 100);
  }, []);

  // ------------------------------------------------------------------- the channel
  useEffect(() => {
    if (typeof BroadcastChannel === "undefined") return;
    const channel = new BroadcastChannel(CHANNEL);
    channelRef.current = channel;

    channel.onmessage = (event: MessageEvent<SyncMessage>) => {
      const message = event.data;
      if (!message || message.datasetId !== datasetId) return;
      if (message.kind === "workspace") setWorkspace(message.workspace);
      if (message.kind === "compiling") setCompiling(message.value);
      if (message.kind === "compiled") setBanner(message.compilation);
      if (message.kind === "jump") showLine(message.line);
    };

    return () => {
      channel.close();
      channelRef.current = null;
    };
  }, [datasetId, showLine]);

  const announce = useCallback((message: SyncMessage) => {
    channelRef.current?.postMessage(message);
  }, []);

  /**
   * Adopt a workspace the server just returned, and tell the other windows.
   *
   * Every mutating action below funnels through here, so there is one place that knows
   * a change has to leave this window — rather than six call sites that each have to
   * remember to announce.
   */
  const adopt = useCallback(
    (next: WorkspaceState) => {
      setWorkspace(next);
      announce({ kind: "workspace", datasetId, workspace: next });
    },
    [announce, datasetId],
  );

  // ------------------------------------------------------------------- loading
  useEffect(() => {
    // Ignore the answer once this effect is superseded — by StrictMode's second mount in
    // development, or by switching dataset — so a stale reply cannot overwrite the
    // current one.
    let current = true;
    api
      .openWorkspace(datasetId)
      .then((opened) => {
        if (current) setWorkspace(opened);
      })
      .catch((caught) => {
        if (current)
          setLoadError(
            caught instanceof ApiError ? caught.message : "Could not open the workspace.",
          );
      });
    return () => {
      current = false;
    };
  }, [datasetId]);

  // Warn before leaving with work that has not been run. Both windows carry this: the
  // uncompiled change belongs to the workspace, not to whichever window made it.
  useEffect(() => {
    if (!workspace?.has_uncompiled_changes) return;
    const warn = (event: BeforeUnloadEvent) => event.preventDefault();
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [workspace?.has_uncompiled_changes]);

  // ------------------------------------------------------------------- actions
  const changeConfig = useCallback(
    async (next: PipelineConfig, summary = "") => {
      if (!workspace) return;
      // Show the new configuration at once and reconcile with the server's answer.
      // A toggle that waits on a round trip before moving feels broken.
      setWorkspace({ ...workspace, config: next });
      try {
        adopt(await api.updateConfig(workspace.id, next, summary));
      } catch {
        adopt(await api.readWorkspace(workspace.id));
      }
    },
    [workspace, adopt],
  );

  const compile = useCallback(async () => {
    if (!workspace || compiling) return;
    setCompiling(true);
    announce({ kind: "compiling", datasetId, value: true });
    setBanner(null);
    try {
      const { compilation, workspace: updated } = await api.compile(workspace.id, "auto");
      adopt(updated);
      setBanner(compilation);
      announce({ kind: "compiled", datasetId, compilation });
      if (compilation.status === "success") {
        setTimeout(() => setBanner(null), 7000);
      }
    } catch (caught) {
      setLoadError(caught instanceof ApiError ? caught.message : "The compile request failed.");
    } finally {
      setCompiling(false);
      announce({ kind: "compiling", datasetId, value: false });
    }
  }, [workspace, compiling, adopt, announce, datasetId]);

  const saveCode = useCallback(
    async (code: string) => {
      if (!workspace) return;
      adopt(await api.updateCode(workspace.id, code));
    },
    [workspace, adopt],
  );

  const resetCode = useCallback(async () => {
    if (!workspace) return;
    adopt(await api.resetCode(workspace.id));
  }, [workspace, adopt]);

  const restore = useCallback(
    async (entryId: number) => {
      if (!workspace) return;
      adopt(await api.restore(workspace.id, entryId));
    },
    [workspace, adopt],
  );

  const dismissBanner = useCallback(() => setBanner(null), []);

  const marker =
    workspace &&
    workspace.latest_compilation?.status === "error" &&
    !workspace.has_uncompiled_changes
      ? workspace.latest_compilation.error
      : null;

  const requestJump = useCallback(
    (line: number) => {
      showLine(line);
      announce({ kind: "jump", datasetId, line });
    },
    [announce, datasetId, showLine],
  );

  return {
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
    requestJump,
    marker,
  };
}
